# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32


@triton.jit
def _factorized_selector_walk_kernel(
    unary_logits_ptr,
    candidate_ptr,
    hidden_ptr,
    predecessor_table_ptr,
    successor_table_ptr,
    anchor_token_ids_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    candidate_stride_0,
    candidate_stride_1,
    candidate_stride_2,
    unary_stride_0,
    unary_stride_1,
    unary_stride_2,
    hidden_stride_0,
    hidden_stride_1,
    hidden_stride_2,
    predecessor_stride_0,
    predecessor_stride_1,
    successor_stride_0,
    successor_stride_1,
    realized_stride_0,
    realized_stride_1,
    realized_stride_2,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    rank: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Score only the selected predecessor row while walking candidate paths."""
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0)
    candidate_offsets = tl.arange(0, BLOCK_K)
    rank_offsets = tl.arange(0, BLOCK_R)
    candidate_mask = candidate_offsets < top_k
    rank_mask = rank_offsets < rank
    req_state = tl.load(req_state_ptr + row * num_steps).to(tl.int64)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    effective_temp = temperature if SAMPLE_PROBABILISTIC else 0.0
    previous = 0

    for step in range(num_steps):
        candidate_row_base = row * candidate_stride_0 + step * candidate_stride_1
        candidate_base = candidate_row_base + candidate_offsets * candidate_stride_2
        candidates = tl.load(
            candidate_ptr + candidate_base,
            mask=candidate_mask & valid,
            other=0,
        )
        if step == 0:
            predecessor_id = tl.load(anchor_token_ids_ptr + row, mask=valid, other=0).to(tl.int64)
        else:
            predecessor_id = tl.load(
                candidate_ptr
                + row * candidate_stride_0
                + (step - 1) * candidate_stride_1
                + previous * candidate_stride_2,
                mask=valid,
                other=0,
            ).to(tl.int64)

        predecessor_codes = tl.load(
            predecessor_table_ptr + predecessor_id * predecessor_stride_0 + rank_offsets * predecessor_stride_1,
            mask=rank_mask & valid,
            other=0.0,
        ).to(tl.float32)
        hidden = tl.load(
            hidden_ptr + row * hidden_stride_0 + step * hidden_stride_1 + rank_offsets * hidden_stride_2,
            mask=rank_mask & valid,
            other=0.0,
        ).to(tl.float32)
        successor_codes = tl.load(
            successor_table_ptr
            + candidates[:, None].to(tl.int64) * successor_stride_0
            + rank_offsets[None, :] * successor_stride_1,
            mask=(candidate_mask & valid)[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        edge_scores = tl.sum(successor_codes * (predecessor_codes * hidden)[None, :], axis=1)
        unary_logits = tl.load(
            unary_logits_ptr + row * unary_stride_0 + step * unary_stride_1 + candidate_offsets * unary_stride_2,
            mask=candidate_mask & valid,
            other=float("-inf"),
        ).to(tl.float32)
        scores = unary_logits + edge_scores
        tl.store(
            realized_scores_ptr
            + row * realized_stride_0
            + step * realized_stride_1
            + candidate_offsets * realized_stride_2,
            scores,
            mask=candidate_mask & valid,
        )

        if effective_temp == 0.0:
            is_nan = scores != scores
            has_nan = tl.max(is_nan.to(tl.int32), axis=0) != 0
            choice_scores = tl.where(has_nan, is_nan.to(tl.float32), scores)
        else:
            position = tl.load(sample_pos_ptr + row * num_steps + step) - 1 + _DRAFT_NOISE_SALT
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(
            tl.where(candidate_mask, choice_scores, -float("inf")),
            axis=0,
            return_indices=True,
        )
        token = tl.load(candidate_ptr + candidate_row_base + index * candidate_stride_2, mask=valid, other=0)
        tl.store(tokens_ptr + row * num_steps + step, token, mask=valid)
        previous = index


def factorized_selector_walk(
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    request_state_indices: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    sample_probabilistic: bool,
    use_fp64: bool = False,
) -> None:
    """Select a DFlash2 candidate path without materializing its K-by-K scores.

    Raises:
        ValueError: If candidate, factor, mapping, or output tensors violate the interface.
        NotImplementedError: If fp64 sampling is requested.
    """
    if use_fp64:
        raise NotImplementedError("FP64 factorized candidate sampling is not supported on NPU")
    if candidate_ids.ndim != 3 or unary_logits.shape != candidate_ids.shape:
        raise ValueError("candidate IDs and unary logits must share [requests, steps, top_k] shape")
    num_reqs, num_steps, top_k = candidate_ids.shape
    if num_reqs == 0:
        return
    if num_steps <= 0 or top_k <= 0:
        raise ValueError("candidate steps and top_k must be positive")
    if hidden.ndim != 3 or hidden.shape[:2] != (num_reqs, num_steps):
        raise ValueError("hidden factors must share the candidate request/step dimensions")
    rank = hidden.shape[-1]
    if rank <= 0:
        raise ValueError("selector rank must be positive")
    if (
        predecessor_table.ndim != 2
        or successor_table.shape != predecessor_table.shape
        or predecessor_table.shape[-1] != rank
    ):
        raise ValueError("selector codebooks must share [vocab_size, rank] shape")
    if anchor_token_ids.shape != (num_reqs,):
        raise ValueError("anchor token IDs must have one value per request")
    if request_state_indices.ndim != 1 or request_state_indices.numel() != num_reqs * num_steps:
        raise ValueError("request-state mapping must cover every flattened proposal row")
    if sample_pos.ndim != 1 or sample_pos.numel() != num_reqs * num_steps:
        raise ValueError("sample positions must cover every flattened proposal row")
    if temperature.ndim != 1 or seeds.shape != temperature.shape:
        raise ValueError("temperature and seed tensors must share [request_state_slots] shape")
    if draft_tokens.shape != (num_reqs * num_steps,) or draft_tokens.dtype != torch.int64:
        raise ValueError("draft token output must be an int64 flattened proposal stream")
    if (
        realized_scores.ndim != 3
        or realized_scores.shape[0] < num_reqs
        or realized_scores.shape[1:] != (num_steps, top_k)
    ):
        raise ValueError("realized score storage must cover [requests, steps, top_k]")
    if (
        candidate_ids.dtype != torch.int64
        or anchor_token_ids.dtype != torch.int64
        or seeds.dtype != torch.int64
        or unary_logits.dtype != torch.float32
        or temperature.dtype != torch.float32
        or realized_scores.dtype != torch.float32
    ):
        raise ValueError("candidate and anchor IDs, seeds, logits, temperatures, and score storage have invalid dtypes")
    if request_state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("request-state indices must use int32 or int64")
    if sample_pos.dtype not in (torch.int32, torch.int64):
        raise ValueError("sample positions must use int32 or int64")
    if hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("hidden factors must use fp16, bf16, or fp32")
    if predecessor_table.dtype not in (torch.float16, torch.bfloat16, torch.float32) or successor_table.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("selector codebooks must use fp16, bf16, or fp32")
    tensors = (
        candidate_ids,
        unary_logits,
        hidden,
        predecessor_table,
        successor_table,
        anchor_token_ids,
        sample_pos,
        request_state_indices,
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
    )
    if any(tensor.device != candidate_ids.device for tensor in tensors):
        raise ValueError("factorized selector inputs and outputs must share a device")

    candidate_ids = candidate_ids.contiguous()
    unary_logits = unary_logits.contiguous()
    hidden = hidden.contiguous()
    anchor_token_ids = anchor_token_ids.contiguous()
    sample_pos = sample_pos.contiguous()
    request_state_indices = request_state_indices.contiguous()
    _factorized_selector_walk_kernel[(num_reqs,)](
        unary_logits,
        candidate_ids,
        hidden,
        predecessor_table,
        successor_table,
        anchor_token_ids,
        sample_pos,
        request_state_indices,
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
        *candidate_ids.stride(),
        *unary_logits.stride(),
        *hidden.stride(),
        *predecessor_table.stride(),
        *successor_table.stride(),
        *realized_scores.stride(),
        num_steps,
        top_k,
        rank,
        BLOCK_K=triton.next_power_of_2(top_k),
        BLOCK_R=triton.next_power_of_2(rank),
        SAMPLE_PROBABILISTIC=sample_probabilistic,
        USE_FP64=use_fp64,
        num_warps=1,
    )
