# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_samples"])
def _cache_sparse_dflash2_logits_kernel(
    cache_ids_ptr,
    cache_scores_ptr,
    candidate_ids_ptr,
    candidate_scores_ptr,
    request_state_ptr,
    num_samples,
    cache_stride_0,
    cache_stride_1,
    cache_stride_2,
    candidate_stride_0,
    candidate_stride_1,
    candidate_stride_2,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    sample_idx = tl.program_id(0)
    if sample_idx < num_samples:
        request_state = tl.load(request_state_ptr + sample_idx).to(tl.int64)
        if request_state >= 0:
            batch_row = sample_idx // num_steps
            step = sample_idx % num_steps
            offsets = tl.arange(0, BLOCK_K)
            mask = offsets < top_k
            candidate_base = batch_row * candidate_stride_0 + step * candidate_stride_1 + offsets * candidate_stride_2
            cache_base = request_state * cache_stride_0 + step * cache_stride_1 + offsets * cache_stride_2
            candidate_ids = tl.load(candidate_ids_ptr + candidate_base, mask=mask, other=-1)
            candidate_scores = tl.load(candidate_scores_ptr + candidate_base, mask=mask, other=float("-inf"))
            tl.store(cache_ids_ptr + cache_base, candidate_ids, mask=mask)
            tl.store(cache_scores_ptr + cache_base, candidate_scores, mask=mask)


def cache_sparse_dflash2_logits(
    candidate_ids: torch.Tensor,
    candidate_scores: torch.Tensor,
    request_state_indices: torch.Tensor,
    cache_candidate_ids: torch.Tensor,
    cache_candidate_scores: torch.Tensor,
) -> None:
    """Copy live candidate rows into persistent request-state slots.

    Rows with a negative state index do not modify the cache.

    Raises:
        ValueError: If tensor shapes, dtypes, or devices do not match the cache contract.
    """
    if candidate_ids.ndim != 3 or candidate_scores.ndim != 3:
        raise ValueError("candidate IDs and score storage must have three dimensions")
    num_reqs, num_steps, top_k = candidate_ids.shape
    if num_steps <= 0 or top_k <= 0:
        raise ValueError("candidate steps and top_k must be positive")
    if candidate_scores.shape[0] < num_reqs or candidate_scores.shape[1:] != (num_steps, top_k):
        raise ValueError("score storage must cover the candidate rows and match steps/top_k")
    if cache_candidate_ids.ndim != 3 or cache_candidate_scores.shape != cache_candidate_ids.shape:
        raise ValueError("sparse cache IDs and scores must share [requests, steps, top_k] shape")
    if cache_candidate_scores.stride() != cache_candidate_ids.stride():
        raise ValueError("sparse cache IDs and scores must use matching strides")
    if cache_candidate_ids.shape[1:] != (num_steps, top_k):
        raise ValueError("sparse cache steps and top_k must match candidate rows")
    if cache_candidate_ids.shape[0] < num_reqs:
        raise ValueError("sparse cache must cover the candidate batch")
    if (
        candidate_ids.dtype != torch.int64
        or cache_candidate_ids.dtype != torch.int64
        or candidate_scores.dtype != torch.float32
        or cache_candidate_scores.dtype != torch.float32
        or request_state_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("candidate IDs must be int64, scores fp32, and request-state indices int32 or int64")
    if (
        candidate_scores.device != candidate_ids.device
        or cache_candidate_ids.device != candidate_ids.device
        or cache_candidate_scores.device != candidate_scores.device
        or request_state_indices.device != candidate_ids.device
    ):
        raise ValueError("candidate, mapping, and cache tensors must share a device")
    num_samples = num_reqs * num_steps
    if request_state_indices.ndim != 1 or request_state_indices.numel() != num_samples:
        raise ValueError("request-state mapping must be one-dimensional and cover every candidate row")
    if num_samples == 0:
        return

    block_k = triton.next_power_of_2(top_k)
    _cache_sparse_dflash2_logits_kernel[(num_samples,)](
        cache_candidate_ids,
        cache_candidate_scores,
        candidate_ids.contiguous(),
        candidate_scores.contiguous(),
        request_state_indices.contiguous(),
        num_samples,
        *cache_candidate_ids.stride(),
        *candidate_ids.stride(),
        num_steps,
        top_k,
        BLOCK_K=block_k,
        num_warps=1,
    )
