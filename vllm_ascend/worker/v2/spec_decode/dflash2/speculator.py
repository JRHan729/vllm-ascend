#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler, DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)


@dataclass(slots=True)
class _FactorizedDFlash2Scores:
    unary_logits: torch.Tensor
    hidden: torch.Tensor
    predecessor_table: torch.Tensor
    successor_table: torch.Tensor
    anchor_token_ids: torch.Tensor


@triton.jit
def _selector_walk_kernel_ascend(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Ascend variant of upstream ``_selector_walk_kernel``.

    The upstream stable ``log1p(-u)`` helper avoids libdevice log1p and
    preserves the positive Gumbel tail for small uniform draws.
    The signature mirrors upstream so the shared ``CandidateSampler`` can
    call it unmodified:
    ``SAMPLE_PROBABILISTIC`` gates greedy vs. probabilistic, and ``USE_FP64``
    is rejected via ``tl.static_assert`` (NPU Triton has no fp64
    philox/rand path), matching the other vllm_ascend gumbel kernels.
    """
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    # Match upstream: a non-probabilistic draft is always greedy, regardless
    # of the request temperature
    effective_temp = temperature if SAMPLE_PROBABILISTIC else 0.0
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        if effective_temp == 0.0:
            # torch.argmax picks the first NaN even when another candidate is +inf.
            is_nan = scores != scores
            choice_scores = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), scores)
        else:
            # Verification uses a probability-ratio test, so draft and target
            # draws must use independent noise streams, as in Ascend's sampler.
            position = tl.load(sample_pos_ptr + flat) - 1 + _DRAFT_NOISE_SALT
            # Int32 offsets select the 32-bit Philox counter path, which
            # consumes both halves of the seed.
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            # An all-NaN proposal ties at -inf and selects the first candidate.
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(tl.where(mask, choice_scores, -float("inf")), axis=0, return_indices=True)
        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


@triton.jit
def _factorized_selector_walk_kernel_ascend(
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


class AscendDFlash2Speculator(DFlash2Speculator, AscendDFlashSpeculator):
    """DFlash2 speculative drafter on Ascend NPUs.

    The common Ascend behavior is inherited from AscendDFlashSpeculator:
    the NPU attention-metadata building (build_draft_attn_metadatas), the
    aclgraph manager wiring (init_cudagraph_manager), KV-cache/slot bookkeeping
    (set_attn), and the propose wrapper. Placing DFlash2Speculator first in
    the MRO makes its ``__init__`` (selector buffers) and its
    ``_generate_draft`` override win: the
    candidate top-k, selector scoring, sequential path walk, and draft-logits
    scatter run instead of plain DFlash drafting -- including inside the
    aclgraph capture, which captures ``self._generate_draft``. Selector scoring
    inherits the upstream context-free call: any internal ACLGraphWrapper
    bypasses its own capture/replay, while device operations still participate
    in an active outer draft capture.
    """

    # The model's compute_candidates aligns DP rows and exchanges TopK
    # candidates directly, without going through sample_draft.
    _lmhead_tp_sample_draft_supported = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        if type(self) is AscendDFlash2Speculator:
            self.candidate_sampler = AscendDFlash2CandidateSampler(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.top_k,
                device,
            )

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> Any:
        if type(self) is not AscendDFlash2Speculator:
            return super()._score_candidates(candidate_ids, unary_logits, hidden_states)
        selector = getattr(getattr(self.model, "model", None), "candidate_selector", None)
        if not getattr(selector, "_supports_factorized_walk", False):
            return super()._score_candidates(candidate_ids, unary_logits, hidden_states)
        torch._check(hidden_states.shape[0] == candidate_ids.shape[0])
        torch._check(hidden_states.shape[1] == candidate_ids.shape[1])
        anchor_token_ids = self.input_buffers.input_ids[
            : candidate_ids.shape[0] * self.num_query_per_req : self.num_query_per_req
        ]
        hidden = selector(
            candidate_ids,
            unary_logits,
            hidden_states,
            anchor_token_ids,
            return_projected_hidden=True,
        )
        return _FactorizedDFlash2Scores(
            unary_logits,
            hidden,
            selector.predecessor_codebook,
            selector.successor_codebook,
            anchor_token_ids,
        )


class AscendDFlash2CandidateSampler(CandidateSampler):
    """Run the factorized DFlash2 walk when the selector supplies its factors."""

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor | _FactorizedDFlash2Scores,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
    ) -> None:
        if not isinstance(scores, _FactorizedDFlash2Scores):
            return super().sample(
                candidate_ids,
                scores,
                num_reqs,
                sample_pos,
                idx_mapping,
                temperature,
                seeds,
                draft_tokens,
                draft_logits,
                use_fp64,
            )

        candidate_ids = candidate_ids.contiguous()
        unary_logits = scores.unary_logits.contiguous()
        hidden = scores.hidden.contiguous()
        anchor_token_ids = scores.anchor_token_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        rank = hidden.shape[-1]
        _factorized_selector_walk_kernel_ascend[(num_reqs,)](
            unary_logits,
            candidate_ids,
            hidden,
            scores.predecessor_table,
            scores.successor_table,
            anchor_token_ids,
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            *candidate_ids.stride(),
            *unary_logits.stride(),
            *hidden.stride(),
            *scores.predecessor_table.stride(),
            *scores.successor_table.stride(),
            *self.scores.stride(),
            self.num_steps,
            self.top_k,
            rank,
            BLOCK_K=triton.next_power_of_2(self.top_k),
            BLOCK_R=triton.next_power_of_2(rank),
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            num_warps=1,
        )
        if draft_logits is not None:
            self._cache_draft_logits(candidate_ids, num_reqs * self.num_steps, idx_mapping, draft_logits)
