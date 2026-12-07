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

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)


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
def _selector_walk_and_cache_kernel_ascend(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    draft_logits_ptr,
    draft_logits_row_mapping_ptr,
    cached_candidate_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_ROW_MAPPING: tl.constexpr,
):
    """Walk the selector lattice and update sparse draft logits in one launch."""
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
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
            is_nan = scores != scores
            choice_scores = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), scores)
        else:
            position = tl.load(sample_pos_ptr + flat) - 1 + _DRAFT_NOISE_SALT
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(tl.where(mask, choice_scores, -float("inf")), axis=0, return_indices=True)
        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)

        # Refresh the sparse q cache in this launch instead of following the
        # selector walk with a second per-sample kernel.
        if HAS_DRAFT_LOGITS:
            cache_base = (req_state * num_steps + step) * top_k
            if HAS_ROW_MAPPING:
                draft_row = tl.load(
                    draft_logits_row_mapping_ptr + req_state,
                    mask=valid,
                    other=-1,
                )
            else:
                draft_row = req_state
            cache_valid = valid & (draft_row >= 0)
            logits_base = draft_logits_ptr + draft_row * draft_logits_stride_0 + step * draft_logits_stride_1
            old_candidates = tl.load(
                cached_candidate_ptr + cache_base + offsets,
                mask=mask & cache_valid,
                other=0,
            )
            old_still_selected = tl.sum(
                (
                    (old_candidates[:, None] == candidates[None, :])
                    & mask[None, :]
                ).to(tl.int32),
                axis=1,
            ) > 0
            tl.store(
                logits_base + old_candidates,
                -float("inf"),
                mask=mask & cache_valid & ~old_still_selected,
            )
            tl.store(
                logits_base + candidates,
                scores,
                mask=mask & cache_valid,
            )
            tl.store(
                cached_candidate_ptr + cache_base + offsets,
                candidates,
                mask=mask & cache_valid,
            )
        previous = index


def _candidate_sampler_sample_ascend(
    self,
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
) -> None:
    """Fuse the single-request selector walk and sparse q-cache refresh."""
    candidate_ids = candidate_ids.contiguous()
    scores = scores.contiguous()
    sample_pos = sample_pos.contiguous()
    idx_mapping = idx_mapping.contiguous()
    if num_reqs != 1:
        # Preserve the more parallel per-step cache fill for multi-request
        # batches; the fused path targets single-request TPOT.
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel_ascend[(num_reqs,)](
            scores,
            candidate_ids,
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            num_warps=1,
        )
        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * self.num_steps,
                idx_mapping,
                draft_logits,
            )
        return

    has_draft_logits = draft_logits is not None
    if isinstance(draft_logits, torch.Tensor):
        draft_logits_values = draft_logits
        row_mapping = None
    elif has_draft_logits:
        draft_logits_values = draft_logits.values
        row_mapping = getattr(draft_logits, "row_mapping", None)
    else:
        # Compile-time-disabled cache pointers still need valid tensor args.
        draft_logits_values = self.scores
        row_mapping = idx_mapping

    _selector_walk_and_cache_kernel_ascend[(num_reqs,)](
        scores,
        candidate_ids,
        sample_pos,
        idx_mapping,
        temperature,
        seeds,
        draft_tokens,
        self.scores,
        draft_logits_values,
        idx_mapping if row_mapping is None else row_mapping,
        self.cached_candidate_ids,
        draft_logits_values.stride(0) if has_draft_logits else 0,
        draft_logits_values.stride(1) if has_draft_logits else 0,
        num_steps=self.num_steps,
        top_k=self.top_k,
        BLOCK_K=triton.next_power_of_2(self.top_k),
        SAMPLE_PROBABILISTIC=has_draft_logits,
        USE_FP64=use_fp64,
        HAS_DRAFT_LOGITS=has_draft_logits,
        HAS_ROW_MAPPING=row_mapping is not None and has_draft_logits,
        num_warps=1,
    )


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
