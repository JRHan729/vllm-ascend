# SPDX-License-Identifier: Apache-2.0
"""DFlash2 selector kernels for the Ascend V2 runner."""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

# One program per request keeps the sequential walk on a single vector core.
# The runtime launch and the warmup compile share this owner constant, so the
# warmed variants are the variants the wrapper launches.
_SELECTOR_NUM_WARPS = 1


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


@triton.jit(do_not_specialize=["draft_logits_stride_0", "draft_logits_stride_1"])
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


class DFlash2SelectorWalkKernel(AscendTritonJitKernel["DFlash2SelectorWalkKernel.CompileKey"]):
    """Owns the parallel-batch selector-walk JIT variants."""

    kernel = _selector_walk_kernel_ascend

    @dataclass(frozen=True)
    class CompileKey:
        num_steps: int
        top_k: int
        sample_probabilistic: bool

    def dispatch(
        self,
        *,
        num_steps: int,
        top_k: int,
        sample_probabilistic: bool,
    ) -> "DFlash2SelectorWalkKernel.CompileKey":
        # Keyword form: the warmup tracer reads the CompileKey call's keywords
        # to build keys from launch arguments.
        return self.CompileKey(
            num_steps=num_steps,
            top_k=top_k,
            sample_probabilistic=sample_probabilistic,
        )

    def get_warmup_keys(
        self,
        context: tuple[int, int],
    ) -> list["DFlash2SelectorWalkKernel.CompileKey"]:
        num_steps, top_k = context
        return [
            self.CompileKey(num_steps, top_k, sample_probabilistic)
            for sample_probabilistic in (False, True)
        ]

    def warmup_inputs(self, compile_key: "DFlash2SelectorWalkKernel.CompileKey") -> dict[str, Any]:
        steps, top_k = compile_key.num_steps, compile_key.top_k
        return dict(
            scores=TritonWarmupTensor(
                torch.float32,
                shape=(1, steps, top_k, top_k),
                strides=(steps * top_k * top_k, top_k * top_k, top_k, 1),
            ),
            candidate_ids=TritonWarmupTensor(
                torch.int64,
                shape=(1, steps, top_k),
                strides=(steps * top_k, top_k, 1),
            ),
            sample_pos=TritonWarmupTensor(torch.int64, shape=(steps,)),
            request_state_ids=TritonWarmupTensor(torch.int64, shape=(steps,)),
            temperature=TritonWarmupTensor(torch.float32, shape=(1,)),
            seeds=TritonWarmupTensor(torch.int64, shape=(1,)),
            draft_tokens=TritonWarmupTensor(torch.int64, shape=(steps,)),
            realized_scores=TritonWarmupTensor(
                torch.float32,
                shape=(1, steps, top_k),
                strides=(steps * top_k, top_k, 1),
            ),
            num_reqs=1,
            num_steps=steps,
            top_k=top_k,
            sample_probabilistic=compile_key.sample_probabilistic,
            use_fp64=False,
        )

    @kernel_launcher
    def __call__(
        self,
        scores: torch.Tensor,
        candidate_ids: torch.Tensor,
        sample_pos: torch.Tensor,
        request_state_ids: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        realized_scores: torch.Tensor,
        *,
        num_reqs: int,
        num_steps: int,
        top_k: int,
        sample_probabilistic: bool,
        use_fp64: bool,
    ) -> LaunchSpec:
        return (num_reqs,), dict(
            num_warps=_SELECTOR_NUM_WARPS,
            scores_ptr=scores,
            candidate_ptr=candidate_ids,
            sample_pos_ptr=sample_pos,
            req_state_ptr=request_state_ids,
            temperature_ptr=temperature,
            seeds_ptr=seeds,
            tokens_ptr=draft_tokens,
            realized_scores_ptr=realized_scores,
            num_steps=num_steps,
            top_k=top_k,
            BLOCK_K=triton.next_power_of_2(top_k),
            SAMPLE_PROBABILISTIC=sample_probabilistic,
            USE_FP64=use_fp64,
        )


class DFlash2SelectorCacheKernel(
    AscendTritonJitKernel["DFlash2SelectorCacheKernel.CompileKey"]
):
    """Owns the fused single-request selector and q-cache JIT variants."""

    kernel = _selector_walk_and_cache_kernel_ascend
    _WARMUP_VOCAB_SIZE = 64

    @dataclass(frozen=True)
    class CompileKey:
        num_steps: int
        top_k: int
        has_draft_logits: bool
        has_row_mapping: bool

    def dispatch(
        self,
        *,
        num_steps: int,
        top_k: int,
        has_draft_logits: bool,
        has_row_mapping: bool,
    ) -> "DFlash2SelectorCacheKernel.CompileKey":
        return self.CompileKey(
            num_steps=num_steps,
            top_k=top_k,
            has_draft_logits=has_draft_logits,
            has_row_mapping=has_row_mapping,
        )

    def get_warmup_keys(
        self,
        context: tuple[int, int],
    ) -> list["DFlash2SelectorCacheKernel.CompileKey"]:
        num_steps, top_k = context
        return [
            self.CompileKey(num_steps, top_k, False, False),
            self.CompileKey(num_steps, top_k, True, False),
            self.CompileKey(num_steps, top_k, True, True),
        ]

    def warmup_inputs(
        self,
        compile_key: "DFlash2SelectorCacheKernel.CompileKey",
    ) -> dict[str, Any]:
        steps = compile_key.num_steps
        top_k = compile_key.top_k
        vocab_size = max(self._WARMUP_VOCAB_SIZE, top_k)
        row_mapping_dtype = torch.int32 if compile_key.has_row_mapping else torch.int64
        return dict(
            scores=TritonWarmupTensor(
                torch.float32,
                shape=(1, steps, top_k, top_k),
                strides=(steps * top_k * top_k, top_k * top_k, top_k, 1),
            ),
            candidate_ids=TritonWarmupTensor(
                torch.int64,
                shape=(1, steps, top_k),
                strides=(steps * top_k, top_k, 1),
            ),
            sample_pos=TritonWarmupTensor(torch.int64, shape=(steps,)),
            request_state_ids=TritonWarmupTensor(torch.int64, shape=(steps,)),
            temperature=TritonWarmupTensor(torch.float32, shape=(1,)),
            seeds=TritonWarmupTensor(torch.int64, shape=(1,)),
            draft_tokens=TritonWarmupTensor(torch.int64, shape=(steps,)),
            realized_scores=TritonWarmupTensor(
                torch.float32,
                shape=(1, steps, top_k),
                strides=(steps * top_k, top_k, 1),
            ),
            draft_logits=TritonWarmupTensor(
                torch.float32,
                shape=(1, steps, vocab_size),
                strides=(steps * vocab_size, vocab_size, 1),
            ),
            draft_logits_row_mapping=TritonWarmupTensor(
                row_mapping_dtype,
                shape=(1,),
            ),
            cached_candidate_ids=TritonWarmupTensor(
                torch.int64,
                shape=(1, steps, top_k),
                strides=(steps * top_k, top_k, 1),
            ),
            draft_logits_stride_0=0 if not compile_key.has_draft_logits else steps * vocab_size,
            draft_logits_stride_1=0 if not compile_key.has_draft_logits else vocab_size,
            num_steps=steps,
            top_k=top_k,
            has_draft_logits=compile_key.has_draft_logits,
            has_row_mapping=compile_key.has_row_mapping,
        )

    @kernel_launcher
    def __call__(
        self,
        scores: torch.Tensor,
        candidate_ids: torch.Tensor,
        sample_pos: torch.Tensor,
        request_state_ids: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        realized_scores: torch.Tensor,
        draft_logits: torch.Tensor,
        draft_logits_row_mapping: torch.Tensor,
        cached_candidate_ids: torch.Tensor,
        draft_logits_stride_0: int,
        draft_logits_stride_1: int,
        *,
        num_steps: int,
        top_k: int,
        has_draft_logits: bool,
        has_row_mapping: bool,
    ) -> LaunchSpec:
        return (1,), dict(
            num_warps=_SELECTOR_NUM_WARPS,
            num_steps=num_steps,
            top_k=top_k,
            BLOCK_K=triton.next_power_of_2(top_k),
            SAMPLE_PROBABILISTIC=has_draft_logits,
            USE_FP64=False,
            HAS_DRAFT_LOGITS=has_draft_logits,
            HAS_ROW_MAPPING=has_row_mapping,
            scores_ptr=scores,
            candidate_ptr=candidate_ids,
            sample_pos_ptr=sample_pos,
            req_state_ptr=request_state_ids,
            temperature_ptr=temperature,
            seeds_ptr=seeds,
            tokens_ptr=draft_tokens,
            realized_scores_ptr=realized_scores,
            draft_logits_ptr=draft_logits,
            draft_logits_row_mapping_ptr=draft_logits_row_mapping,
            cached_candidate_ptr=cached_candidate_ids,
            draft_logits_stride_0=draft_logits_stride_0,
            draft_logits_stride_1=draft_logits_stride_1,
        )


_DFLASH2_SELECTOR_WALK_KERNEL = DFlash2SelectorWalkKernel()
_DFLASH2_SELECTOR_CACHE_KERNEL = DFlash2SelectorCacheKernel()


def register_dflash2_selector_warmup(*, num_steps: int, top_k: int) -> None:
    """Register the DFlash2 selector variants in the active warmup window.

    The selector constexprs (``num_steps``, ``top_k`` and the cache-mode
    flags) are pinned by the draft configuration, so both owners expand to a
    fixed key set and no request-dependent variant appears at runtime.
    """
    context = (num_steps, top_k)
    _DFLASH2_SELECTOR_WALK_KERNEL.register_warmup(context)
    _DFLASH2_SELECTOR_CACHE_KERNEL.register_warmup(context)


def selector_walk_npu(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    request_state_ids: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    *,
    num_reqs: int,
    num_steps: int,
    top_k: int,
    sample_probabilistic: bool,
    use_fp64: bool,
) -> None:
    """Selects a DFlash2 candidate path for a request batch.

    Raises:
        NotImplementedError: When FP64 sampling is requested.
    """
    if use_fp64:
        raise NotImplementedError("FP64 Gumbel sampling is not supported on NPU.")

    _DFLASH2_SELECTOR_WALK_KERNEL(
        scores,
        candidate_ids,
        sample_pos,
        request_state_ids,
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
        num_reqs=num_reqs,
        num_steps=num_steps,
        top_k=top_k,
        sample_probabilistic=sample_probabilistic,
        use_fp64=use_fp64,
    )


def selector_walk_and_cache_npu(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    request_state_ids: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_logits_row_mapping: torch.Tensor,
    cached_candidate_ids: torch.Tensor,
    draft_logits_stride_0: int,
    draft_logits_stride_1: int,
    *,
    num_steps: int,
    top_k: int,
    use_fp64: bool,
    has_draft_logits: bool,
    has_row_mapping: bool,
) -> None:
    """Selects one request's candidate path and refreshes its sparse q cache.

    Raises:
        NotImplementedError: When FP64 sampling is requested.
    """
    if use_fp64:
        raise NotImplementedError("FP64 Gumbel sampling is not supported on NPU.")

    _DFLASH2_SELECTOR_CACHE_KERNEL(
        scores,
        candidate_ids,
        sample_pos,
        request_state_ids,
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
        draft_logits,
        draft_logits_row_mapping,
        cached_candidate_ids,
        draft_logits_stride_0,
        draft_logits_stride_1,
        num_steps=num_steps,
        top_k=top_k,
        has_draft_logits=has_draft_logits,
        has_row_mapping=has_row_mapping,
    )
