# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the DFlash2 selector warmup wrappers."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.spec_decode import dflash2_selector as sel

# The key space and registration gates only exist with a real Triton kernel
# behind the wrappers; the without-device CI leg has no triton installed.
pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")

# Kimi DFlash2 draft configuration used by the PD recipes.
STEPS = 7
TOP_K = 8


def test_walk_key_space_is_pinned_by_draft_config():
    """Selector constexprs come from the draft config, never from request state."""
    keys = sel._DFLASH2_SELECTOR_WALK_KERNEL.get_warmup_keys((STEPS, TOP_K))

    assert [(k.num_steps, k.top_k, k.sample_probabilistic) for k in keys] == [
        (STEPS, TOP_K, False),
        (STEPS, TOP_K, True),
    ]


def test_cache_key_space_covers_both_row_mapping_modes():
    keys = sel._DFLASH2_SELECTOR_CACHE_KERNEL.get_warmup_keys((STEPS, TOP_K))

    assert [(k.has_draft_logits, k.has_row_mapping) for k in keys] == [
        (False, False),
        (True, False),
        (True, True),
    ]
    assert all(k.num_steps == STEPS and k.top_k == TOP_K for k in keys)


def test_runtime_dispatch_keys_are_all_warmed():
    """Every key the wrappers can dispatch at runtime must be pre-compiled."""
    walk_keys = set(sel._DFLASH2_SELECTOR_WALK_KERNEL.get_warmup_keys((STEPS, TOP_K)))
    cache_keys = set(sel._DFLASH2_SELECTOR_CACHE_KERNEL.get_warmup_keys((STEPS, TOP_K)))

    walk_dispatch = sel._DFLASH2_SELECTOR_WALK_KERNEL.dispatch
    cache_dispatch = sel._DFLASH2_SELECTOR_CACHE_KERNEL.dispatch

    for probabilistic in (False, True):
        assert walk_dispatch(num_steps=STEPS, top_k=TOP_K, sample_probabilistic=probabilistic) in walk_keys

    # The worker only ever enables the row mapping together with the cache, so
    # (False, True) is not a reachable runtime combination.
    for has_logits, has_mapping in ((False, False), (True, False), (True, True)):
        key = cache_dispatch(
            num_steps=STEPS,
            top_k=TOP_K,
            has_draft_logits=has_logits,
            has_row_mapping=has_mapping,
        )
        assert key in cache_keys


def test_walk_warmup_inputs_reproduce_runtime_specialization():
    (key,) = [k for k in sel._DFLASH2_SELECTOR_WALK_KERNEL.get_warmup_keys((STEPS, TOP_K)) if k.sample_probabilistic]
    inputs = sel._DFLASH2_SELECTOR_WALK_KERNEL.warmup_inputs(key)

    # Request-count scalars never reach the kernel: only constexprs and the
    # launch grid depend on them, so a one-row shape is enough to compile.
    assert inputs["num_reqs"] == 1
    assert inputs["num_steps"] == STEPS
    assert inputs["use_fp64"] is False
    assert inputs["scores"].shape == (1, STEPS, TOP_K, TOP_K)
    assert inputs["scores"].strides == (STEPS * TOP_K * TOP_K, TOP_K * TOP_K, TOP_K, 1)
    assert inputs["realized_scores"].dtype == torch.float32
    assert inputs["candidate_ids"].dtype == torch.int64


def test_cache_warmup_inputs_track_cache_mode():
    owner = sel._DFLASH2_SELECTOR_CACHE_KERNEL
    vocab = max(owner._WARMUP_VOCAB_SIZE, TOP_K)

    disabled = owner.warmup_inputs(owner.CompileKey(STEPS, TOP_K, False, False))
    assert disabled["draft_logits_stride_0"] == 0
    assert disabled["draft_logits_stride_1"] == 0
    assert disabled["has_draft_logits"] is False

    mapped = owner.warmup_inputs(owner.CompileKey(STEPS, TOP_K, True, True))
    assert mapped["draft_logits_stride_0"] == STEPS * vocab
    assert mapped["draft_logits_stride_1"] == vocab
    # The int32 row mapping and the int64 fallback are distinct pointer types.
    assert mapped["draft_logits_row_mapping"].dtype == torch.int32
    unmapped = owner.warmup_inputs(owner.CompileKey(STEPS, TOP_K, True, False))
    assert unmapped["draft_logits_row_mapping"].dtype == torch.int64


def test_launch_options_are_shared_between_warmup_and_runtime():
    """Warmup must compile the launch configuration the runtime wrapper uses."""
    for owner in (sel._DFLASH2_SELECTOR_WALK_KERNEL, sel._DFLASH2_SELECTOR_CACHE_KERNEL):
        # ``kernel_launcher`` keeps the declarative launcher on ``__wrapped__``.
        launcher = type(owner).__call__.__wrapped__
        key = owner.get_warmup_keys((STEPS, TOP_K))[-1]
        inputs = owner.warmup_inputs(key)
        grid, launch_kwargs = launcher(owner, **inputs)

        assert grid == (1,)
        assert launch_kwargs["num_warps"] == sel._SELECTOR_NUM_WARPS
        assert launch_kwargs["BLOCK_K"] == 8


def test_register_warmup_needs_an_active_window():
    registry = make_registry(None)

    # No window: registers nothing and stays silent.
    sel.register_dflash2_selector_warmup(num_steps=STEPS, top_k=TOP_K)
    assert len(registry) == 0

    with registry.activate():
        sel.register_dflash2_selector_warmup(num_steps=STEPS, top_k=TOP_K)

    assert set(registry._registrations) == {
        sel._DFLASH2_SELECTOR_WALK_KERNEL,
        sel._DFLASH2_SELECTOR_CACHE_KERNEL,
    }
    assert len(registry) == 2

    # A repeated registration for the same draft config is deduplicated.
    with registry.activate():
        sel.register_dflash2_selector_warmup(num_steps=STEPS, top_k=TOP_K)
    assert len(registry) == 2
