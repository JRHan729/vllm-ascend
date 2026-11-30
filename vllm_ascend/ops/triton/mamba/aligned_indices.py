# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Gather each Mamba group's physical state indices into its persistent output."""

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

# A 32-element tile contains four 32-byte output spans.
_TILE_SIZE = 32
_MAX_PROGRAMS = 65535
# One 32-byte output span contains eight INT32 elements.
_INT32_ALIGNMENT_ELEMENTS = 8


@triton.jit(do_not_specialize=["num_reqs", "output_addr"])
def _aligned_indices_group_kernel(
    table_ptrs,
    seq_lens,
    output,
    output_addr: tl.int64,
    table_stride: tl.int64,
    seq_stride: tl.constexpr,
    num_reqs,
    MAX_REQS: tl.constexpr,
    STATE_SLOTS: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0)
    offset_dtype: tl.constexpr = tl.int64 if MAX_REQS * STATE_SLOTS > 2**31 - BLOCK else tl.int32
    offsets = tl.program_id(1).to(offset_dtype) * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // STATE_SLOTS
    slots = offsets % STATE_SLOTS
    valid = rows < num_reqs
    safe_rows = tl.minimum(rows, num_reqs - 1)

    lengths = tl.load(seq_lens + safe_rows * seq_stride, valid, other=1)
    first_slot = tl.maximum((lengths - 1) // CACHE_BLOCK_SIZE, 0).to(tl.int64)

    # Each program owns one group, so its table address is loaded outside any
    # group loop. Rebase the address on the real output pointer to avoid
    # int_to_ptr and dynamic pointer values across structured control flow.
    table_addr = tl.load(table_ptrs + group)
    table_offset = (table_addr - output_addr) >> 2
    source_offsets = (
        table_offset
        + safe_rows.to(tl.int64) * table_stride
        + first_slot
        + slots.to(tl.int64)
    )
    values = tl.load(output + source_offsets, valid, other=0)

    group_stride = MAX_REQS * STATE_SLOTS
    output_offsets = group.to(offset_dtype) * group_stride + offsets
    tl.store(output + output_offsets, values, valid)


@triton.jit(do_not_specialize=["num_reqs", "output_addr"])
def _aligned_indices_kernel(
    table_ptrs,
    seq_lens,
    output,
    output_addr: tl.int64,
    table_stride: tl.int64,
    seq_stride: tl.constexpr,
    num_reqs,
    MAX_REQS: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    STATE_SLOTS: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES_PER_PROGRAM: tl.constexpr,
):
    offset_dtype: tl.constexpr = tl.int64 if NUM_GROUPS * MAX_REQS * STATE_SLOTS > 2**31 - BLOCK else tl.int32
    for tile in range(TILES_PER_PROGRAM):
        program_start = (tl.program_id(0) + tile * tl.num_programs(0)).to(offset_dtype) * BLOCK
        offsets = program_start + tl.arange(0, BLOCK)
        groups = offsets // (MAX_REQS * STATE_SLOTS)
        rows = offsets // STATE_SLOTS % MAX_REQS
        slots = offsets % STATE_SLOTS
        valid = (groups < NUM_GROUPS) & (rows < num_reqs)
        lengths = tl.load(seq_lens + rows * seq_stride, valid, other=1)
        first_slot = tl.maximum((lengths - 1) // CACHE_BLOCK_SIZE, 0).to(tl.int32)
        first_group = program_start // (MAX_REQS * STATE_SLOTS)
        last_group = tl.minimum(tl.cdiv(program_start + BLOCK, MAX_REQS * STATE_SLOTS), NUM_GROUPS)
        values = tl.full((BLOCK,), 0, tl.int32)
        for group in range(first_group, last_group):
            # Fold the runtime table address into the vector offset before
            # touching a pointer. A dynamic scalar pointer followed by splat is
            # unsupported by TritonToUnstructure on Ascend.
            table_addr = tl.load(table_ptrs + group)
            table_offset = (table_addr - output_addr) >> 2
            group_mask = valid & (groups == group)
            group_offsets = table_offset + rows.to(tl.int64) * table_stride + first_slot + slots
            group_values = tl.load(output + group_offsets, group_mask, other=0)
            values = tl.where(group_mask, group_values, values)
        tl.store(output + offsets, values, valid)


def compute_aligned_state_indices(
    self: "MambaSpecDecodeGPUContext", seq_lens: torch.Tensor, num_reqs: int
) -> torch.Tensor:
    """Gather the live rows of every group's state IDs into the context's output."""
    assert self.is_initialized and self.aligned_state_indices is not None
    output = self.aligned_state_indices
    # Newer contexts keep batch-ordered gather pointers separate from state-copy pointers.
    table_ptrs = getattr(self, "aligned_index_block_table_ptrs", self.block_table_ptrs)
    table_stride = self.block_table_stride_req
    cache_block_size = self.block_size
    assert output.ndim == 3 and output.dtype == torch.int32 and output.is_contiguous()
    assert output.data_ptr() % 32 == 0
    num_groups, max_reqs, state_slots = output.shape
    assert num_groups > 0 and state_slots > 0 and cache_block_size > 0
    assert 0 <= num_reqs <= min(max_reqs, seq_lens.shape[0])
    assert state_slots <= table_stride
    assert seq_lens.ndim == 1 and seq_lens.dtype in (torch.int32, torch.int64)
    assert (
        table_ptrs.ndim == 1
        and table_ptrs.shape[0] == num_groups
        and table_ptrs.dtype == torch.int64
        and table_ptrs.is_contiguous()
    )
    assert table_ptrs.device == seq_lens.device == output.device
    if num_reqs == 0:
        return output[:, :0]
    group_stride = max_reqs * state_slots
    group_tiles = triton.cdiv(group_stride, _TILE_SIZE)
    group_programs = num_groups * group_tiles
    # Group-local programs cannot share a 32-byte output span.
    if group_stride % _INT32_ALIGNMENT_ELEMENTS == 0 and group_programs <= _MAX_PROGRAMS:
        _aligned_indices_group_kernel[(num_groups, group_tiles)](
            table_ptrs,
            seq_lens,
            output,
            output.data_ptr(),
            table_stride,
            seq_lens.stride(0),
            num_reqs,
            MAX_REQS=max_reqs,
            STATE_SLOTS=state_slots,
            CACHE_BLOCK_SIZE=cache_block_size,
            BLOCK=_TILE_SIZE,
            multibuffer=False,
            unit_flag=False,
        )
    else:
        num_tiles = triton.cdiv(output.numel(), _TILE_SIZE)
        num_programs = min(num_tiles, _MAX_PROGRAMS)
        _aligned_indices_kernel[(num_programs,)](
            table_ptrs,
            seq_lens,
            output,
            output.data_ptr(),
            table_stride,
            seq_lens.stride(0),
            num_reqs,
            MAX_REQS=max_reqs,
            NUM_GROUPS=num_groups,
            STATE_SLOTS=state_slots,
            CACHE_BLOCK_SIZE=cache_block_size,
            BLOCK=_TILE_SIZE,
            TILES_PER_PROGRAM=triton.cdiv(num_tiles, num_programs),
            multibuffer=False,
            unit_flag=False,
        )
    return output[:, :num_reqs]
