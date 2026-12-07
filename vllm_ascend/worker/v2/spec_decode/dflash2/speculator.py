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

import torch
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    CandidateSampler,
    DFlash2Speculator,
)

from vllm_ascend.ops.triton.spec_decode.dflash2_selector import (
    selector_walk_and_cache_npu,
    selector_walk_npu,
)
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)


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
        selector_walk_npu(
            scores,
            candidate_ids,
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_reqs=num_reqs,
            num_steps=self.num_steps,
            top_k=self.top_k,
            sample_probabilistic=draft_logits is not None,
            use_fp64=use_fp64,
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

    selector_walk_and_cache_npu(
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
        use_fp64=use_fp64,
        has_draft_logits=has_draft_logits,
        has_row_mapping=row_mapping is not None and has_draft_logits,
    )


class AscendDFlash2CandidateSampler(CandidateSampler):
    """Runs the Ascend selector walk and its single-request cache update."""

    sample = _candidate_sampler_sample_ascend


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

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        # Replace the upstream sampler on this Ascend instance only.
        self.candidate_sampler = AscendDFlash2CandidateSampler(
            self.max_num_reqs,
            self.num_speculative_steps,
            self.top_k,
            device,
        )
