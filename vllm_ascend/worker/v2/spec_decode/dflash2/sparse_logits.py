# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import numpy as np
import torch
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache


class SparseDFlash2DraftLogitsCache(DraftLogitsCache):
    """Hold DFlash2 proposal distributions as candidate IDs and scores.

    Attributes:
        candidate_ids: Global vocabulary IDs with shape ``[requests, steps, top_k]``.
        candidate_scores: Pre-temperature conditional scores aligned with candidate IDs.
        num_steps: Number of proposal positions per request.
        top_k: Number of candidates per proposal position.
    """

    def __init__(
        self,
        candidate_ids: torch.Tensor,
        candidate_scores: torch.Tensor,
        num_steps: int,
        top_k: int,
    ) -> None:
        self.candidate_ids = candidate_ids
        self.candidate_scores = candidate_scores
        self.num_steps = num_steps
        self.top_k = top_k
        self.row_mapping = None

    @classmethod
    def allocate(
        cls,
        max_num_reqs: int,
        num_steps: int,
        top_k: int,
        device: torch.device,
    ) -> "SparseDFlash2DraftLogitsCache":
        """Allocate fixed-address candidate buffers for the request-state slots."""
        shape = (max_num_reqs, num_steps, top_k)
        return cls(
            candidate_ids=torch.full(shape, -1, dtype=torch.int64, device=device),
            candidate_scores=torch.full(shape, -float("inf"), dtype=torch.float32, device=device),
            num_steps=num_steps,
            top_k=top_k,
        )

    def assign(self, idx_mapping: torch.Tensor, idx_mapping_np: np.ndarray) -> None:
        """Keep cache rows fixed when the active batch changes."""
        return
