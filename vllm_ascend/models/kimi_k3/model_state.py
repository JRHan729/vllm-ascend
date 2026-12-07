# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

"""Kimi hybrid model state for the Ascend V2 runner."""

from typing import TYPE_CHECKING

from vllm.logger import logger

from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


class AscendKimiModelState(AscendMambaHybridModelState):
    _skip_spec_cpu_length_sync = False

    def initialize_spec_cpu_length_sync(self, runner: "NPUModelRunner") -> None:
        """Check length consumers after draft attention and KV-cache groups have been bound."""
        self._skip_spec_cpu_length_sync = False
        spec = runner.speculative_config
        if (
            spec is None
            or runner.model_config.architecture != "KimiK31ForConditionalGeneration"
            or runner.parallel_config.pipeline_parallel_size != 1
            or runner.parallel_config.prefill_context_parallel_size != 1
            or runner.ascend_config.sparse_kv_offload_config.enabled
            or spec.enable_adaptive_verification
        ):
            logger.info_once(
                "Kimi spec length sync: host counts kept (static gate: pp=%d pcp=%d dcp=%d offload=%s adaptive=%s)",
                runner.parallel_config.pipeline_parallel_size,
                runner.parallel_config.prefill_context_parallel_size,
                runner.parallel_config.decode_context_parallel_size,
                runner.ascend_config.sparse_kv_offload_config.enabled,
                spec.enable_adaptive_verification if spec is not None else None,
            )
            return

        if spec.method == "dflash":
            blocker = self._dflash2_device_length_blocker(runner)
            self._skip_spec_cpu_length_sync = blocker is None
            logger.info_once(
                "Kimi DFlash2 length sync: dcp=%d skip_host_sync=%s blocker=%s",
                runner.parallel_config.decode_context_parallel_size,
                self._skip_spec_cpu_length_sync,
                blocker,
            )
        elif spec.method == "dspark" and self._a3_dspark_uses_device_lengths(runner):
            # Drain a previous profiling copy before the runner stops waiting on its event.
            runner.num_computed_tokens_stream.synchronize()
            self._skip_spec_cpu_length_sync = True

    @staticmethod
    def _dflash2_device_length_blocker(runner: "NPUModelRunner") -> str | None:
        """Return why the DFlash2 device-length fast path is off, or None when it is on."""
        # Length consumers must read rejection-corrected counts. Under KV
        # transfer the connectors move whole cache blocks by block table and
        # the Mooncake SFA adapter reads the scheduler's optimistic
        # `num_computed_tokens_np`, which no length policy refreshes, and
        # DSpark already skips the host sync under P/D for this model.
        from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
        from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
        from vllm_ascend.attention.mla_v1 import AscendMLABackend
        from vllm_ascend.attention.sfa_v1 import AscendSFABackend
        from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBackend
        from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

        drafter = runner.speculator
        if not isinstance(drafter, AscendDFlash2Speculator):
            return f"drafter is {type(drafter).__name__}, not AscendDFlash2Speculator"
        draft_layers = getattr(drafter, "attn_backends", {})
        # MLA prepares exact draft lengths itself; CANN FlashAttn consumes device lengths.
        if set(draft_layers.values()) not in ({AscendMLABackend}, {AscendFlashAttentionBackend}):
            names = sorted(backend.__name__ for backend in set(draft_layers.values()))
            return f"draft backends {names} are not a single MLA or FlashAttn backend"
        # The runner's attention groups also include the draft layers.
        target_backends = {
            group.backend
            for groups in runner.attn_groups
            for group in groups
            if any(name not in draft_layers for name in group.layer_names)
        }
        device_length_backends = {
            KimiKDAHostMetadataBackend,
            AscendSFABackend,
            AscendSFAIndexerBackend,
        }
        if not target_backends or not target_backends <= device_length_backends:
            outside = sorted(backend.__name__ for backend in target_backends - device_length_backends)
            return f"target backends {outside or 'none'} are outside the device-length set"

        # DCP partitions sequence lengths into each rank's local history
        # (`cp_seq_len`, `cp_history_seq_len`). A stale optimistic host mirror
        # would overstate those shards and let the draft read KV beyond the
        # accepted prefix, so context parallelism additionally requires an MLA
        # draft whose DCP builders partition the authoritative device lengths.
        # Switch over every builder that can produce DCP decode metadata: a
        # partial switch would mix exact device shards with optimistic host
        # shards.
        if runner.parallel_config.decode_context_parallel_size > 1:
            from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPMetadataBuilder

            if set(draft_layers.values()) != {AscendMLABackend}:
                return "DCP>1 needs an MLA draft; FlashAttn draft cannot partition device lengths"
            draft_groups = [
                group
                for groups in [*runner.attn_groups, *getattr(drafter, "attn_groups", [])]
                for group in groups
                if any(name in draft_layers for name in group.layer_names)
            ]
            if not draft_groups:
                return "DCP>1 found no draft attention groups"
            mla_dcp_builders = []
            for group in draft_groups:
                builders = getattr(group, "metadata_builders", [])
                if not builders:
                    return "DCP>1 draft group has no metadata builders"
                non_dcp = sorted(
                    {type(builder).__name__ for builder in builders if not isinstance(builder, AscendMlaDCPMetadataBuilder)}
                )
                if non_dcp:
                    return f"DCP>1 draft builders {non_dcp} are not AscendMlaDCPMetadataBuilder"
                mla_dcp_builders.extend(builders)
            for builder in mla_dcp_builders:
                builder.dcp_device_lengths = True
        return None

    def _a3_dspark_uses_device_lengths(self, runner: "NPUModelRunner") -> bool:
        draft = runner.speculator
        draft_config = runner.speculative_config.draft_model_config
        if (
            not getattr(draft, "use_a3_mla_sink", False)
            or draft.attn_architecture != "MLA"
            or not draft.draft_attn_layer_names
            or draft_config is None
            or "K3DSparkModel" not in (draft_config.architectures or ())
        ):
            return False

        from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

        from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
        from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
        from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
        from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
        from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder

        if self.recoverssm is not None and type(self.recoverssm) is not RecoverSSMState:
            logger.info_once("Kimi DSpark length sync: custom RecoverSSM state keeps host counts")
            return False
        # SFA, its indexer and KDA read exact lengths from the device. Native
        # RecoverSSM also commits using device state indices after rejection.
        # Other builders may require the rejection-corrected host snapshot.
        supported = {
            AscendSFAMetadataBuilder,
            AscendSFADCPMetadataBuilder,
            AscendSFAIndexerMetadataBuilder,
            KimiKDAHostMetadataBuilder,
            AscendKimiKDARecoverSSMMetadataBuilder,
        }
        target_builders = {
            type(builder)
            for groups in runner.attn_groups
            for group in groups
            if any(name not in draft.draft_attn_layer_names for name in group.layer_names)
            for builder in group.metadata_builders
        }
        unsupported = tuple(sorted(builder.__name__ for builder in target_builders - supported))
        logger.info_once(
            "Kimi DSpark length sync: dcp=%d target_builders=%s unsupported=%s",
            runner.parallel_config.decode_context_parallel_size,
            tuple(sorted(builder.__name__ for builder in target_builders)),
            tuple(unsupported),
        )
        return bool(target_builders) and target_builders <= supported

    def can_skip_spec_cpu_length_sync(self) -> bool:
        return self._skip_spec_cpu_length_sync
