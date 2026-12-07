# DFlash2 selector sampling

## Description

- **Function**: Selects a DFlash2 candidate path and refreshes the sparse draft-logit cache.
- **Formula**: Greedy requests select the argmax of conditional scores. Probabilistic requests select the argmax of temperature-scaled scores plus independent Gumbel noise.
- **Algorithm flow**:
  1. Load the candidate scores for the previously selected candidate.
  2. Select the next candidate with greedy or probabilistic sampling.
  3. Store the selected token and the conditional scores used by rejection sampling.
  4. For one request, clear stale candidate logits and write the new sparse q-cache entries in the same launch.
  5. For larger batches, use the selector walk and parallel cache-fill launches.
- **Supported modes**: Atlas A3 is the target. Other Ascend products are not validated.

## Parameters

The module exposes `selector_walk_npu` for multi-request batches and
`selector_walk_and_cache_npu` for one-request batches. Both functions require
the following inputs:

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `scores` | Input | Conditional candidate scores for every step and predecessor | float32 | `[requests, steps, top_k, top_k]` |
| `candidate_ids` | Input | Candidate token IDs for each request and step | int64 | `[requests, steps, top_k]` |
| `sample_pos` | Input | Position used to generate the request's sample noise | int64 | `[requests * steps]` |
| `request_state_ids` | Input | Request-state index for each sampled token | int64 | `[requests * steps]` |
| `temperature` | Input | Sampling temperature for each request state | float32 | `[request_states]` |
| `seeds` | Input | Sampling seed for each request state | int64 | `[request_states]` |
| `draft_tokens` | Output | Selected token IDs, written in place | int64 | `[requests * steps]` |
| `realized_scores` | Output | Conditional scores used by rejection sampling | float32 | `[request_states, steps, top_k]` |
| `num_steps` | Attribute | Number of sequential candidate-selection steps | int | Scalar |
| `top_k` | Attribute | Number of candidate IDs per step | int | Scalar |
| `use_fp64` | Attribute | Requests FP64 random numbers; the NPU kernel rejects `True` | bool | Scalar |

`selector_walk_npu` also requires these attributes:

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `num_reqs` | Attribute | Number of requests in the batch | int | Scalar |
| `sample_probabilistic` | Attribute | Enables Gumbel sampling when temperature is nonzero | bool | Scalar |

`selector_walk_and_cache_npu` also requires the cache arguments:

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `draft_logits` | Input/Output | Sparse q-cache values for candidate IDs | float32 | `[cache_rows, steps, vocab_size]` |
| `draft_logits_row_mapping` | Input | Maps request-state IDs to cache rows | int32 or int64 | `[request_states]` |
| `cached_candidate_ids` | Input/Output | Candidate IDs stored in the q-cache | int64 | `[request_states, steps, top_k]` |
| `draft_logits_stride_0` | Attribute | Stride between cache request rows | int | Scalar |
| `draft_logits_stride_1` | Attribute | Stride between cache step rows | int | Scalar |
| `has_draft_logits` | Attribute | Enables q-cache reads and writes | bool | Scalar |
| `has_row_mapping` | Attribute | Enables cache-row lookup | bool | Scalar |

## JIT Warmup

Both public wrappers own their compile variants through `AscendTritonJitKernel`:

| Owner | Warmup key | Expanded variants |
| --- | --- | --- |
| `DFlash2SelectorWalkKernel` | `num_steps`, `top_k`, `sample_probabilistic` | greedy and probabilistic walk |
| `DFlash2SelectorCacheKernel` | `num_steps`, `top_k`, `has_draft_logits`, `has_row_mapping` | cache-disabled walk, cache walk, cache walk with row mapping |

The key space is pinned by the draft configuration, so the request count and
buffer sizes never add a variant: they reach the kernel only through the launch
grid and through `draft_logits_stride_0/1`, which the kernel declares
`do_not_specialize`. `register_dflash2_selector_warmup(num_steps=..., top_k=...)` is
called from `vllm_ascend/model_executor/warmup/kernel_warmup.py` inside the
runner's active registry window, once the drafter exists and before ACL graph
capture. Runtime calls reuse the same wrapper objects, and both wrappers share
the `_SELECTOR_NUM_WARPS` launch option, so a warmed variant is the variant the
runtime launches. `use_fp64` is never a warmup axis: the wrappers reject it.

## Constraints

- The operator is inference-only and runs on Ascend NPU.
- The fused path handles one request. The worker uses the parallel cache-fill path for larger batches.
- `top_k` and `num_steps` must match the candidate buffers and the DFlash2 draft configuration.
- When `has_draft_logits` is `False`, the wrapper passes valid placeholder tensors and the kernel does not access the cache.
- When `has_draft_logits` is `True`, `draft_logits` stores the conditional q distribution required for probabilistic rejection sampling.
- The operator updates token, score, candidate-ID, and q-cache buffers in place.
- The NPU selector supports FP32 scores and rejects FP64 random sampling.
- The fused output must match the upstream candidate walk and sparse cache update for greedy and probabilistic requests.

## Origin and Differences

- **Origin**: The candidate walk and sparse q-cache contract follow upstream vLLM's DFlash2 `CandidateSampler`.
- **Differences**:
  - The NPU path uses Ascend-compatible Gumbel sampling.
  - The single-request path combines selector walking and q-cache refresh in one Triton launch.
  - Multi-request batches retain separate launches to preserve parallel cache filling.

## Test Cases

The warmup key space, registration window, and launch-option reuse are covered
by the CPU unit test:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/model_executor/warmup/test_jit_warmup_dflash2_selector.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/spec_decode/test_dflash2_v2.py
```

The NPU accuracy tests cover greedy and probabilistic candidate selection, conditional q-cache contents, and the fused single-request path:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py
```

The fused path has not yet been measured on Atlas A3. Compare it with the unfused path under the same model, DCP, input/output lengths, and sampling settings before reporting a performance result.
