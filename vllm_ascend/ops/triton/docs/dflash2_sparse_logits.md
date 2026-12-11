# DFlash2 sparse candidate logits

## Description

- **Function**: `cache_sparse_dflash2_logits` copies candidate IDs and conditional scores into the DFlash2 cache.
- **Formula**: N/A. This operator copies sparse candidate rows without changing values.
- **Algorithm flow**: Each live sample row maps to a persistent request-state slot and proposal step; padded rows with state index `-1` do not write.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_ids` | Input | Global vocabulary IDs for each proposal candidate | int64 | `[requests, steps, top_k]` |
| `candidate_scores` | Input | Pre-temperature scores for the batch rows | fp32 | `[cache_rows, steps, top_k]` |
| `request_state_indices` | Input | Persistent request-state slot for each flattened proposal row; `-1` means padding | int32 or int64 | `[requests * steps]` |
| `cache_candidate_ids` | Output | Cached global vocabulary IDs | int64 | `[max_requests, steps, top_k]` |
| `cache_candidate_scores` | Output | Cached pre-temperature scores | fp32 | `[max_requests, steps, top_k]` |

## Constraints

- Candidate IDs and scores must use the same `steps` and `top_k` dimensions.
- The candidate score buffer must hold all batch rows.
- The candidate `steps` and `top_k` dimensions must match the cache.
- The cache row count must cover the candidate batch.
- Cached ID and score tensors must use matching strides.
- Request-state indices must cover every candidate row.
- Each non-negative request-state index must be smaller than the cache row count.
- Candidate IDs for live rows must be valid target vocabulary IDs.
- Candidate IDs must use int64; scores must use fp32; request-state indices must use int32 or int64.
- All input and cache tensors must use the same device.
- This cache uses request-state slots and does not support batch-sharded logits.
- The operator writes only rows with a non-negative request-state index.
- An empty candidate batch is a no-op.
- Runtime execution is inference-only and supports ACL graph capture with fixed cache addresses.

## Origin and Differences

- **Origin**: NPU-specific DFlash2 candidate-cache path.
- **Differences**: Stores only the candidate support instead of a dense vocabulary row; rejection sampling consumes the sparse cache in a separate NPU path.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py
```

Tests compare cached IDs and scores with the candidate rows produced by the DFlash2 sampler, including padded requests and request-state reordering.

## Example

N/A.
