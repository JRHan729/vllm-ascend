# DFlash2 factorized selector walk

## Description

- **Function**: `factorized_selector_walk` scores and samples each DFlash2 candidate row from its selected predecessor.
- **Formula**:
  \[
  s_{l,j} = u_{l,j} + \sum_r h_{l,r}\,p_{a,r}\,c_{l,j,r},
  \]
  where \(a\) is the anchor at step zero or the selected candidate from the previous step.
- **Algorithm flow**: For each request, score all top-k successors from the current predecessor, select one token, then continue to the next step. The kernel writes the conditional score row used by rejection sampling.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products. NPU compilation and runtime validation are pending.

## Parameters

### Python entry point: `factorized_selector_walk`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `candidate_ids` | Input | Global vocabulary IDs for each step's candidate set | int64 | `[requests, steps, top_k]` |
| `unary_logits` | Input | Per-candidate score from the target LM head | fp32 | `[requests, steps, top_k]` |
| `hidden` | Input | Projected selector hidden states | fp16, bf16, or fp32 | `[requests, steps, rank]` |
| `predecessor_table` | Input | Selector vectors indexed by predecessor token ID | fp16, bf16, or fp32 | `[vocab_size, rank]` |
| `successor_table` | Input | Selector vectors indexed by candidate token ID | fp16, bf16, or fp32 | `[vocab_size, rank]` |
| `anchor_token_ids` | Input | First-step predecessor for each request | int64 | `[requests]` |
| `sample_pos` | Input | Logical position before each predicted token | int32 or int64 | `[requests * steps]` |
| `request_state_indices` | Input | Persistent request-state slot; `-1` marks padding | int32 or int64 | `[requests * steps]` |
| `temperature` | Input | Per-state target temperature | fp32 | `[request_state_slots]` |
| `seeds` | Input | Per-state random seed | int64 | `[request_state_slots]` |
| `draft_tokens` | Output | Selected token for each request and step | int64 | `[requests * steps]` |
| `realized_scores` | Output | Conditional scores for the selected path | fp32 | `[cache_rows, steps, top_k]` |
| `sample_probabilistic` | Attribute | Uses temperature and Gumbel sampling when `True`; otherwise selects greedily | bool | scalar |
| `use_fp64` | Attribute | FP64 sampling flag; `True` is rejected on NPU | bool | scalar |

`steps`, `top_k`, and `rank` are derived from tensor shapes and specialize the kernel.

## Constraints

- All tensors must be on the same device.
- Candidate IDs and anchor IDs must use int64. Unary logits and realized scores must use fp32.
- Hidden states and selector tables must use fp16, bf16, or fp32.
- Candidate IDs must be valid target-vocabulary IDs. Non-negative request-state indices must be valid for `temperature` and `seeds`.
- The request-state mapping must cover every flattened request-step row.
- `realized_scores` must cover all active request rows and match the candidate step and top-k dimensions.
- `use_fp64=True` is unsupported on NPU.
- The operator is inference-only and supports ACL graph capture with fixed-shape buffers. Graph capture, warmup, and hardware behavior still need NPU validation.

## Origin and Differences

- **Origin**: Factors the DFlash2 candidate score formula used by the Qwen3 DFlash2 selector and sequential candidate walk.
- **Differences**: Scores only the predecessor row selected by the walk, instead of materializing all predecessor-successor scores with shape `[requests, steps, top_k, top_k]`. It preserves candidate sets and writes the selected path's conditional scores for rejection sampling.

## Test Cases

The focused NPU test compares the factorized walk with the dense score reference in greedy and probabilistic modes:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py
```

The test checks selected tokens and cached conditional scores. NPU execution has not yet been run.

## Example

N/A. Production DFlash2 integration calls this operator from the candidate sampler.
