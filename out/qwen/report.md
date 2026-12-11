## Against the documented lineage

| Metric | Result |
|---|---|
| Direct parent (exact set) | 13/17 (76.5%) |
| · finetune | 7/8 (87.5%) |
| · merge | 4/5 (80.0%) |
| · quantization | 2/4 (50.0%) |
| Edges recovered ignoring direction | 18/22 (81.8%) |
| Base model (family root) | 17/17 (100.0%) |
| Derivation type | 18/19 (94.7%) |
| Merge detection: precision | 100.0% (TP 4, FP 0) |
| Merge detection: recall | 80.0% (FN 1) |
| Merge detection: F1 | 88.9% |
| Merge parents: mean Jaccard | 0.800 |
| Bytes read | 235 MB of 20 GB (1.20%) |

Direct parent misses:

- `coder-instruct`: expected ['coder'], predicted ['ties-instruct-coder']
- `ties-instruct-coder`: expected ['coder-instruct', 'instruct'], predicted ['qwen2.5-0.5b']
- `instruct.q4_k_m`: expected ['instruct'], predicted ['slerp-base-instruct']
- `instruct.q8_0`: expected ['instruct'], predicted ['slerp-base-instruct']

## With the ground truth revised on disputed nodes

| Metric | Result |
|---|---|
| Direct parent (exact set) | 13/17 (76.5%) |
| · finetune | 7/8 (87.5%) |
| · merge | 4/5 (80.0%) |
| · quantization | 2/4 (50.0%) |
| Edges recovered ignoring direction | 18/22 (81.8%) |
| Base model (family root) | 17/17 (100.0%) |
| Derivation type | 18/19 (94.7%) |
| Merge detection: precision | 100.0% (TP 4, FP 0) |
| Merge detection: recall | 80.0% (FN 1) |
| Merge detection: F1 | 88.9% |
| Merge parents: mean Jaccard | 0.800 |
| Bytes read | 235 MB of 20 GB (1.20%) |

Direct parent misses:

- `coder-instruct`: expected ['coder'], predicted ['ties-instruct-coder']
- `ties-instruct-coder`: expected ['coder-instruct', 'instruct'], predicted ['qwen2.5-0.5b']
- `instruct.q4_k_m`: expected ['instruct'], predicted ['slerp-base-instruct']
- `instruct.q8_0`: expected ['instruct'], predicted ['slerp-base-instruct']

Baseline (model card base_model tag): 16/17 (94.1%)
