## Against the documented lineage

| Metric | Result |
|---|---|
| Direct parent (exact set) | 11/17 (64.7%) |
| · finetune | 5/8 (62.5%) |
| · merge | 4/5 (80.0%) |
| · quantization | 2/4 (50.0%) |
| Edges recovered ignoring direction | 18/22 (81.8%) |
| Base model (family root) | 1/17 (5.9%) |
| Derivation type | 16/19 (84.2%) |
| Merge detection: precision | 100.0% (TP 4, FP 0) |
| Merge detection: recall | 80.0% (FN 1) |
| Merge detection: F1 | 88.9% |
| Merge parents: mean Jaccard | 0.900 |
| Bytes read | 235 MB of 20 GB (1.20%) |

Direct parent misses:

- `instruct`: expected ['qwen2.5-0.5b'], predicted []
- `coder`: expected ['qwen2.5-0.5b'], predicted ['instruct']
- `coder-instruct`: expected ['coder'], predicted ['ties-instruct-coder']
- `ties-instruct-coder`: expected ['coder-instruct', 'instruct'], predicted ['instruct']
- `instruct.q4_k_m`: expected ['instruct'], predicted ['slerp-base-instruct']
- `instruct.q8_0`: expected ['instruct'], predicted ['slerp-base-instruct']

## With the ground truth revised on disputed nodes

| Metric | Result |
|---|---|
| Direct parent (exact set) | 11/17 (64.7%) |
| · finetune | 5/8 (62.5%) |
| · merge | 4/5 (80.0%) |
| · quantization | 2/4 (50.0%) |
| Edges recovered ignoring direction | 18/22 (81.8%) |
| Base model (family root) | 1/17 (5.9%) |
| Derivation type | 16/19 (84.2%) |
| Merge detection: precision | 100.0% (TP 4, FP 0) |
| Merge detection: recall | 80.0% (FN 1) |
| Merge detection: F1 | 88.9% |
| Merge parents: mean Jaccard | 0.900 |
| Bytes read | 235 MB of 20 GB (1.20%) |

Direct parent misses:

- `instruct`: expected ['qwen2.5-0.5b'], predicted []
- `coder`: expected ['qwen2.5-0.5b'], predicted ['instruct']
- `coder-instruct`: expected ['coder'], predicted ['ties-instruct-coder']
- `ties-instruct-coder`: expected ['coder-instruct', 'instruct'], predicted ['instruct']
- `instruct.q4_k_m`: expected ['instruct'], predicted ['slerp-base-instruct']
- `instruct.q8_0`: expected ['instruct'], predicted ['slerp-base-instruct']

Baseline (model card base_model tag): 16/17 (94.1%)
