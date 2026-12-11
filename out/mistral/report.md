## Against the documented lineage

| Metric | Result |
|---|---|
| Direct parent (exact set) | 31/33 (93.9%) |
| · finetune | 13/15 (86.7%) |
| · merge | 9/9 (100.0%) |
| · quantization | 9/9 (100.0%) |
| Edges recovered ignoring direction | 40/42 (95.2%) |
| Base model (family root) | 35/35 (100.0%) |
| Derivation type | 36/36 (100.0%) |
| Merge detection: precision | 100.0% (TP 10, FP 0) |
| Merge detection: recall | 100.0% (FN 0) |
| Merge detection: F1 | 100.0% |
| Merge parents: mean Jaccard | 1.000 |
| Bytes read | 1031 MB of 453 GB (0.23%) |

Direct parent misses:

- `nous-hermes-2-dpo`: expected ['mistral-7b-v0.1'], predicted ['openhermes-2.5'] (disputed)
- `neural-chat-v3-3`: expected ['neural-chat-v3-1'], predicted ['mistral-7b-v0.1'] (disputed)

## With the ground truth revised on disputed nodes

| Metric | Result |
|---|---|
| Direct parent (exact set) | 33/33 (100.0%) |
| · finetune | 15/15 (100.0%) |
| · merge | 9/9 (100.0%) |
| · quantization | 9/9 (100.0%) |
| Edges recovered ignoring direction | 42/42 (100.0%) |
| Base model (family root) | 35/35 (100.0%) |
| Derivation type | 36/36 (100.0%) |
| Merge detection: precision | 100.0% (TP 10, FP 0) |
| Merge detection: recall | 100.0% (FN 0) |
| Merge detection: F1 | 100.0% |
| Merge parents: mean Jaccard | 1.000 |
| Bytes read | 1031 MB of 453 GB (0.23%) |

Baseline (model card base_model tag): 22/33 (66.7%)
