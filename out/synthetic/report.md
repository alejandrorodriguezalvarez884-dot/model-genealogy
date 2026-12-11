## Against the documented lineage

| Metric | Result |
|---|---|
| Direct parent (exact set) | 14/15 (93.3%) |
| · finetune | 7/8 (87.5%) |
| · merge | 4/4 (100.0%) |
| · quantization | 3/3 (100.0%) |
| Edges recovered ignoring direction | 19/19 (100.0%) |
| Base model (family root) | 2/16 (12.5%) |
| Derivation type | 14/17 (82.4%) |
| Merge detection: precision | 100.0% (TP 4, FP 0) |
| Merge detection: recall | 100.0% (FN 0) |
| Merge detection: F1 | 100.0% |
| Merge parents: mean Jaccard | 1.000 |
| Bytes read | 51 MB of 0 GB (26.85%) |

Direct parent misses:

- `ft-a`: expected ['base'], predicted []

## With the ground truth revised on disputed nodes

| Metric | Result |
|---|---|
| Direct parent (exact set) | 14/15 (93.3%) |
| · finetune | 7/8 (87.5%) |
| · merge | 4/4 (100.0%) |
| · quantization | 3/3 (100.0%) |
| Edges recovered ignoring direction | 19/19 (100.0%) |
| Base model (family root) | 2/16 (12.5%) |
| Derivation type | 14/17 (82.4%) |
| Merge detection: precision | 100.0% (TP 4, FP 0) |
| Merge detection: recall | 100.0% (FN 0) |
| Merge detection: F1 | 100.0% |
| Merge parents: mean Jaccard | 1.000 |
| Bytes read | 51 MB of 0 GB (26.85%) |

Direct parent misses:

- `ft-a`: expected ['base'], predicted []
