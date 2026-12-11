## Frente al linaje documentado

| Métrica | Resultado |
|---|---|
| Padre directo (conjunto exacto) | 11/17 (64.7 %) |
| · finetune | 5/8 (62.5 %) |
| · merge | 4/5 (80.0 %) |
| · quantization | 2/4 (50.0 %) |
| Aristas recuperadas sin dirección | 18/22 (81.8 %) |
| Modelo base (raíz de la familia) | 1/17 (5.9 %) |
| Tipo de derivación | 16/19 (84.2 %) |
| Detección de merges: precisión | 100.0 % (TP 4, FP 0) |
| Detección de merges: recall | 80.0 % (FN 1) |
| Detección de merges: F1 | 88.9 % |
| Padres de merges: Jaccard medio | 0.900 |
| Bytes leídos | 235 MB de 20 GB (1.20 %) |

Fallos en padre directo:

- `instruct`: esperado ['qwen2.5-0.5b'], predicho []
- `coder`: esperado ['qwen2.5-0.5b'], predicho ['instruct']
- `coder-instruct`: esperado ['coder'], predicho ['ties-instruct-coder']
- `ties-instruct-coder`: esperado ['coder-instruct', 'instruct'], predicho ['instruct']
- `instruct.q4_k_m`: esperado ['instruct'], predicho ['slerp-base-instruct']
- `instruct.q8_0`: esperado ['instruct'], predicho ['slerp-base-instruct']

## Con el GT revisado en los nodos disputados

| Métrica | Resultado |
|---|---|
| Padre directo (conjunto exacto) | 11/17 (64.7 %) |
| · finetune | 5/8 (62.5 %) |
| · merge | 4/5 (80.0 %) |
| · quantization | 2/4 (50.0 %) |
| Aristas recuperadas sin dirección | 18/22 (81.8 %) |
| Modelo base (raíz de la familia) | 1/17 (5.9 %) |
| Tipo de derivación | 16/19 (84.2 %) |
| Detección de merges: precisión | 100.0 % (TP 4, FP 0) |
| Detección de merges: recall | 80.0 % (FN 1) |
| Detección de merges: F1 | 88.9 % |
| Padres de merges: Jaccard medio | 0.900 |
| Bytes leídos | 235 MB de 20 GB (1.20 %) |

Fallos en padre directo:

- `instruct`: esperado ['qwen2.5-0.5b'], predicho []
- `coder`: esperado ['qwen2.5-0.5b'], predicho ['instruct']
- `coder-instruct`: esperado ['coder'], predicho ['ties-instruct-coder']
- `ties-instruct-coder`: esperado ['coder-instruct', 'instruct'], predicho ['instruct']
- `instruct.q4_k_m`: esperado ['instruct'], predicho ['slerp-base-instruct']
- `instruct.q8_0`: esperado ['instruct'], predicho ['slerp-base-instruct']

Línea base (etiqueta base_model de la card): 16/17 (94.1 %)
