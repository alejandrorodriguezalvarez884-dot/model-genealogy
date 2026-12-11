## Frente al linaje documentado

| Métrica | Resultado |
|---|---|
| Padre directo (conjunto exacto) | 31/33 (93.9 %) |
| · finetune | 13/15 (86.7 %) |
| · merge | 9/9 (100.0 %) |
| · quantization | 9/9 (100.0 %) |
| Aristas recuperadas sin dirección | 40/42 (95.2 %) |
| Modelo base (raíz de la familia) | 35/35 (100.0 %) |
| Tipo de derivación | 36/36 (100.0 %) |
| Detección de merges: precisión | 100.0 % (TP 10, FP 0) |
| Detección de merges: recall | 100.0 % (FN 0) |
| Detección de merges: F1 | 100.0 % |
| Padres de merges: Jaccard medio | 1.000 |
| Bytes leídos | 1031 MB de 453 GB (0.23 %) |

Fallos en padre directo:

- `nous-hermes-2-dpo`: esperado ['mistral-7b-v0.1'], predicho ['openhermes-2.5'] (disputado)
- `neural-chat-v3-3`: esperado ['neural-chat-v3-1'], predicho ['mistral-7b-v0.1'] (disputado)

## Con el GT revisado en los nodos disputados

| Métrica | Resultado |
|---|---|
| Padre directo (conjunto exacto) | 33/33 (100.0 %) |
| · finetune | 15/15 (100.0 %) |
| · merge | 9/9 (100.0 %) |
| · quantization | 9/9 (100.0 %) |
| Aristas recuperadas sin dirección | 42/42 (100.0 %) |
| Modelo base (raíz de la familia) | 35/35 (100.0 %) |
| Tipo de derivación | 36/36 (100.0 %) |
| Detección de merges: precisión | 100.0 % (TP 10, FP 0) |
| Detección de merges: recall | 100.0 % (FN 0) |
| Detección de merges: F1 | 100.0 % |
| Padres de merges: Jaccard medio | 1.000 |
| Bytes leídos | 1031 MB de 453 GB (0.23 %) |

Línea base (etiqueta base_model de la card): 22/33 (66.7 %)
