# model-genealogy: detalle técnico

Método, resultados completos, limitaciones y uso. La presentación general está en el [README](../README.md).

Infiere el linaje de modelos de Hugging Face **a partir de sus pesos**, sin fiarse de la model card:
quién es el modelo base, qué es un fine-tune, qué es una cuantización y qué es un merge de varios
padres. El resultado es un grafo (los merges tienen varios padres), no un árbol.

Funciona en un portátil: de cada modelo se lee por HTTP Range alrededor del **0,2 %** del fichero
(31 MB de un Mistral-7B de 14,5 GB) y la huella se guarda en caché.

## Resultados

Tres conjuntos con linaje conocido. «Solo pesos» no usa ningún metadato; «raíz por fecha» usa
`created_at` del Hub únicamente para elegir la raíz de cada familia.

| Conjunto | Nodos | Padre directo (solo pesos) | Padre directo (raíz por fecha) | Merges detectados | Etiqueta `base_model` de la card |
|---|---|---|---|---|---|
| Mistral-7B-v0.1 (desarrollo) | 38 | 31/33 (93,9 %) | 31/33 (93,9 %) | 10/10, 0 falsos | 22/33 (66,7 %) |
| Qwen2.5-0.5B (validación) | 20 | 11/17 (64,7 %) | 13/17 (76,5 %) | 4/5, 0 falsos | 16/17 (94,1 %) |
| Sintético (linaje exacto) | 17 | 14/15 (93,3 %) | sin fechas | 4/4, 0 falsos | no aplica |

«Padre directo» exige acertar el conjunto exacto de padres de cada nodo. Informes completos en
`out/*/report.md` y grafos en `out/*/graph.html`. El modo por defecto es «raíz por fecha»; los
resultados de «solo pesos» están en `out/*-weights-only/`.

Cómo leer estos números:

- **Los umbrales se calibraron sobre la familia Mistral.** Su 93,9 % es un resultado de desarrollo,
  no una estimación de generalización.
- **Qwen es la validación, y ya no está intacta.** Con el método congelado tras Mistral, el primer
  contacto dio **7/17 (41,2 %)**, con 2 merges falsos y 3 sin detectar. Los fallos motivaron cambios
  generales (colapsar duplicados exactos, criterio de residuo frente al vecino más cercano, merges
  por extrapolación) que la subieron a 11/17. Una estimación limpia requiere una tercera familia.
- **Los dos fallos de Mistral son nodos donde los pesos contradicen a la card.**
  `Nous-Hermes-2-Mistral-7B-DPO` comparte el 60 % de los valores muestreados bit a bit con
  OpenHermes-2.5 (la card declara Mistral base), y `neural-chat-7b-v3-3` está más cerca de la base
  (0,104) que de `v3-1` (0,134). Aceptando esa lectura el resultado es 33/33.
- **En Qwen la card gana** (16/17): es una familia bien etiquetada. En Mistral pierde porque muchas
  cards declaran la base de la familia y no el padre directo.

### Qué falla en la validación

- **Raíz.** Sin fechas se elige como raíz el nodo más central, que en Qwen es `Instruct` (del que
  cuelga casi todo) y no la base. Por eso el acierto de modelo base cae a 1/17 y sube a 17/17 con
  la fecha.
- **`coder-instruct` y el merge TIES `instruct + coder-instruct`**: el merge queda tan cerca de uno
  de sus padres que se toma por su ancestro. Es el merge no detectado.
- **Los GGUF oficiales de Qwen2.5-0.5B-Instruct** están a 0,41 de los pesos safetensors del mismo
  repositorio (el de bartowski, a 0,04). No son una cuantización directa de esos pesos y se asignan
  a otro padre. No he averiguado la causa.

## Método

### Huella (`fingerprint.py`)

1. **Cabecera.** Nombres, formas y tipos de todos los tensores (safetensors o GGUF). Da la firma de
   arquitectura; dos modelos con firmas distintas no se comparan.
2. **Bloques alineados.** De cada matriz 2D de 8 capas repartidas en profundidad, más embeddings y
   cabeza, un bloque contiguo de hasta 64 filas en la misma posición para todos los modelos. Los
   bloques GGUF se descuantizan.
3. **Perfil invariante.** Por tensor: desviación típica, curtosis y cuantiles de |w|. No cambia al
   permutar neuronas.

Los nombres se normalizan a una clave común (`L3.attn_q`) para HF y llama.cpp. llama.cpp permuta
las filas de `attn_q`/`attn_k` en Llama y Mistral; la huella lo deshace y guarda también el bloque
sin tocar, porque en Qwen2 no hay permutación.

### Distancia (`compare.py`)

Mediana sobre tensores de `‖A−B‖ / √(‖A‖‖B‖)`. Referencias medidas en Mistral: Q8_0 ≈ 0,005,
Q4_K_M ≈ 0,07, Q2_K ≈ 0,15, fine-tunes hasta 0,21, modelos sin relación ≈ 1,41. Umbral de familia: 0,9.

### Reconstrucción (`graph.py`)

1. Duplicados exactos se colapsan; componentes conexas bajo el umbral forman familias.
2. **Merges**, antes que nada. Un nodo C es merge de A y B si:
   - está en el segmento A–B: `cos(A−C, B−C) < −0,5` con poco residuo (lineal, SLERP);
   - o cada valor viene de A o de B: la fracción de valores distintos de ambos es menor de lo
     esperable por azar (TIES, DARE);
   - o copia tensores enteros de uno y otro;
   - o queda en la recta fuera del segmento (pesos negativos, task arithmetic).
   Se prueba un tercer padre si reduce el residuo a la mitad.
3. **Raíz** de cada familia: por defecto el nodo más antiguo según `created_at` del Hub (único
   metadato que se usa). Sin fechas, o con `--root centroid`, el nodo más central.
4. **Padre de cada nodo restante**: el nodo más cercano que esté más cerca de la raíz y que pase la
   prueba de cadena (para raíz → P → C, los pasos `raíz−P` y `C−P` deben ser casi ortogonales). Eso
   evita colgar un modelo de su hermano más parecido.
5. **Cuantizaciones**: padre = el modelo en coma flotante más cercano.

Un nodo sin parientes por distancia pero con perfil invariante casi idéntico al de una familia se
marca como «posible permutación u ofuscación» y no se enlaza.

## Limitaciones

- **La dirección no se identifica solo con pesos.** La distancia es simétrica. Probé curtosis y
  desviación típica como reloj de entrenamiento: aciertan 1/13 y 9/13 aristas en Mistral, 1/8 y 4/8
  en Qwen. La raíz necesita un dato externo (fecha) o se asume el centroide.
- **Las fechas del Hub no sirven como restricción general.** Exigir que todo padre sea anterior
  baja Mistral a 24/33: hay merges con fecha de creación anterior a la de sus padres.
- **Permutaciones**: se detectan y se avisa, no se resuelven. Solo se deshace la de llama.cpp.
- **Merges con un padre fuera del conjunto** se detectan a medias y se marcan `incomplete`.
- **Merges por extrapolación**: tres modelos en una recta admiten varias explicaciones; se elige con
  una heurística.
- **Cuantizaciones**: GGUF y conversiones fp16/bf16. No se han probado AWQ, GPTQ, EXL2 ni
  bitsandbytes.
- **La familia sintética no pone a prueba la raíz con fechas**, y su único fallo es justo ese: el
  centroide elige `ft-a` en lugar de `base`. Ajusté el tamaño de un fine-tune sintético porque el
  original caía en una coincidencia geométrica que hacía ambiguo a su padre.
- Los adaptadores LoRA sin fusionar no se tratan; un LoRA fusionado sale como fine-tune con la
  marca `lora_like`.

## Uso

```bash
uv sync
uv run model-genealogy build data/ground_truth.yaml --out out/mistral
uv run model-genealogy build data/heldout_qwen.yaml --out out/qwen
uv run model-genealogy build data/heldout_qwen.yaml --out out/qwen-weights-only --root centroid
uv run model-genealogy synthetic /tmp/syn && uv run model-genealogy build /tmp/syn/manifest.yaml --out out/synthetic --cache /tmp/syn/cache
uv run pytest
```

`showcase` genera la página de presentación con todas las familias en un solo HTML:

```bash
uv run model-genealogy showcase data/ground_truth.yaml data/heldout_qwen.yaml --out out/index.html
```

Es un árbol radial: la raíz en el centro, el radio es la distancia acumulada entre pesos (escala
logarítmica) y los padres adicionales de un merge se dibujan como arcos discontinuos. Al pasar por
un modelo se ilumina su ascendencia y se muestran sus padres, lo que declara la card y, en los
merges, el reparto por capa entre los dos padres.

`build` calcula o recupera las huellas (`cache/fingerprints/`, clave `nodo@commit`), reconstruye el
grafo y escribe `lineage.json`, `graph.html` y, si el manifiesto trae linaje, `report.md`. Con la
caché llena no toca la red. Los modelos con acceso restringido necesitan `hf auth login`.

Un manifiesto es una lista de nodos; `type` y `parents` son opcionales y solo sirven para evaluar:

```yaml
nodes:
  - id: zephyr-beta
    repo: HuggingFaceH4/zephyr-7b-beta
    type: finetune
    parents: [sft-beta]
  - id: zephyr-beta.Q4_K_M
    repo: TheBloke/zephyr-7B-beta-GGUF
    file: "*Q4_K_M.gguf"
```

`scripts/card_baseline.py <manifiesto>` descarga las etiquetas `base_model` para la línea base.

## Estructura

| Fichero | Contenido |
|---|---|
| `sources.py` | Lectura por rangos, local o del Hub (commit fijado) |
| `formats.py` | Cabeceras safetensors y GGUF, lectura y descuantización de filas |
| `fingerprint.py` | Huella y caché |
| `compare.py` | Distancias y geometría de ternas |
| `graph.py` | Reconstrucción del grafo |
| `evaluate.py` | Métricas frente al linaje documentado |
| `viz.py` | Grafo en HTML autocontenido |
| `showcase.py` | Página de presentación: árbol radial interactivo |
| `synthetic.py` | Familia de juguete con linaje exacto |
| `data/` | Manifiestos con el linaje documentado y sus fuentes |
