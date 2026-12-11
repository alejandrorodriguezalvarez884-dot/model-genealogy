# model-genealogy: technical details

Method, full results, limitations and usage. The general overview is in the [README](../README.md).

Infers the lineage of Hugging Face models **from their weights**, without trusting the model card:
which model is the base, what is a fine-tune, what is a quantization and what is a merge of several
parents. The result is a graph (merges have several parents), not a tree.

It runs on a laptop: about **0.2%** of each file is read over HTTP Range (31 MB of a 14.5 GB
Mistral-7B) and the fingerprint is cached.

## Results

Three sets with known lineage. "Weights only" uses no metadata; "root by date" uses the Hub's
`created_at` solely to pick the root of each family.

| Set | Nodes | Direct parent (weights only) | Direct parent (root by date) | Merges detected | Card `base_model` tag |
|---|---|---|---|---|---|
| Mistral-7B-v0.1 (development) | 38 | 31/33 (93.9%) | 31/33 (93.9%) | 10/10, 0 false | 22/33 (66.7%) |
| Qwen2.5-0.5B (validation) | 20 | 11/17 (64.7%) | 13/17 (76.5%) | 4/5, 0 false | 16/17 (94.1%) |
| Synthetic (exact lineage) | 17 | 14/15 (93.3%) | no dates | 4/4, 0 false | n/a |

"Direct parent" requires the exact set of parents of each node. Full reports are in
`out/*/report.md` and graphs in `out/*/graph.html`. The default mode is "root by date"; the
"weights only" results are in `out/*-weights-only/`.

How to read these numbers:

- **The thresholds were calibrated on the Mistral family.** Its 93.9% is a development result, not
  an estimate of generalization.
- **Qwen is the validation set, and it is no longer untouched.** With the method frozen after
  Mistral, first contact gave **7/17 (41.2%)**, with 2 false merges and 3 undetected. The failures
  motivated general changes (collapsing exact duplicates, a residual test against the nearest
  neighbor, extrapolation merges) that raised it to 11/17. A clean estimate needs a third family.
- **The two Mistral misses are nodes where the weights contradict the card.**
  `Nous-Hermes-2-Mistral-7B-DPO` shares 60% of the sampled values bit for bit with OpenHermes-2.5
  (the card declares base Mistral), and `neural-chat-7b-v3-3` is closer to the base (0.104) than to
  `v3-1` (0.134). Accepting that reading, the result is 33/33.
- **On Qwen the card wins** (16/17): it is a well-labeled family. On Mistral it loses because many
  cards declare the family's base rather than the direct parent.

### What fails on validation

- **Root.** Without dates the most central node is chosen as root, which in Qwen is `Instruct`
  (almost everything hangs from it) and not the base. That is why base-model accuracy drops to 1/17
  and rises to 17/17 with the date.
- **`coder-instruct` and the TIES merge `instruct + coder-instruct`**: the merge ends up so close
  to one of its parents that it is taken for its ancestor. This is the undetected merge.
- **The official Qwen2.5-0.5B-Instruct GGUFs** are at 0.41 from the safetensors weights of the same
  repository (bartowski's is at 0.04). They are not a direct quantization of those weights and get
  assigned to another parent. I have not found the cause.

## Method

### Fingerprint (`fingerprint.py`)

1. **Header.** Names, shapes and dtypes of every tensor (safetensors or GGUF). This gives the
   architecture signature; two models with different signatures are not compared.
2. **Aligned blocks.** From each 2D matrix of 8 layers spread across depth, plus embeddings and
   head, one contiguous block of up to 64 rows at the same position for every model. GGUF blocks
   are dequantized.
3. **Invariant profile.** Per tensor: standard deviation, kurtosis and quantiles of |w|. It does
   not change when neurons are permuted.

Names are normalized to a common key (`L3.attn_q`) for HF and llama.cpp. llama.cpp permutes the
rows of `attn_q`/`attn_k` in Llama and Mistral; the fingerprint undoes that and also keeps the
untouched block, because Qwen2 has no permutation.

### Distance (`compare.py`)

Median over tensors of `‖A−B‖ / √(‖A‖‖B‖)`. Reference values measured on Mistral: Q8_0 ≈ 0.005,
Q4_K_M ≈ 0.07, Q2_K ≈ 0.15, fine-tunes up to 0.21, unrelated models ≈ 1.41. Family threshold: 0.9.

### Reconstruction (`graph.py`)

1. Exact duplicates are collapsed; connected components under the threshold form families.
2. **Merges**, before anything else. A node C is a merge of A and B if:
   - it lies on the segment A–B: `cos(A−C, B−C) < −0.5` with little residual (linear, SLERP);
   - or every value comes from A or from B: the fraction of values that differ from both is lower
     than expected by chance (TIES, DARE);
   - or it copies whole tensors from one and the other;
   - or it lies on the line outside the segment (negative weights, task arithmetic).
   A third parent is tried if it halves the residual.
3. **Root** of each family: by default the oldest node by the Hub's `created_at` (the only metadata
   used). Without dates, or with `--root centroid`, the most central node.
4. **Parent of each remaining node**: the nearest node that is closer to the root and passes the
   chain test (for root → P → C, the steps `root−P` and `C−P` must be nearly orthogonal). This
   avoids hanging a model from its most similar sibling.
5. **Quantizations**: parent = the nearest floating-point model.

A node with no relatives by distance but an invariant profile almost identical to a family's is
flagged as "possible permutation or obfuscation" and is not linked.

## Limitations

- **Direction cannot be identified from weights alone.** Distance is symmetric. I tried kurtosis
  and standard deviation as a training clock: they get 1/13 and 9/13 edges right on Mistral, 1/8
  and 4/8 on Qwen. The root needs an external fact (date) or the centroid is assumed.
- **Hub dates are no good as a general constraint.** Requiring every parent to be older lowers
  Mistral to 24/33: some merges have a creation date earlier than their parents'.
- **Permutations**: detected and flagged, not resolved. Only the llama.cpp one is undone.
- **Merges with a parent outside the set** are partly detected and marked `incomplete`.
- **Extrapolation merges**: three models on a line admit several explanations; one is chosen by a
  heuristic.
- **Quantizations**: GGUF and fp16/bf16 conversions. AWQ, GPTQ, EXL2 and bitsandbytes are untested.
- **The synthetic family does not exercise the root with dates**, and its only miss is exactly
  that: the centroid picks `ft-a` instead of `base`. I adjusted the size of one synthetic fine-tune
  because the original hit a geometric coincidence that made its parent ambiguous.
- Unmerged LoRA adapters are not handled; a merged LoRA comes out as a fine-tune with the
  `lora_like` flag.

## Usage

```bash
uv sync
uv run model-genealogy build data/ground_truth.yaml --out out/mistral
uv run model-genealogy build data/heldout_qwen.yaml --out out/qwen
uv run model-genealogy build data/heldout_qwen.yaml --out out/qwen-weights-only --root centroid
uv run model-genealogy synthetic /tmp/syn && uv run model-genealogy build /tmp/syn/manifest.yaml --out out/synthetic --cache /tmp/syn/cache
uv run pytest
```

`showcase` generates the showcase page with every family in a single HTML file:

```bash
uv run model-genealogy showcase data/ground_truth.yaml data/heldout_qwen.yaml --out out/index.html
```

It is a radial tree: the root in the center, the radius is the cumulative weight distance (log
scale) and the extra parents of a merge are drawn as dashed arcs. Hovering a model lights up its
ancestry and shows its parents, what the card declares and, for merges, the per-layer split between
the two parents.

`build` computes or loads the fingerprints (`cache/fingerprints/`, key `node@commit`), rebuilds the
graph and writes `lineage.json`, `graph.html` and, if the manifest carries lineage, `report.md`.
With a warm cache it does not touch the network. Gated models need `hf auth login`.

A manifest is a list of nodes; `type` and `parents` are optional and only used for evaluation:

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

`scripts/card_baseline.py <manifest>` downloads the `base_model` tags for the baseline.

## Layout

| File | Contents |
|---|---|
| `sources.py` | Range reads, local or from the Hub (pinned commit) |
| `formats.py` | safetensors and GGUF headers, row reading and dequantization |
| `fingerprint.py` | Fingerprint and cache |
| `compare.py` | Distances and triplet geometry |
| `graph.py` | Graph reconstruction |
| `evaluate.py` | Metrics against the documented lineage |
| `viz.py` | Graph as self-contained HTML |
| `showcase.py` | Showcase page: interactive radial tree |
| `synthetic.py` | Toy family with exact lineage |
| `data/` | Manifests with the documented lineage and its sources |
