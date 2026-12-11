<div align="center">

# 🧬 model-genealogy

### The family tree of AI models, read straight from their weights

**[🌳 Explore the interactive tree](https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/)**

[![Open the page](https://img.shields.io/badge/demo-live-2ea44f?style=for-the-badge)](https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/)
[![Technical details](https://img.shields.io/badge/technical-details-257de0?style=for-the-badge)](docs/TECHNICAL.md)

<a href="https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/">
  <img src="docs/img/showcase.png" alt="Radial tree of the Mistral-7B family: the original model in the center and its derivatives around it" width="820">
</a>

</div>

## 🤔 What is this?

Hugging Face hosts hundreds of thousands of models, and almost all of them descend from a handful:
someone takes a model, retrains it, compresses it or blends it with another, and publishes it again.

Who comes from whom is only recorded in the card each author writes, and that card is sometimes
incomplete or simply wrong.

**model-genealogy does not read the card.** It looks inside the model, compares its numbers with
those of other models and works out how they are related, much like a DNA test.

## 👪 The three relationships it recognizes

<div align="center">
  <img src="docs/img/relationships.svg" alt="An original model leads to two fine-tunes; one is compressed into a quantization and the two are blended into a merge" width="820">
</div>

| | Relationship | What it means |
|:-:|---|---|
| 🔵 | **Fine-tune** | A model retrained to do something better. It has one parent. |
| 🔶 | **Merge** | A blend of two or three models. It has several parents, and the share of each is estimated. |
| 🟢 | **Quantization** | The same model, compressed to take up less space. |

## 📊 By the numbers

<div align="center">

| 🎯 31 of 33 | 🔶 10 of 10 | 🪶 0.23% |
|:-:|:-:|:-:|
| **parents correct**<br/>in the Mistral-7B family | **merges detected**<br/>with no false ones | **of each model read**<br/>fits on a laptop |

</div>

- **More accurate than the card itself.** In the Mistral family, the card's tag points to the
  right parent in only 22 of 33 cases.
- **It downloads almost nothing.** Out of 453 GB of models it reads 1 GB: a few samples from each
  file are enough for a fingerprint.
- **It finds cards that do not add up.** The two "misses" on Mistral are models whose weights
  contradict what their author declares. They are marked in red with "≠ card" in the tree.

### ⚖️ And on a family it had not seen

The method was tuned on Mistral, so those numbers are optimistic. Tested on another family
(Qwen2.5-0.5B, 20 models):

| | Parents correct |
|---|:-:|
| First attempt, nothing changed | 7 of 17 |
| After fixing the failures that showed up | **13 of 17** |
| The author's card | 16 of 17 |

Here the card wins: it is a well-documented family. And the 13 is no longer a clean test, because
the fixes were made after seeing these failures. A third family is needed to measure it properly.

## 🌳 How to read the tree

- **The center** is the family's original model.
- **The farther from the center**, the more the weights have changed from the original.
- **Solid line**: who it descends from. **Dashed arc**: the other parents of a merge.
- **Red ring**: what the weights say does not match what the card says.

On the [interactive page](https://alejandrorodriguezalvarez884-dot.github.io/model-genealogy/)
you can hover any model to see its ancestry, and click a merge to see how much it took from each
parent, layer by layer.

## 🚧 What it does not do yet

- **It cannot tell who came first from the weights alone.** Similarity is symmetric, so it uses
  the publication date to pick each family's "grandparent".
- **It misses some merges** when the result ends up almost identical to one of the parents.
- **It has only been tested on two small families.** The goal is the tree of the whole Hub; this
  is the first step.

## 🚀 Try it

```bash
uv sync
uv run model-genealogy showcase data/ground_truth.yaml data/heldout_qwen.yaml --out out/index.html
```

The first run reads the samples of each model from Hugging Face and caches them; after that it
does not touch the network again.

## 📚 Learn more

- **[Technical details](docs/TECHNICAL.md)**: how the fingerprint is computed, how the tree is
  rebuilt, full results and limitations.
- **Reports by family**: [Mistral](out/mistral/report.md) · [Qwen](out/qwen/report.md) ·
  [synthetic](out/synthetic/report.md)
