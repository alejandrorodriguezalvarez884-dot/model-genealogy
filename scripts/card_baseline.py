"""Descarga la etiqueta `base_model` de la card de cada nodo (línea base de comparación)."""
import json
import sys

from huggingface_hub import HfApi

from model_genealogy.manifest import load_manifest

api, out = HfApi(), {}
manifest = sys.argv[1] if len(sys.argv) > 1 else "data/ground_truth.yaml"
for n in load_manifest(manifest):
    if not n.repo:
        continue
    card = api.model_info(n.repo).card_data
    bm = (card.to_dict() if card else {}).get("base_model") or []
    out[n.id] = [bm] if isinstance(bm, str) else list(bm)
json.dump(out, open(manifest.removesuffix(".yaml") + ".card_base_model.json", "w"), indent=1, sort_keys=True)
print(f"{sum(bool(v) for v in out.values())}/{len(out)} nodos declaran base_model")
