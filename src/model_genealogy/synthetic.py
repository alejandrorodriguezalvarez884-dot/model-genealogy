"""Familia sintética con linaje exacto, para tests y para calibrar el método sin red.

Genera modelos de juguete con nombres de tensores tipo Llama y los deriva con las mismas
operaciones que se ven en el Hub: fine-tune, LoRA fusionado, SLERP por capas, TIES, DARE,
cuantización GGUF (con la permutación de filas q/k de llama.cpp) y permutación de neuronas.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import yaml
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import quantize

HIDDEN, FFN, LAYERS, VOCAB, HEADS = 256, 512, 8, 1024, 4
ROLES = {"self_attn.q_proj": (HIDDEN, HIDDEN), "self_attn.k_proj": (HIDDEN, HIDDEN),
         "self_attn.v_proj": (HIDDEN, HIDDEN), "self_attn.o_proj": (HIDDEN, HIDDEN),
         "mlp.gate_proj": (FFN, HIDDEN), "mlp.up_proj": (FFN, HIDDEN), "mlp.down_proj": (HIDDEN, FFN)}
GGUF_NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
              "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
              "mlp.down_proj": "ffn_down"}

Model = dict[str, np.ndarray]


def names() -> dict[str, tuple[int, int]]:
    out = {"model.embed_tokens.weight": (VOCAB, HIDDEN)}
    for i in range(LAYERS):
        out |= {f"model.layers.{i}.{r}.weight": s for r, s in ROLES.items()}
    out["lm_head.weight"] = (VOCAB, HIDDEN)
    return out


def random_model(rng: np.random.Generator) -> Model:
    # colas pesadas (t de Student), como los pesos reales
    # y escala propia de cada tensor: es lo que hace de firma de familia en el perfil N2
    return {n: (0.02 * rng.lognormal(0, 0.4) * rng.standard_t(5, size=s)).astype(np.float32)
            for n, s in names().items()}


def finetune(m: Model, rng, rel: float = 0.05) -> Model:
    return {n: w + rel * w.std() * rng.standard_normal(w.shape).astype(np.float32) for n, w in m.items()}


def lora(m: Model, rng, rank: int = 4, rel: float = 0.08) -> Model:
    out = dict(m)
    for n, w in m.items():
        if "q_proj" in n or "v_proj" in n:
            d = rng.standard_normal((w.shape[0], rank)) @ rng.standard_normal((rank, w.shape[1]))
            out[n] = w + (rel * w.std() / d.std() * d).astype(np.float32)
    return out


def _layer(n: str) -> int | None:
    parts = n.split(".")
    return int(parts[2]) if parts[1] == "layers" else None


def slerp(a: Model, b: Model) -> Model:
    """Interpolación con gradiente por capa (t opuesto en atención y MLP), como en mergekit."""
    out = {}
    for n in a:
        layer = _layer(n)
        t = 0.5 if layer is None else layer / (LAYERS - 1)
        if "mlp" in n:
            t = 1 - t
        out[n] = ((1 - t) * a[n] + t * b[n]).astype(np.float32)
    return out


def linear(models: list[Model]) -> Model:
    return {n: np.mean([m[n] for m in models], axis=0).astype(np.float32) for n in models[0]}


def ties(base: Model, models: list[Model], density: float = 0.5, weight: float = 0.5) -> Model:
    out = {}
    for n, w in base.items():
        deltas = []
        for m in models:
            d = m[n] - w
            thr = np.quantile(np.abs(d), 1 - density)
            deltas.append(np.where(np.abs(d) >= thr, d, 0) * weight)
        deltas = np.stack(deltas)
        sign = np.sign(deltas.sum(0))
        out[n] = (w + np.where(np.sign(deltas) == sign, deltas, 0).sum(0)).astype(np.float32)
    return out


def dare(base: Model, other: Model, rng, density: float = 0.5, weight: float = 0.5) -> Model:
    return {n: (w + (rng.random(w.shape) < density) * (other[n] - w) * weight / density).astype(np.float32)
            for n, w in base.items()}


def permute_rows(m: Model, rng) -> Model:
    return {n: w[rng.permutation(len(w))] for n, w in m.items()}


def write_safetensors(m: Model, path: Path, dtype: str = "F16") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np_dt = {"F16": np.float16, "F32": np.float32}[dtype]
    header, blobs, off = {}, [], 0
    for n, w in m.items():
        raw = w.astype(np_dt).tobytes()
        header[n] = {"dtype": dtype, "shape": list(w.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode()
    hj += b" " * (-len(hj) % 8)
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))


def write_gguf(m: Model, path: Path, qtype: GGMLQuantizationType) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), "llama")
    w.add_head_count(HEADS)
    for n, arr in m.items():
        if n == "model.embed_tokens.weight":
            name = "token_embd.weight"
        elif n == "lm_head.weight":
            name = "output.weight"
        else:
            parts = n.split(".")
            name = f"blk.{parts[2]}.{GGUF_NAMES['.'.join(parts[3:5])]}.weight"
        if name.endswith(("attn_q.weight", "attn_k.weight")):  # permutación de llama.cpp
            arr = arr.reshape(HEADS, 2, arr.shape[0] // HEADS // 2, arr.shape[1]).swapaxes(1, 2).reshape(arr.shape)
        w.add_tensor(name, quantize(np.ascontiguousarray(arr, dtype=np.float32), qtype), raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_family(root: str | Path, seed: int = 0) -> Path:
    """Escribe la familia en `root` y devuelve la ruta del manifiesto con el ground truth."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    base = random_model(rng)
    ft_a, ft_b, ft_c = finetune(base, rng, 0.05), finetune(base, rng, 0.08), finetune(base, rng, 0.03)
    ft_a2 = finetune(ft_a, rng, 0.04)
    lora_d = lora(base, rng)
    m_slerp = slerp(ft_a, ft_b)
    m_lin3 = linear([ft_a, ft_b, ft_c])
    m_ties = ties(base, [ft_b, ft_c])
    m_dare = dare(ft_a, ft_a2, rng)
    ft_of_merge = finetune(m_slerp, rng, 0.015)
    other = random_model(rng)
    other_ft = finetune(other, rng, 0.05)
    perm = permute_rows(ft_b, rng)

    Q = GGMLQuantizationType
    spec = [  # id, modelo, formato, tipo, padres, base
        ("base", base, "F16", "base", [], "base"),
        ("ft-a", ft_a, "F16", "finetune", ["base"], "base"),
        ("ft-b", ft_b, "F32", "finetune", ["base"], "base"),
        ("ft-c", ft_c, "F16", "finetune", ["base"], "base"),
        ("ft-a2", ft_a2, "F16", "finetune", ["ft-a"], "base"),
        ("lora-d", lora_d, "F16", "finetune", ["base"], "base"),
        ("merge-slerp", m_slerp, "F16", "merge", ["ft-a", "ft-b"], "base"),
        ("merge-linear3", m_lin3, "F16", "merge", ["ft-a", "ft-b", "ft-c"], "base"),
        ("merge-ties", m_ties, "F16", "merge", ["ft-b", "ft-c"], "base"),
        ("merge-dare", m_dare, "F16", "merge", ["ft-a", "ft-a2"], "base"),
        ("ft-of-merge", ft_of_merge, "F16", "finetune", ["merge-slerp"], "base"),
        ("base.Q8_0", base, Q.Q8_0, "quantization", ["base"], "base"),
        ("ft-a.Q4_0", ft_a, Q.Q4_0, "quantization", ["ft-a"], "base"),
        ("merge-slerp.Q8_0", m_slerp, Q.Q8_0, "quantization", ["merge-slerp"], "base"),
        ("other", other, "F16", "base", [], "other"),
        ("other-ft", other_ft, "F16", "finetune", ["other"], "other"),
        ("ft-b-permuted", perm, "F16", "finetune", [], "unknown"),
    ]
    nodes = []
    for nid, model, fmt, typ, parents, fam in spec:
        d = root / nid
        entry = {"id": nid, "path": nid, "type": typ, "parents": parents, "base": fam}
        if isinstance(fmt, str):
            write_safetensors(model, d / "model.safetensors", fmt)
        else:
            write_gguf(model, d / "model.gguf", fmt)
            entry["file"] = "model.gguf"
        if nid == "ft-b-permuted":
            entry["note"] = "filas permutadas: no se puede enlazar, debe quedar marcado"
        nodes.append(entry)
    manifest = root / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"nodes": nodes}, sort_keys=False))
    return manifest
