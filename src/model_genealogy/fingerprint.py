"""Huella de un modelo: cabeceras (N0), bloques alineados (N1) y perfil invariante (N2)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .formats import FLOAT_GGML, TensorInfo, layer_of, read_gguf_header, read_rows, read_safetensors_header
from .sources import HubSource, LocalSource, Source

FP_VERSION = 1
N_LAYERS = 8  # capas muestreadas, repartidas por profundidad
MAX_ROWS = 64  # filas por bloque: cota superior del rango de LoRA detectable
MAX_ELEMS = 262_144  # elementos por bloque (~0,5 MB en fp16)
QUANTILES = np.array([0.5, 0.75, 0.9, 0.99, 0.999])


@dataclass
class Fingerprint:
    node_id: str
    meta: dict
    blocks: dict[str, np.ndarray] = field(default_factory=dict)  # N1: clave -> (filas, cols)
    profile: dict[str, np.ndarray] = field(default_factory=dict)  # N2: clave -> estadísticos
    alt: dict[str, np.ndarray] = field(default_factory=dict)  # lectura alternativa (sin deshacer permutación)

    @property
    def quantized(self) -> bool:
        return bool(self.meta.get("quantized"))

    def block(self, key: str) -> np.ndarray:
        return self.blocks[key].astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"b::{k}": v for k, v in self.blocks.items()}
        arrays |= {f"p::{k}": v for k, v in self.profile.items()}
        arrays |= {f"a::{k}": v for k, v in self.alt.items()}
        np.savez(path, __meta__=np.array(json.dumps(self.meta)), **arrays)

    @classmethod
    def load(cls, path: Path) -> "Fingerprint":
        z = np.load(path)
        meta = json.loads(str(z["__meta__"]))
        fp = cls(meta["node_id"], meta)
        for k in z.files:
            if k.startswith("b::"):
                fp.blocks[k[3:]] = z[k]
            elif k.startswith("p::"):
                fp.profile[k[3:]] = z[k]
            elif k.startswith("a::"):
                fp.alt[k[3:]] = z[k]
        return fp


def block_plan(shape: tuple[int, int]) -> tuple[int, int]:
    """(fila inicial, n.º de filas) del bloque; depende solo de la forma, así queda alineado
    entre modelos. El desplazamiento es múltiplo de 256 para caer en frontera de bloque GGUF."""
    rows, cols = shape
    n = max(1, min(MAX_ROWS, rows, MAX_ELEMS // cols))
    row0 = min(rows // 3, 4096) // 256 * 256
    return min(row0, rows - n), n


def select_tensors(tensors: list[TensorInfo]) -> list[TensorInfo]:
    """Matrices 2D de N_LAYERS capas equiespaciadas, más embeddings y cabeza de salida."""
    two_d = [t for t in tensors if len(t.shape) == 2 and min(t.shape) >= 16]
    layers = sorted({layer_of(t.key) for t in two_d} - {None})
    if not layers:
        return two_d[:64]
    idx = np.unique(np.linspace(0, len(layers) - 1, min(N_LAYERS, len(layers))).round().astype(int))
    keep = {layers[i] for i in idx}
    return [t for t in two_d if layer_of(t.key) in keep or t.key in ("embed", "head")]


def invariant_profile(x: np.ndarray) -> np.ndarray:
    """Estadísticos invariantes a permutación: std, curtosis y cuantiles de |w|/std."""
    x = x.astype(np.float64).ravel()
    std = x.std() + 1e-30
    z = (x - x.mean()) / std
    return np.concatenate([[std, (z**4).mean()], np.quantile(np.abs(z), QUANTILES)]).astype(np.float32)


def arch_signature(tensors: list[TensorInfo]) -> str:
    items = sorted((t.key, list(t.shape)) for t in tensors)
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def compute(node_id: str, src: Source, filename: str | None = None, workers: int = 8) -> Fingerprint:
    files = src.files()
    quant_types: set[str] = set()
    n_head = None
    if filename and filename.endswith(".gguf"):
        tensors, gmeta = read_gguf_header(src, filename)
        n_head = next((v for k, v in gmeta.items() if k.endswith(".attention.head_count")), None)
        used = [filename]
    else:
        used = sorted(f for f in files if f.endswith(".safetensors") and (not filename or f == filename))
        if not used:
            raise ValueError(f"{src.ident}: no hay ficheros safetensors ni GGUF indicado")
        tensors = [t for f in used for t in read_safetensors_header(src, f)]
    chosen = select_tensors(tensors)

    def fetch(t: TensorInfo):
        row0, n = block_plan(t.shape)
        # llama.cpp reordena las filas de q/k (deshace la permutación rotatoria de HF): la fila
        # GGUF 2i+j de una cabeza es la fila HF j*half+i. Leemos el doble de filas y guardamos
        # el bloque en orden HF, más la lectura directa por si el conversor no permutó.
        if t.fmt == "gguf" and n_head and t.key.endswith((".attn_q", ".attn_k")):
            head_dim = t.shape[0] // n_head
            half = head_dim // 2
            if half and row0 % head_dim == 0:
                nq = min(n, half)
                wide = read_rows(src, t, row0, min(max(2 * nq, n), t.shape[0] - row0))
                return t, wide[0 : 2 * nq : 2], wide[:n]
        return t, read_rows(src, t, row0, n), None

    fp = Fingerprint(node_id, {})
    with ThreadPoolExecutor(workers) as pool:
        for t, arr, raw in pool.map(fetch, chosen):
            if raw is not None:
                fp.alt[t.key] = raw.astype(np.float16)
            if t.fmt == "gguf" and t.dtype not in FLOAT_GGML:
                quant_types.add(t.dtype)
            # fp16/bf16 caben sin pérdida en float16; F32 se guarda tal cual
            fp.blocks[t.key] = arr if t.dtype in ("F32", "F64") else arr.astype(np.float16)
            fp.profile[t.key] = invariant_profile(arr)
    dtypes = sorted({t.dtype for t in chosen})
    fp.meta = {
        "node_id": node_id, "source": src.ident, "revision": src.revision, "files": used,
        "format": chosen[0].fmt if chosen else None, "dtypes": dtypes,
        "quantized": bool(quant_types), "quant_types": sorted(quant_types),
        "arch": arch_signature(tensors), "n_tensors": len(tensors), "n_blocks": len(chosen),
        "total_bytes": int(sum(files[f] for f in used)), "bytes_read": int(src.bytes_read),
        "created_at": getattr(src, "created_at", None), "fp_version": FP_VERSION,
    }
    return fp


def get_fingerprint(node_id: str, repo: str | None = None, revision: str | None = None,
                    filename: str | None = None, path: str | None = None,
                    cache_dir: Path = Path("cache/fingerprints"), refresh: bool = False) -> Fingerprint:
    """Devuelve la huella desde caché o la calcula leyendo solo cabeceras y bloques.

    La clave de caché es `{node_id}@{sha de commit}.v{FP_VERSION}`; `filename` admite comodines
    (p. ej. `*Q4_K_M.gguf`) que se resuelven contra la lista de ficheros del repo.
    """
    safe = node_id.replace("/", "__")
    cached = sorted(cache_dir.glob(f"{safe}@*.v{FP_VERSION}.npz"))
    if cached and not refresh:
        return Fingerprint.load(cached[-1])
    src: Source = LocalSource(path) if path else HubSource(repo, revision)
    if filename and any(c in filename for c in "*?"):
        hits = [f for f in src.files() if fnmatch.fnmatch(f, filename)]
        if len(hits) != 1:
            raise ValueError(f"{src.ident}: el patrón {filename!r} casa con {len(hits)} ficheros")
        filename = hits[0]
    fp = compute(node_id, src, filename)
    fp.save(cache_dir / f"{safe}@{src.revision[:12]}.v{FP_VERSION}.npz")
    return fp
