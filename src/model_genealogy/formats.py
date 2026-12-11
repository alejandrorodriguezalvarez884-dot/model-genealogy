"""Parseo de cabeceras safetensors y GGUF, y decodificación de bloques de filas."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import dequantize

from .sources import Source

ST_DTYPES = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "BF16": np.uint16}
FLOAT_GGML = {"F32", "F16", "BF16", "F64"}


@dataclass
class TensorInfo:
    name: str  # nombre original
    key: str  # nombre canónico, común a safetensors y GGUF
    shape: tuple[int, ...]  # (filas, columnas) en convención torch
    dtype: str  # F16, BF16, F32 o tipo GGML (Q4_K, Q8_0…)
    file: str
    offset: int  # desplazamiento absoluto de los datos dentro del fichero
    fmt: str  # "safetensors" | "gguf"


_HF = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer|block)\.(\d+)\.(.+?)(?:\.weight)?$")
_GG = re.compile(r"^blk\.(\d+)\.(.+?)(?:\.weight)?$")
_ROLE = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_o", "attn_output": "attn_o", "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
}
_TOP = {
    "model.embed_tokens.weight": "embed", "token_embd.weight": "embed",
    "lm_head.weight": "head", "output.weight": "head",
    "model.norm.weight": "final_norm", "output_norm.weight": "final_norm",
}


def canonical_key(name: str) -> str:
    """Nombre canónico `L{capa}.{rol}` compartido por los nombres de HF y de llama.cpp."""
    if name in _TOP:
        return _TOP[name]
    m = _GG.match(name) or _HF.search(name)
    if not m:
        return name
    role = m.group(2)
    return f"L{int(m.group(1))}.{_ROLE.get(role, role)}"


def layer_of(key: str) -> int | None:
    m = re.match(r"L(\d+)\.", key)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- safetensors
def read_safetensors_header(src: Source, filename: str) -> list[TensorInfo]:
    size = src.files()[filename]
    head = src.read(filename, 0, min(size, 256 * 1024))
    (n,) = struct.unpack("<Q", head[:8])
    if n + 8 > len(head):
        head += src.read(filename, len(head), n + 8 - len(head))
    meta = json.loads(head[8 : 8 + n])
    out = []
    for name, t in meta.items():
        if name == "__metadata__":
            continue
        out.append(TensorInfo(name, canonical_key(name), tuple(t["shape"]), t["dtype"],
                              filename, 8 + n + t["data_offsets"][0], "safetensors"))
    return out


# ----------------------------------------------------------------------- GGUF
class _Reader:
    def __init__(self, buf: bytes):
        self.b, self.p = buf, 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.p + size > len(self.b):
            raise EOFError
        (v,) = struct.unpack_from(fmt, self.b, self.p)
        self.p += size
        return v

    def string(self) -> str:
        n = self.take("<Q")
        if self.p + n > len(self.b):
            raise EOFError
        s = self.b[self.p : self.p + n]
        self.p += n
        return s.decode("utf-8", "replace")

    _SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def value(self, t: int):
        if t in self._SCALAR:
            return self.take(self._SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            it, n = self.take("<I"), self.take("<Q")
            if it in self._SCALAR:  # saltar arrays escalares de golpe
                size = struct.calcsize(self._SCALAR[it]) * n
                if self.p + size > len(self.b):
                    raise EOFError
                self.p += size
                return None
            for _ in range(n):
                self.value(it)
            return None
        raise ValueError(f"tipo GGUF desconocido: {t}")


def read_gguf_header(src: Source, filename: str) -> tuple[list[TensorInfo], dict]:
    size = src.files()[filename]
    chunk = 4 * 1024 * 1024
    buf = b""
    while True:
        buf += src.read(filename, len(buf), min(chunk, size - len(buf)))
        try:
            return _parse_gguf(buf, filename)
        except EOFError:
            if len(buf) >= size:
                raise ValueError(f"cabecera GGUF truncada: {filename}") from None
            chunk *= 2


def _parse_gguf(buf: bytes, filename: str) -> tuple[list[TensorInfo], dict]:
    r = _Reader(buf)
    if buf[:4] != b"GGUF":
        raise ValueError("no es un fichero GGUF")
    r.p = 4
    version = r.take("<I")
    if version < 2:
        raise ValueError("GGUF v1 no soportado")
    n_tensors, n_kv = r.take("<Q"), r.take("<Q")
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        v = r.value(r.take("<I"))
        if v is not None:
            meta[k] = v
    raw = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.take("<Q") for _ in range(r.take("<I"))]
        raw.append((name, dims, r.take("<I"), r.take("<Q")))
    align = int(meta.get("general.alignment", 32))
    base = (r.p + align - 1) // align * align
    out = [TensorInfo(n, canonical_key(n), tuple(reversed(d)), GGMLQuantizationType(t).name,
                      filename, base + off, "gguf") for n, d, t, off in raw]
    return out, meta


# ------------------------------------------------------------- lectura bloques
def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def read_rows(src: Source, t: TensorInfo, row0: int, n_rows: int) -> np.ndarray:
    """Lee `n_rows` filas contiguas de un tensor 2D con una sola petición de rango."""
    rows, cols = t.shape
    e0, e1 = row0 * cols, (row0 + n_rows) * cols
    if t.fmt == "safetensors":
        np_dt = np.dtype(ST_DTYPES[t.dtype])
        raw = src.read(t.file, t.offset + e0 * np_dt.itemsize, (e1 - e0) * np_dt.itemsize)
        arr = np.frombuffer(raw, dtype=np_dt)
        arr = bf16_to_f32(arr) if t.dtype == "BF16" else arr.astype(np.float32)
    else:
        qt = GGMLQuantizationType[t.dtype]
        block, tsize = GGML_QUANT_SIZES[qt]
        b0, b1 = e0 // block, -(-e1 // block)  # redondeo al bloque de cuantización
        raw = src.read(t.file, t.offset + b0 * tsize, (b1 - b0) * tsize)
        data = np.frombuffer(raw, dtype=np.uint8)
        if t.dtype == "BF16":
            arr = bf16_to_f32(data.view(np.uint16))
        else:
            arr = dequantize(data, qt).astype(np.float32).ravel()
        arr = arr[e0 - b0 * block : e1 - b0 * block]
    return arr.reshape(n_rows, cols)
