"""Comparación de huellas: distancia entre pares y geometría de tríos (hijo, padre A, padre B)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fingerprint import Fingerprint

COPY_EPS = 1e-3  # delta relativo por debajo del cual un tensor se considera copia exacta
LOWRANK_K = 16  # n.º de valores singulares para el test de delta de rango bajo


def _grid(x: np.ndarray, bf16: bool) -> np.ndarray:
    """Redondea a la rejilla del dtype más grueso de la comparación, para medir igualdad exacta."""
    if not bf16:
        return x.astype(np.float16)
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def aligned_blocks(fa: Fingerprint, fb: Fingerprint, key: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Bloques comparables de un mismo tensor. Si alguno tiene lectura alternativa (q/k de GGUF),
    se queda con la hipótesis de orden de filas que mejor encaja."""
    if key not in fa.blocks or key not in fb.blocks:
        return None
    best = None
    for a in (fa.blocks[key], fa.alt.get(key)):
        for b in (fb.blocks[key], fb.alt.get(key)):
            if a is None or b is None or a.shape[1] != b.shape[1]:
                continue
            n = min(len(a), len(b))
            x, y = a[:n].astype(np.float32), b[:n].astype(np.float32)
            d = float(np.linalg.norm(x - y))
            if best is None or d < best[0]:
                best = (d, x, y)
    return None if best is None else (best[1], best[2])


def shared_keys(fa: Fingerprint, fb: Fingerprint) -> list[str]:
    return [k for k in fa.blocks if k in fb.blocks and fa.blocks[k].shape[1] == fb.blocks[k].shape[1]]


@dataclass
class PairStats:
    distance: float  # mediana por tensor de ||A-B|| / sqrt(||A||·||B||)
    rel: dict[str, float]  # delta relativo por tensor
    frac_equal: float  # fracción media de valores idénticos (en la rejilla común)
    frac_copied: float  # fracción de tensores idénticos
    lowrank: float  # energía del delta en los LOWRANK_K primeros valores singulares (mediana)
    coverage: float  # fracción de tensores comparables


def pair_stats(fa: Fingerprint, fb: Fingerprint, detail: bool = True) -> PairStats:
    keys = shared_keys(fa, fb)
    all_keys = set(fa.blocks) | set(fb.blocks)
    bf16 = "BF16" in fa.meta.get("dtypes", []) or "BF16" in fb.meta.get("dtypes", [])
    rel, eq, lr = {}, [], []
    for k in keys:
        a, b = aligned_blocks(fa, fb, k)
        d = a - b
        nd = float(np.linalg.norm(d))
        rel[k] = nd / (float(np.sqrt(np.linalg.norm(a) * np.linalg.norm(b))) + 1e-30)
        if not detail:
            continue
        eq.append(float((_grid(a, bf16) == _grid(b, bf16)).mean()))
        if rel[k] > COPY_EPS and len(d) > LOWRANK_K:
            ev = np.clip(np.linalg.eigvalsh(d.astype(np.float64) @ d.T.astype(np.float64)), 0, None)[::-1]
            lr.append(float(ev[:LOWRANK_K].sum() / (ev.sum() + 1e-30)))
    vals = np.array(list(rel.values()))
    return PairStats(
        distance=float(np.median(vals)) if len(vals) else float("inf"),
        rel=rel,
        frac_equal=float(np.mean(eq)) if eq else 0.0,
        frac_copied=float((vals < COPY_EPS).mean()) if len(vals) else 0.0,
        lowrank=float(np.median(lr)) if lr else 0.0,
        coverage=len(keys) / max(1, len(all_keys)),
    )


def profile_distance(fa: Fingerprint, fb: Fingerprint) -> float:
    """Distancia N2 (invariante a permutación): mediana de |log(std_a/std_b)| más la diferencia
    relativa de cuantiles normalizados. Sirve para identificar familia, no padre directo."""
    out = []
    for k in fa.profile:
        if k in fb.profile:
            pa, pb = fa.profile[k].astype(np.float64), fb.profile[k].astype(np.float64)
            out.append(abs(np.log(pa[0] / pb[0])) + np.abs(pa[2:] / pb[2:] - 1).mean())
    return float(np.median(out)) if out else float("inf")


@dataclass
class Around:
    """Geometría de los demás nodos vistos desde un nodo C (matrices indexadas por nodo)."""

    between: np.ndarray  # mediana de cos(A-C, B-C): -1 si C está en el segmento A-B, ~0 si no
    between_abs: np.ndarray  # mediana de |cos|: pequeña solo si es ~0 en casi todos los tensores
    residual: np.ndarray  # residuo de C ≈ A + t(B-A) por tensor, relativo al padre más cercano
    mask: np.ndarray  # P(C≠A y C≠B) / (P(C≠A)·P(C≠B)): <1 si C toma cada valor de A o de B
    t: np.ndarray  # coeficiente de interpolación por tensor [clave, A, B] (nan si es copia)
    n_mixed: np.ndarray  # n.º de tensores en los que C difiere de A y de B
    copies: np.ndarray  # fracción de tensores de C idénticos a cada nodo
    shared: np.ndarray  # [G, X]: fracción del delta G→C que X conserva (1 si X desciende de C)
    res_abs: np.ndarray  # [clave, A, B] distancia de C a la recta A-B
    exclusive: np.ndarray  # [A, B] fracción de valores de C iguales a A y distintos de B
    u: np.ndarray  # [clave, A] distancia de C a cada nodo
    gram: np.ndarray  # [clave, A, B] productos escalares de (A-C)·(B-C)
    copy: np.ndarray  # [clave, A] tensor idéntico


class Geometry:
    """Precalcula, tensor a tensor, los productos escalares entre todos los bloques. De ahí salen
    sin más lecturas las distancias, los ángulos de cualquier trío y los ajustes afines."""

    def __init__(self, fps: list[Fingerprint]):
        self.fps = fps
        n = len(fps)
        self.floats = [i for i, f in enumerate(fps) if not f.quantized]
        fpos = {g: j for j, g in enumerate(self.floats)}
        bf16 = any("BF16" in fps[i].meta.get("dtypes", []) for i in self.floats)
        keys = list(dict.fromkeys(k for f in fps for k in f.blocks))
        K, masks, eqs, excls, self.keys = [], [], [], [], []
        for k in keys:
            have = [i for i in range(n) if k in fps[i].blocks]
            cols = max({fps[i].blocks[k].shape[1] for i in have},
                       key=lambda c: sum(fps[i].blocks[k].shape[1] == c for i in have))
            have = [i for i in have if fps[i].blocks[k].shape[1] == cols]
            if len(have) < 2:
                continue
            rows = min(len(fps[i].blocks[k]) for i in have)
            x = np.stack([fps[i].blocks[k][:rows].astype(np.float32).ravel() for i in have])
            for j, i in enumerate(have):  # q/k de GGUF: elegir el orden de filas que mejor encaja
                alt = fps[i].alt.get(k)
                if alt is not None and len(alt) >= rows:
                    others = np.delete(x, j, axis=0)
                    cand = alt[:rows].astype(np.float32).ravel()
                    if np.linalg.norm(others - cand, axis=1).min() < np.linalg.norm(others - x[j], axis=1).min():
                        x[j] = cand
            kk = np.full((n, n), np.nan)
            x64 = x.astype(np.float64)
            kk[np.ix_(have, have)] = x64 @ x64.T
            K.append(kk)
            self.keys.append(k)
            # igualdad exacta (en la rejilla común) y coincidencias conjuntas, solo entre floats
            nf = len(self.floats)
            fl = [(j, fpos[i]) for j, i in enumerate(have) if i in fpos]
            eq = np.full((nf, nf), np.nan, dtype=np.float32)
            mk = np.full((nf, nf, nf), np.nan, dtype=np.float32)
            ex = np.full((nf, nf, nf), np.nan, dtype=np.float32)
            if fl:
                rows_x, pos = [a for a, _ in fl], [b for _, b in fl]
                grid = _grid(x[rows_x], bf16)
                for a, c in enumerate(pos):
                    ne = (grid != grid[a]).astype(np.float32)
                    joint = ne @ ne.T / ne.shape[1]
                    p = np.diag(joint)
                    eq[c, pos] = 1 - p
                    mk[c][np.ix_(pos, pos)] = joint / (np.outer(p, p) + 1e-12)
                    ex[c][np.ix_(pos, pos)] = p[None, :] - joint  # P(C=A y C≠B)
            eqs.append(eq)
            masks.append(mk)
            excls.append(ex)
        self.K = np.array(K)  # [clave, nodo, nodo]
        self._mask = np.array(masks)  # [clave, C, A, B] sobre floats
        self._excl = np.array(excls)
        self._fpos = fpos
        diag = np.einsum("kii->ki", self.K)
        d2 = diag[:, :, None] + diag[:, None, :] - 2 * self.K
        self.rel = np.sqrt(np.clip(d2, 0, None)) / (np.sqrt(np.sqrt(diag[:, :, None] * diag[:, None, :])) + 1e-30)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            self.dist = np.nanmedian(self.rel, axis=0)
            self.coverage = np.isfinite(self.rel).mean(axis=0)
            eqa = np.array(eqs)
            self.frac_equal = np.full((n, n), np.nan)
            self.frac_equal[np.ix_(self.floats, self.floats)] = np.nanmean(eqa, axis=0)
        self.dist[~np.isfinite(self.dist)] = np.inf
        self.dist[self.coverage < 0.4] = np.inf
        np.fill_diagonal(self.dist, 0.0)

    def around(self, c: int) -> Around:
        K = self.K
        g = K - K[:, :, [c]] - K[:, [c], :] + K[:, [c], [c]][:, :, None]
        u = np.sqrt(np.clip(np.einsum("kii->ki", g), 0, None))
        copy = u < COPY_EPS * np.sqrt(K[:, c, c])[:, None]
        copy[:, c] = False
        ok = ~(copy[:, :, None] | copy[:, None, :]) & np.isfinite(g)
        gaa, gbb = u[:, :, None] ** 2, u[:, None, :] ** 2
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            cos = np.where(ok, g / (u[:, :, None] * u[:, None, :] + 1e-30), np.nan)
            w2 = gaa + gbb - 2 * g
            t = np.where(ok, (gaa - g) / (w2 + 1e-30), np.nan)
            res_abs = np.where(ok, np.sqrt(np.clip(gaa - (gaa - g) ** 2 / (w2 + 1e-30), 0, None)), np.nan)
            res = res_abs / (np.minimum(u[:, :, None], u[:, None, :]) + 1e-30)
            n = K.shape[1]
            mask = np.full((n, n), np.nan)
            excl = np.full((n, n), np.nan)
            if c in self._fpos:
                excl[np.ix_(self.floats, self.floats)] = np.nanmedian(self._excl[:, self._fpos[c]], axis=0)
                mk = np.where(ok[np.ix_(range(len(K)), self.floats, self.floats)], self._mask[:, self._fpos[c]], np.nan)
                mask[np.ix_(self.floats, self.floats)] = np.nanmedian(mk, axis=0)
            shared = 1 - np.nanmedian(np.where(ok, g / (gaa + 1e-30), np.nan), axis=0)
            around = Around(np.nanmedian(cos, axis=0), np.nanmedian(np.abs(cos), axis=0), np.nanmedian(res, axis=0), mask, t, ok.sum(axis=0),
                            np.where(np.isfinite(u), copy, False).sum(axis=0) / np.maximum(np.isfinite(u).sum(axis=0), 1), shared, res_abs, excl, u,
                            g, copy)
        return around

    def affine_fit(self, around: Around, parents: list[int]) -> tuple[float, list[float]]:
        """Ajusta C ≈ Σ wᵢ·Pᵢ con Σ wᵢ = 1 por tensor. Devuelve (residuo mediano relativo al padre
        más cercano, pesos medianos)."""
        res, ws = [], []
        for k in range(len(self.K)):
            g = around.gram[k][np.ix_(parents, parents)]
            if not np.isfinite(g).all() or around.copy[k, parents].any():
                continue
            w = np.linalg.solve(g + 1e-9 * np.trace(g) * np.eye(len(g)), np.ones(len(g)))
            w /= w.sum()
            res.append(float(np.sqrt(max(w @ g @ w, 0.0)) / np.sqrt(np.diag(g).min())))
            ws.append(w)
        if not res:
            return 1.0, []
        return float(np.median(res)), [float(x) for x in np.median(np.array(ws), axis=0)]
