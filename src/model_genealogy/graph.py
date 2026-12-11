"""Reconstrucción del grafo de linaje (DAG: los merges tienen varios padres)."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np

from .compare import Geometry, pair_stats, profile_distance
from .fingerprint import Fingerprint


@dataclass
class Options:
    family_threshold: float = 0.9  # distancia N1 máxima dentro de una familia (no emparentados ≈ √2)
    merge_candidates: int = 64  # vecinos más cercanos que se prueban como padres de un merge
    min_mixed: int = 3  # tensores mínimos en los que C difiere de ambos padres
    residual_max: float = 0.5  # residuo máximo de la interpolación para aceptar un merge lineal
    identical_min: float = 0.5  # fracción de valores idénticos bit a bit que prueba derivación directa
    chain_cos_max: float = 0.15  # test de cadena: cos(G-P, C-P) máximo para aceptar a P como padre de C
    chain_shared_min: float = 0.7  # y C debe conservar al menos esta fracción del delta G→P
    partial_between_max: float = -0.3  # merge con explicación parcial (falta un padre en el conjunto)
    between_max: float = -0.5  # cos(A-C, B-C) por debajo => C entre A y B (merge lineal/SLERP)
    mask_max: float = 0.9  # P(C≠A y C≠B)/(P(C≠A)·P(C≠B)) por debajo => merge con máscara (TIES/DARE)
    copy_mix_min: float = 0.1  # mezcla por copia de tensores enteros de ambos padres
    trio_between_max: float = -0.2  # en un merge de 3, cada padre se opone a algún otro respecto a C
    pair_good_enough: float = 0.05  # si dos padres ya explican C con este residuo, no se busca un tercero
    third_parent_gain: float = 0.5  # un trío debe reducir el residuo del mejor par al menos a la mitad
    lowrank_min: float = 0.9  # energía en 16 valores singulares => delta de rango bajo (LoRA)
    profile_threshold: float = 0.1  # N2: misma familia por estadísticos invariantes
    mask_min_exclusive: float = 0.1  # fracción mínima de valores que C toma solo de cada padre
    exact_fit: float = 0.02  # residuo por debajo del cual dos explicaciones se consideran equivalentes
    nn_residual_max: float = 0.7  # residuo del merge / distancia al vecino más cercano
    extrapolation_between_min: float = 0.9  # C colineal con A y B pero fuera del segmento
    extrapolation_residual_max: float = 0.1
    constant_t_spread: float = 0.02  # dispersión de t entre tensores por debajo de la cual el merge es lineal puro
    root: str = "oldest"  # "oldest" (created_at del Hub, solo para la raíz; sin fechas cae a centroid) | "centroid" (solo pesos)
    use_dates: bool = False  # ablación: created_at también para restringir padres (deben ser anteriores)


@dataclass
class Edge:
    parent: str
    child: str
    kind: str  # finetune | merge | quantization
    distance: float
    detail: dict = field(default_factory=dict)


@dataclass
class Lineage:
    nodes: dict[str, dict]
    edges: list[Edge]
    ids: list[str]
    dist: np.ndarray

    def parents(self, node: str) -> list[str]:
        return sorted(e.parent for e in self.edges if e.child == node)

    def roots_of(self, node: str) -> list[str]:
        g = self.digraph()
        return sorted(a for a in nx.ancestors(g, node) | {node} if g.in_degree(a) == 0)

    def digraph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(self.ids)
        g.add_edges_from((e.parent, e.child) for e in self.edges)
        return g

    def to_json(self) -> dict:
        return {"nodes": self.nodes, "edges": [asdict(e) for e in self.edges], "ids": self.ids,
                "dist": [[None if not np.isfinite(x) else round(float(x), 5) for x in r] for r in self.dist]}


def _detect_merge(c: int, cands: list[int], geo: Geometry, opt: Options, partial: bool = False):
    """Busca el par (o trío) de padres que mejor explica C como combinación. Devuelve
    (padres, detalle) o None. Con `partial` acepta explicaciones incompletas: C queda claramente
    entre dos nodos pero con residuo alto, señal de que falta algún padre en el conjunto."""
    ar = geo.around(c)
    # distancia al vecino más cercano por tensor: un merge solo es creíble si deja menos sin
    # explicar que «C es un fine-tune de su vecino más cercano». Sin esto, cualquier nodo
    # próximo al punto medio de dos modelos lejanos parecería una mezcla de ambos.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nn = np.nanmin(ar.u[:, cands], axis=1)

        def nn_residual(a: int, b: int) -> float:
            v = np.nanmedian(ar.res_abs[:, a, b] / (nn + 1e-30))
            return float(v) if np.isfinite(v) else 0.0

    best = None
    for a, b in combinations(cands, 2):
        mixed = ar.n_mixed[a, b]
        enough = mixed >= opt.min_mixed
        geometric = enough and (ar.between[a, b] < opt.partial_between_max or ar.between[a, b] > opt.extrapolation_between_min)
        if geometric and nn_residual(a, b) > opt.nn_residual_max:
            enough_geo = False
        else:
            enough_geo = enough
        if partial:
            linear = enough_geo and ar.between[a, b] < opt.partial_between_max
        else:
            linear = enough_geo and ar.between[a, b] < opt.between_max and ar.residual[a, b] < opt.residual_max
        # con máscara, ambos padres deben aportar valores en exclusiva
        masked = enough and ar.mask[a, b] < opt.mask_max and min(ar.exclusive[a, b], ar.exclusive[b, a]) >= opt.mask_min_exclusive
        # mezcla por copia de tensores enteros: unos solo de A y otros solo de B
        only_a = float((ar.copy[:, a] & ~ar.copy[:, b]).mean())
        only_b = float((ar.copy[:, b] & ~ar.copy[:, a]).mean())
        copymix = min(only_a, only_b) >= opt.copy_mix_min and (mixed == 0 or linear)
        # C en la misma recta que A y B pero fuera del segmento: peso negativo (task arithmetic)
        extra = enough_geo and not partial and ar.between[a, b] > opt.extrapolation_between_min \
            and ar.residual[a, b] < opt.extrapolation_residual_max
        if not (linear or masked or copymix or extra):
            continue
        # puntuación: cuánto se desvía C de la combinación; menor es mejor. Una extrapolación
        # solo se elige si no hay ninguna explicación por interpolación.
        score = min(ar.residual[a, b] if linear else 1.0, ar.mask[a, b] if masked else 1.0)
        if mixed == 0:
            score = 0.0
        if extra and not (linear or masked or copymix):
            score = 2.0 + ar.residual[a, b]
        # a igualdad de ajuste (ternas colineales), los padres más cercanos
        exact = score < opt.exact_fit
        key = (0.0 if exact else float(score), float(geo.dist[c, a] + geo.dist[c, b]) if exact else 0.0)
        if best is None or key < best[0]:
            method = "linear" if linear else ("mask" if masked else ("copy" if copymix else "extrapolation"))
            best = (key, (a, b), method)
    if best is None:
        return None
    _, (a, b), method = best
    parents = [a, b]
    t = ar.t[:, a, b]
    mixed_t = t[np.isfinite(t)]
    t = np.where(np.isfinite(t), t, np.where(ar.copy[:, a], 0.0, np.where(ar.copy[:, b], 1.0, np.nan)))
    tm = float(np.nanmean(t)) if np.isfinite(t).any() else 0.5
    detail = {"method": method, "between": round(float(ar.between[a, b]), 3), "mask": round(float(ar.mask[a, b]), 3),
              "residual": round(float(ar.residual[a, b]), 3), "weights": [round(1 - tm, 3), round(tm, 3)],
              "t_spread": round(float(mixed_t.std()), 4) if len(mixed_t) else None,
              "t_by_tensor": {k: round(float(v), 3) for k, v in zip(geo.keys, t) if np.isfinite(v)}}
    if partial:
        detail["incomplete"] = True
        return parents, detail
    # ¿tres padres? Tríos en los que cada padre queda en el lado opuesto de C respecto a algún
    # otro; se aceptan solo si explican C claramente mejor que el mejor par (parsimonia).
    r2 = geo.affine_fit(ar, [a, b])[0] if method == "linear" else 0.0
    if r2 > opt.pair_good_enough:
        best3 = None
        for trio in combinations(cands, 3):
            opposed = {x for p, q in combinations(trio, 2) if ar.between[p, q] < opt.trio_between_max for x in (p, q)}
            if len(opposed) == 3:
                r3, w3 = geo.affine_fit(ar, list(trio))
                if min(w3, default=0) > 0.05 and (best3 is None or r3 < best3[0]):
                    best3 = (r3, trio, w3)
        if best3 and best3[0] < opt.third_parent_gain * r2:
            parents = list(best3[1])
            detail |= {"residual": round(best3[0], 3), "weights": [round(x, 3) for x in best3[2]],
                       "residual_best_pair": round(r2, 3)}
            detail.pop("t_by_tensor")
    return parents, detail


def reconstruct(fps: list[Fingerprint], opt: Options | None = None) -> Lineage:
    opt = opt or Options()
    ids = [f.node_id for f in fps]
    n = len(fps)
    geo = Geometry(fps)
    dist = geo.dist
    quant = [f.quantized for f in fps]
    dates = [f.meta.get("created_at") or "" for f in fps]
    by_date = opt.use_dates or opt.root == "oldest"
    nodes = {f.node_id: {"quantized": f.quantized, "quant_types": f.meta.get("quant_types", []),
                         "format": f.meta.get("format"), "arch": f.meta.get("arch"),
                         "source": f.meta.get("source"), "created_at": f.meta.get("created_at"),
                         "bytes_read": f.meta.get("bytes_read"), "total_bytes": f.meta.get("total_bytes"),
                         "flags": []} for f in fps}
    edges: list[Edge] = []

    # 0) duplicados exactos (resubidas): se colapsan en un representante. Los pesos no dicen
    #    cuál es el original; se toma el más antiguo si se permiten fechas, si no el primero.
    dup_of: dict[int, int] = {}
    all_floats = [i for i in range(n) if not quant[i]]
    for i in all_floats:
        if i in dup_of:
            continue
        group = [j for j in all_floats if j != i and j not in dup_of and dist[i, j] < 1e-7 and geo.frac_equal[i, j] > 0.999]
        if group:
            members = sorted([i, *group], key=(lambda x: (dates[x] or "9", x)) if by_date else None)
            for j in members[1:]:
                dup_of[j] = members[0]
    for j, rep in dup_of.items():
        edges.append(Edge(ids[rep], ids[j], "finetune", 0.0, {"identical": True, "frac_equal": 1.0,
                                                               "lowrank_energy": 0.0, "lora_like": False}))
        nodes[ids[j]]["flags"].append(f"pesos idénticos a {ids[rep]} (resubida)")
    reps = [i for i in all_floats if i not in dup_of]

    # 1) familias: componentes conexas bajo el umbral de distancia N1
    fam_graph = nx.Graph()
    fam_graph.add_nodes_from(range(n))
    fam_graph.add_edges_from((i, j) for i in range(n) for j in range(i + 1, n) if dist[i, j] < opt.family_threshold)
    families = [sorted(c) for c in nx.connected_components(fam_graph)]
    for fi, fam in enumerate(families):
        for i in fam:
            nodes[ids[i]]["family"] = fi

    # aviso: N2 (estadísticos invariantes) casi idéntico a otro modelo con el que N1 no casa
    for i in range(n):
        if len(families[nodes[ids[i]]["family"]]) > 1:
            continue
        near = [(profile_distance(fps[i], fps[j]), j) for j in range(n)
                if i != j and fps[i].meta.get("arch") == fps[j].meta.get("arch")]
        if near and min(near)[0] < opt.profile_threshold:
            nodes[ids[i]]["flags"].append(f"posible permutación u ofuscación de la familia de {ids[min(near)[1]]}")

    # 2) merges: geometría de tríos frente a todos los floats comparables (también de otras
    #    familias: un merge puede mezclar dos linajes)
    def candidates(c: int, exclude: set[int] = frozenset()) -> list[int]:
        out = [x for x in reps if x != c and x not in exclude and np.isfinite(dist[c, x])]
        if opt.use_dates and dates[c]:
            out = [x for x in out if dates[x] and dates[x] < dates[c]]
        return sorted(out, key=lambda x: dist[c, x])[: opt.merge_candidates]

    merges: dict[int, tuple[list[int], dict]] = {}
    for c in reps:
        cands = candidates(c)
        if len(cands) >= 2 and (found := _detect_merge(c, cands, geo, opt)):
            merges[c] = found

    # ternas colineales: C = interpolación(A, B) equivale a A = extrapolación(C, B). Se prefiere
    # la interpolación, salvo cuando el coeficiente es constante en todos los tensores (merge
    # lineal, no SLERP por capas), del nodo interior dependen otros modelos y del exterior
    # ninguno: entonces el derivado es el exterior.
    nearest = {i: min((x for x in reps if x != i), key=lambda x: dist[i, x], default=None) for i in range(n)}

    def dependents(x: int, triple: set[int]) -> int:
        return sum(1 for i in range(n) if i not in triple and nearest[i] == x)

    # dos nodos exteriores de la misma recta se reclaman mutuamente (A = 2C − B y B = 2C − A):
    # el derivado es el de estadísticos más distorsionados respecto al nodo interior
    for a in [c for c, (_, d) in merges.items() if d["method"] == "extrapolation"]:
        if a not in merges:
            continue
        for b in merges[a][0]:
            if b in merges and merges[b][1]["method"] == "extrapolation" and a in merges[b][0]:
                inner = next(iter(set(merges[a][0]) - {b}))
                natural = a if profile_distance(fps[a], fps[inner]) < profile_distance(fps[b], fps[inner]) else b
                del merges[natural]
                break
    for a in [c for c, (_, d) in merges.items() if d["method"] == "extrapolation"]:
        if a not in merges:
            continue
        keep = True
        for c in merges[a][0]:
            if c in merges and a in merges[c][0]:
                dc = merges[c][1]
                triple = {a, c, *merges[c][0]}
                flip = (dc["method"] == "linear" and dc["residual"] < opt.extrapolation_residual_max
                        and (dc.get("t_spread") or 0) < opt.constant_t_spread
                        and dependents(c, triple) > 0 and dependents(a, triple) == 0)
                if flip:
                    del merges[c]
                else:
                    keep = False
        if not keep:
            del merges[a]

    # alias colineales: si C = f(X, P) y P es a su vez un merge de (X, Y) en la misma recta, la
    # explicación más simple es C = f(X, Y)
    for c, (ps, d) in merges.items():
        if len(ps) != 2 or d["residual"] >= opt.exact_fit or d["method"] not in ("linear", "extrapolation"):
            continue
        for i, p in enumerate(ps):
            x = ps[1 - i]
            if p in merges and len(merges[p][0]) == 2 and x in merges[p][0] and merges[p][1]["residual"] < opt.exact_fit:
                y = next(z for z in merges[p][0] if z != x)
                ar = geo.around(c)
                if y != c and np.isfinite(ar.residual[x, y]) and ar.residual[x, y] < opt.exact_fit:
                    tm = float(np.nanmean(ar.t[:, x, y]))
                    merges[c] = ([x, y], d | {"residual": round(float(ar.residual[x, y]), 3),
                                              "between": round(float(ar.between[x, y]), 3),
                                              "weights": [round(1 - tm, 3), round(tm, 3)]})
                    merges[c][1].pop("t_by_tensor", None)
                    break

    # segunda vuelta: merges explicados solo a medias (falta algún padre en el conjunto);
    # no pueden apoyarse en nodos que ya descienden de ellos
    g1 = nx.DiGraph((p, c) for c, (ps, _) in merges.items() for p in ps)
    for c in reps:
        if c in merges:
            continue
        down = nx.descendants(g1, c) if c in g1 else set()
        cands = candidates(c, down)
        if len(cands) >= 2 and (found := _detect_merge(c, cands, geo, opt, partial=True)):
            merges[c] = found
    # ciclos entre merges (A padre de B y B padre de A): se descarta el de peor ajuste
    g = nx.DiGraph((p, c) for c, (ps, _) in merges.items() for p in ps)
    while True:
        try:
            cyc = nx.find_cycle(g)
        except nx.NetworkXNoCycle:
            break
        worst = max({v for _, v in cyc}, key=lambda c: min(merges[c][1]["residual"], merges[c][1]["mask"]))
        g.remove_edges_from([(p, worst) for p in merges[worst][0]])
        del merges[worst]
    for c, (ps, detail) in merges.items():
        for p in ps:
            edges.append(Edge(ids[p], ids[c], "merge", float(dist[p, c]), detail))
    dg = nx.DiGraph((p, c) for c, (ps, _) in merges.items() for p in ps)
    dg.add_nodes_from(reps)
    arounds: dict[int, object] = {}

    for fam in families:
        floats = [i for i in fam if i in reps]
        if not floats:
            continue
        # 3) raíz. La geometría fija el árbol pero no su orientación (ver README): «centroid»
        #    toma el nodo no fusionado con menor distancia mediana al resto; «oldest», el más
        #    antiguo según created_at del Hub.
        cand_roots = [i for i in floats if i not in merges] or floats
        if by_date and all(dates[i] for i in cand_roots):
            root = min(cand_roots, key=lambda i: dates[i])
        else:
            root = min(cand_roots, key=lambda i: np.median([dist[i, j] for j in floats if j != i] or [0]))
        nodes[ids[root]]["root"] = True

        # 4) resto de nodos, de más cerca a más lejos de la raíz: el padre es el nodo más cercano
        #    que (a) no desciende de C, (b) está más cerca de la raíz y (c) pasa el test de cadena:
        #    visto desde el candidato P, C no «vuelve» hacia los padres de P (cos(G-P, C-P) ≈ 0)
        #    y conserva el delta G→P. Dos hermanos entrenados con datos parecidos quedan cerca,
        #    pero no pasan el test. Una fracción alta de valores idénticos bit a bit es prueba
        #    directa y lo salta. Un merge queda más cerca de la raíz que sus padres y los
        #    «atrae»: no se acepta como padre de C si alguno de sus padres puede descender de C.
        parent: dict[int, int] = {}
        order = sorted((i for i in floats if i != root and i not in merges), key=lambda i: dist[root, i])

        def around(x: int):
            if x not in arounds:
                arounds[x] = geo.around(x)
            return arounds[x]

        def chain_ok(x: int, c: int) -> bool:
            if x == root or geo.frac_equal[c, x] >= opt.identical_min:
                return True
            ar = around(x)
            for g_ in dg.predecessors(x):
                if np.isfinite(ar.between[g_, c]) and (ar.between[g_, c] >= opt.chain_cos_max or ar.shared[g_, c] < opt.chain_shared_min):
                    return False
            return dg.in_degree(x) > 0

        def plausible_descendant(c: int, a: int) -> bool:
            """¿Podría A descender de C? (cadena raíz→C→A). Sirve para no colgar a C de un merge
            cuyos padres aún no están colocados pero derivan de C."""
            ar = around(c)
            cos, kept = ar.between_abs[root, a], ar.shared[root, a]
            return bool(np.isfinite(cos) and cos < opt.chain_cos_max and kept >= opt.chain_shared_min
                        and dist[c, a] < dist[root, a])

        def blocked(x: int, c: int) -> bool:
            for m in ({x} | nx.ancestors(dg, x)) & set(merges):
                if any(a != c and plausible_descendant(c, a) for a in merges[m][0]):
                    return True
            return False

        for c in order:
            banned = nx.descendants(dg, c) | {c}
            if opt.use_dates and dates[c]:
                pool = [x for x in floats if x not in banned and dates[x] < dates[c]]
            else:
                pool = [x for x in floats if x not in banned and dist[root, x] < dist[root, c]]
            parent[c] = next((x for x in sorted(pool, key=lambda x: dist[c, x])
                              if chain_ok(x, c) and not blocked(x, c)), root)
            dg.add_edge(parent[c], c)
        for c, p in parent.items():
            s = pair_stats(fps[p], fps[c])
            edges.append(Edge(ids[p], ids[c], "finetune", float(dist[p, c]),
                              {"lowrank_energy": round(s.lowrank, 3), "frac_equal": round(s.frac_equal, 3),
                               "frac_tensors_copied": round(s.frac_copied, 3),
                               "lora_like": bool(s.lowrank >= opt.lowrank_min)}))

        # 5) cuantizaciones: el formato lo dice el propio fichero; padre = float más cercano
        for q in (i for i in fam if quant[i]):
            p = min(floats, key=lambda x: dist[q, x], default=None)
            if p is not None:
                edges.append(Edge(ids[p], ids[q], "quantization", float(dist[p, q]),
                                  {"quant_types": fps[q].meta.get("quant_types", [])}))

    for nid in ids:
        kinds = {e.kind for e in edges if e.child == nid}
        nodes[nid]["kind"] = next(iter(kinds)) if kinds else ("quantization" if nodes[nid]["quantized"] else "base")
    return Lineage(nodes, edges, ids, dist)
