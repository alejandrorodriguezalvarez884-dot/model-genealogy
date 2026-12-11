"""Lineage graph reconstruction (a DAG: merges have several parents)."""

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
    family_threshold: float = 0.9  # max N1 distance within a family (unrelated ≈ √2)
    merge_candidates: int = 64  # nearest neighbours tried as parents of a merge
    min_mixed: int = 3  # min tensors in which C differs from both parents
    residual_max: float = 0.5  # max interpolation residual to accept a linear merge
    identical_min: float = 0.5  # fraction of bit-identical values that proves direct derivation
    chain_cos_max: float = 0.15  # chain test: max cos(G-P, C-P) to accept P as parent of C
    chain_shared_min: float = 0.7  # and C must keep at least this fraction of the G→P delta
    partial_between_max: float = -0.3  # partially explained merge (a parent is missing from the set)
    between_max: float = -0.5  # cos(A-C, B-C) below this => C between A and B (linear/SLERP merge)
    mask_max: float = 0.9  # P(C≠A and C≠B)/(P(C≠A)·P(C≠B)) below this => masked merge (TIES/DARE)
    copy_mix_min: float = 0.1  # mix made by copying whole tensors from both parents
    trio_between_max: float = -0.2  # in a 3-way merge, each parent opposes some other one relative to C
    pair_good_enough: float = 0.05  # if two parents already explain C with this residual, no third is sought
    third_parent_gain: float = 0.5  # a trio must at least halve the best pair's residual
    lowrank_min: float = 0.9  # energy in 16 singular values => low-rank delta (LoRA)
    profile_threshold: float = 0.1  # N2: same family by invariant statistics
    mask_min_exclusive: float = 0.1  # min fraction of values C takes from each parent alone
    exact_fit: float = 0.02  # residual below which two explanations count as equivalent
    nn_residual_max: float = 0.7  # merge residual / distance to the nearest neighbour
    extrapolation_between_min: float = 0.9  # C collinear with A and B but outside the segment
    extrapolation_residual_max: float = 0.1
    constant_t_spread: float = 0.02  # spread of t across tensors below which the merge is purely linear
    root: str = "oldest"  # "oldest" (Hub created_at, root only; falls back to centroid without dates) | "centroid" (weights only)
    use_dates: bool = False  # ablation: created_at also restricts parents (they must be older)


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
    """Finds the pair (or trio) of parents that best explains C as a combination. Returns
    (parents, detail) or None. With `partial` it accepts incomplete explanations: C clearly lies
    between two nodes but with a high residual, a sign that some parent is missing from the set."""
    ar = geo.around(c)
    # per-tensor distance to the nearest neighbour: a merge is only credible if it leaves less
    # unexplained than "C is a fine-tune of its nearest neighbour". Without this, any node
    # near the midpoint of two distant models would look like a mix of both.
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
        # with a mask, both parents must contribute values exclusively
        masked = enough and ar.mask[a, b] < opt.mask_max and min(ar.exclusive[a, b], ar.exclusive[b, a]) >= opt.mask_min_exclusive
        # mix by copying whole tensors: some only from A, others only from B
        only_a = float((ar.copy[:, a] & ~ar.copy[:, b]).mean())
        only_b = float((ar.copy[:, b] & ~ar.copy[:, a]).mean())
        copymix = min(only_a, only_b) >= opt.copy_mix_min and (mixed == 0 or linear)
        # C on the same line as A and B but outside the segment: negative weight (task arithmetic)
        extra = enough_geo and not partial and ar.between[a, b] > opt.extrapolation_between_min \
            and ar.residual[a, b] < opt.extrapolation_residual_max
        if not (linear or masked or copymix or extra):
            continue
        # score: how far C deviates from the combination; lower is better. An extrapolation
        # is only chosen if there is no interpolation explanation.
        score = min(ar.residual[a, b] if linear else 1.0, ar.mask[a, b] if masked else 1.0)
        if mixed == 0:
            score = 0.0
        if extra and not (linear or masked or copymix):
            score = 2.0 + ar.residual[a, b]
        # on equal fit (collinear triples), prefer the nearest parents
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
    # three parents? Trios in which each parent lies on the opposite side of C from some
    # other; accepted only if they explain C clearly better than the best pair (parsimony).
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

    # 0) exact duplicates (re-uploads): collapsed into one representative. The weights do not
    #    say which is the original; the oldest is taken if dates are allowed, else the first.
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
        nodes[ids[j]]["flags"].append(f"weights identical to {ids[rep]} (re-upload)")
    reps = [i for i in all_floats if i not in dup_of]

    # 1) families: connected components under the N1 distance threshold
    fam_graph = nx.Graph()
    fam_graph.add_nodes_from(range(n))
    fam_graph.add_edges_from((i, j) for i in range(n) for j in range(i + 1, n) if dist[i, j] < opt.family_threshold)
    families = [sorted(c) for c in nx.connected_components(fam_graph)]
    for fi, fam in enumerate(families):
        for i in fam:
            nodes[ids[i]]["family"] = fi

    # flag: N2 (invariant statistics) nearly identical to another model that N1 does not match
    for i in range(n):
        if len(families[nodes[ids[i]]["family"]]) > 1:
            continue
        near = [(profile_distance(fps[i], fps[j]), j) for j in range(n)
                if i != j and fps[i].meta.get("arch") == fps[j].meta.get("arch")]
        if near and min(near)[0] < opt.profile_threshold:
            nodes[ids[i]]["flags"].append(f"possible permutation or obfuscation of the family of {ids[min(near)[1]]}")

    # 2) merges: trio geometry against all comparable floats (including other families:
    #    a merge can mix two lineages)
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

    # collinear triples: C = interpolation(A, B) is equivalent to A = extrapolation(C, B).
    # Interpolation is preferred, unless the coefficient is constant across all tensors (linear
    # merge, not per-layer SLERP), other models depend on the inner node and none on the outer
    # one: then the outer node is the derived one.
    nearest = {i: min((x for x in reps if x != i), key=lambda x: dist[i, x], default=None) for i in range(n)}

    def dependents(x: int, triple: set[int]) -> int:
        return sum(1 for i in range(n) if i not in triple and nearest[i] == x)

    # two outer nodes on the same line claim each other (A = 2C − B and B = 2C − A):
    # the derived one is the one whose statistics are most distorted relative to the inner node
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

    # collinear aliases: if C = f(X, P) and P is itself a merge of (X, Y) on the same line,
    # the simplest explanation is C = f(X, Y)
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

    # second pass: merges only half explained (some parent is missing from the set);
    # they cannot rely on nodes that already descend from them
    g1 = nx.DiGraph((p, c) for c, (ps, _) in merges.items() for p in ps)
    for c in reps:
        if c in merges:
            continue
        down = nx.descendants(g1, c) if c in g1 else set()
        cands = candidates(c, down)
        if len(cands) >= 2 and (found := _detect_merge(c, cands, geo, opt, partial=True)):
            merges[c] = found
    # cycles between merges (A parent of B and B parent of A): the worst fit is dropped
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
        # 3) root. Geometry fixes the tree but not its orientation (see README): "centroid"
        #    takes the non-merged node with the smallest median distance to the rest; "oldest",
        #    the oldest by Hub created_at.
        cand_roots = [i for i in floats if i not in merges] or floats
        if by_date and all(dates[i] for i in cand_roots):
            root = min(cand_roots, key=lambda i: dates[i])
        else:
            root = min(cand_roots, key=lambda i: np.median([dist[i, j] for j in floats if j != i] or [0]))
        nodes[ids[root]]["root"] = True

        # 4) remaining nodes, nearest to farthest from the root: the parent is the nearest node
        #    that (a) does not descend from C, (b) is closer to the root and (c) passes the chain
        #    test: seen from candidate P, C does not "go back" towards P's parents
        #    (cos(G-P, C-P) ≈ 0) and keeps the G→P delta. Two siblings trained on similar data
        #    end up close, but fail the test. A high fraction of bit-identical values is direct
        #    proof and skips it. A merge lies closer to the root than its parents and "attracts"
        #    them: it is not accepted as parent of C if any of its parents may descend from C.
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
            """Could A descend from C? (chain root→C→A). Avoids hanging C under a merge whose
            parents are not placed yet but derive from C."""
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

        # 5) quantizations: the file itself states the format; parent = nearest float
        for q in (i for i in fam if quant[i]):
            p = min(floats, key=lambda x: dist[q, x], default=None)
            if p is not None:
                edges.append(Edge(ids[p], ids[q], "quantization", float(dist[p, q]),
                                  {"quant_types": fps[q].meta.get("quant_types", [])}))

    for nid in ids:
        kinds = {e.kind for e in edges if e.child == nid}
        nodes[nid]["kind"] = next(iter(kinds)) if kinds else ("quantization" if nodes[nid]["quantized"] else "base")
    return Lineage(nodes, edges, ids, dist)
