"""Evaluation of the reconstructed graph against the documented lineage."""

from __future__ import annotations

from dataclasses import dataclass

from .graph import Lineage
from .manifest import Node


@dataclass
class Score:
    hits: int
    total: int

    @property
    def acc(self) -> float:
        return self.hits / self.total if self.total else float("nan")

    def __str__(self) -> str:
        return f"{self.hits}/{self.total} ({100 * self.acc:.1f}%)" if self.total else "n/a"


def evaluate(lin: Lineage, nodes: list[Node], revised: bool = False) -> dict:
    """Metrics against the ground truth. With `revised`, disputed nodes are scored against the
    parent the weights point to (`alt_parents`) instead of the one stated in the model card."""
    rows, by_type = [], {}
    parent, base, undirected = Score(0, 0), Score(0, 0), Score(0, 0)
    adjacent = {frozenset((e.parent, e.child)) for e in lin.edges}
    kind_ok = Score(0, 0)
    tp = fp = fn = 0
    jacc = []
    for n in nodes:
        pred = lin.parents(n.id)
        kind = lin.nodes[n.id]["kind"]
        truth = sorted(n.alt_parents if revised and n.alt_parents else n.parents)
        scored = n.type != "base" and not n.parents_unknown and not n.external_parents
        ok = pred == truth if scored else None
        if scored:
            parent.total += 1
            parent.hits += ok
            for p in truth:  # edges recovered ignoring direction
                undirected.total += 1
                undirected.hits += frozenset((p, n.id)) in adjacent
            s = by_type.setdefault(n.type, Score(0, 0))
            s.total += 1
            s.hits += ok
        base_ok = None
        if n.base and n.base != "unknown":
            base_ok = lin.roots_of(n.id) == [n.base]
            base.total += 1
            base.hits += base_ok
        if n.type and not n.parents_unknown:
            kind_ok.total += 1
            kind_ok.hits += kind == n.type
            if not lin.nodes[n.id]["quantized"]:
                tp += n.type == "merge" and kind == "merge"
                fp += n.type != "merge" and kind == "merge"
                fn += n.type == "merge" and kind != "merge"
        if n.type == "merge" and not n.external_parents:
            a, b = set(pred), set(truth)
            jacc.append(len(a & b) / len(a | b) if a | b else 1.0)
        rows.append({"id": n.id, "type": n.type, "pred_kind": kind, "gt_parents": truth, "pred_parents": pred,
                     "parent_ok": ok, "base_ok": base_ok, "disputed": bool(n.alt_parents), "note": n.note})
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    read = sum(v.get("bytes_read") or 0 for v in lin.nodes.values())
    total = sum(v.get("total_bytes") or 0 for v in lin.nodes.values())
    return {
        "parent": parent, "undirected": undirected, "parent_by_type": by_type, "base": base, "kind": kind_ok,
        "merge_precision": prec, "merge_recall": rec,
        "merge_f1": 2 * prec * rec / (prec + rec) if prec + rec else float("nan"),
        "merge_counts": {"tp": tp, "fp": fp, "fn": fn},
        "merge_parent_jaccard": sum(jacc) / len(jacc) if jacc else float("nan"),
        "bytes_read": read, "bytes_total": total, "rows": rows,
    }


def card_baseline(nodes: list[Node], card_base: dict[str, list[str]], revised: bool = False) -> Score:
    """Baseline: take as parents whatever the model card's `base_model` tag declares."""
    by_repo = {}
    for n in nodes:
        if n.repo and not n.file:
            by_repo[n.repo.lower()] = n.id
    s = Score(0, 0)
    for n in nodes:
        if n.type == "base" or n.parents_unknown or n.external_parents:
            continue
        truth = sorted(n.alt_parents if revised and n.alt_parents else n.parents)
        declared = sorted(by_repo.get(r.lower(), f"?{r}") for r in card_base.get(n.id, []))
        s.total += 1
        s.hits += declared == truth
    return s


def format_report(res: dict, title: str = "") -> str:
    lines = [f"## {title}".rstrip(), ""]
    lines += ["| Metric | Result |", "|---|---|",
              f"| Direct parent (exact set) | {res['parent']} |"]
    for t, s in sorted(res["parent_by_type"].items()):
        lines.append(f"| · {t} | {s} |")
    lines.append(f"| Edges recovered ignoring direction | {res['undirected']} |")
    c = res["merge_counts"]
    lines += [
        f"| Base model (family root) | {res['base']} |",
        f"| Derivation type | {res['kind']} |",
        f"| Merge detection: precision | {100 * res['merge_precision']:.1f}% (TP {c['tp']}, FP {c['fp']}) |",
        f"| Merge detection: recall | {100 * res['merge_recall']:.1f}% (FN {c['fn']}) |",
        f"| Merge detection: F1 | {100 * res['merge_f1']:.1f}% |",
        f"| Merge parents: mean Jaccard | {res['merge_parent_jaccard']:.3f} |",
    ]
    if res["bytes_total"]:
        lines.append(f"| Bytes read | {res['bytes_read'] / 1e6:.0f} MB of {res['bytes_total'] / 1e9:.0f} GB "
                     f"({100 * res['bytes_read'] / res['bytes_total']:.2f}%) |")
    bad = [r for r in res["rows"] if r["parent_ok"] is False]
    if bad:
        lines += ["", "Direct parent misses:", ""]
        lines += [f"- `{r['id']}`: expected {r['gt_parents']}, predicted {r['pred_parents']}"
                  + (" (disputed)" if r["disputed"] else "") for r in bad]
    return "\n".join(lines) + "\n"
