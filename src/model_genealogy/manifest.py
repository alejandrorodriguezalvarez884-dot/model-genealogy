"""Node manifest (models to analyse) with their documented lineage, if known."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Node:
    id: str
    repo: str | None = None
    revision: str | None = None
    file: str | None = None  # specific file or pattern (GGUF)
    path: str | None = None  # local directory instead of a repo
    # --- ground truth (optional) ---
    type: str | None = None  # base | finetune | merge | quantization
    parents: list[str] = field(default_factory=list)  # direct parents within the set
    external_parents: list[str] = field(default_factory=list)  # parents outside the set
    alt_parents: list[str] = field(default_factory=list)  # revised GT: what the weights say when they contradict the card
    parents_unknown: bool = False  # undocumented lineage: excluded from the parent metric
    base: str | None = None  # family root; None = unknown
    evidence: str | None = None
    note: str | None = None


def load_manifest(path: str | Path) -> list[Node]:
    raw = yaml.safe_load(Path(path).read_text())
    root = Path(path).parent
    nodes = []
    for item in raw["nodes"]:
        n = Node(**item)
        if n.path and not Path(n.path).is_absolute():
            n.path = str(root / n.path)
        nodes.append(n)
    ids = {n.id for n in nodes}
    for n in nodes:
        missing = [p for p in n.parents if p not in ids]
        if missing:
            raise ValueError(f"{n.id}: parents not declared in the manifest: {missing}")
    return nodes
