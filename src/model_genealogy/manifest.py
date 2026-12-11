"""Manifiesto de nodos (modelos a analizar) con su linaje documentado, si se conoce."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Node:
    id: str
    repo: str | None = None
    revision: str | None = None
    file: str | None = None  # fichero concreto o patrón (GGUF)
    path: str | None = None  # directorio local en vez de repo
    # --- ground truth (opcional) ---
    type: str | None = None  # base | finetune | merge | quantization
    parents: list[str] = field(default_factory=list)  # padres directos dentro del conjunto
    external_parents: list[str] = field(default_factory=list)  # padres fuera del conjunto
    alt_parents: list[str] = field(default_factory=list)  # GT revisado: lo que dicen los pesos si contradicen la card
    parents_unknown: bool = False  # linaje sin documentar: fuera de la métrica de padre
    base: str | None = None  # raíz de la familia; None = desconocida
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
            raise ValueError(f"{n.id}: padres no declarados en el manifiesto: {missing}")
    return nodes
