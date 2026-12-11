"""Línea de comandos: huellas, reconstrucción, evaluación y familia sintética."""

from __future__ import annotations

import json
from pathlib import Path

import typer
import yaml

from .evaluate import card_baseline, evaluate, format_report
from .fingerprint import get_fingerprint
from .graph import Options, reconstruct
from .manifest import load_manifest
from .showcase import dataset, render_showcase
from .viz import render_html

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Linaje de modelos a partir de muestras de sus pesos.")
CACHE = typer.Option(Path("cache/fingerprints"), help="Directorio de caché de huellas.")


def _fingerprints(manifest: Path, cache: Path, refresh: bool = False):
    nodes = load_manifest(manifest)
    fps = []
    for n in nodes:
        fp = get_fingerprint(n.id, n.repo, n.revision, n.file, n.path, cache_dir=cache, refresh=refresh)
        m = fp.meta
        typer.echo(f"{n.id:32s} {'/'.join(m['dtypes']):18s} {m['bytes_read'] / 1e6:6.1f} MB leídos de {m['total_bytes'] / 1e9:6.2f} GB")
        fps.append(fp)
    return nodes, fps


@app.command()
def fingerprint(manifest: Path, cache: Path = CACHE, refresh: bool = False):
    """Calcula (o recupera de caché) la huella de cada modelo del manifiesto."""
    _fingerprints(manifest, cache, refresh)


@app.command()
def build(manifest: Path, out: Path = Path("out"), cache: Path = CACHE,
          root: str = typer.Option("oldest", help="oldest (created_at del Hub solo para la raíz; sin fechas usa centroid) o centroid (solo pesos)."),
          use_dates: bool = typer.Option(False, help="Ablación: exigir además que los padres sean anteriores."),
          title: str = "Linaje inferido a partir de los pesos"):
    """Reconstruye el grafo, lo evalúa si el manifiesto trae linaje documentado y genera el HTML."""
    nodes, fps = _fingerprints(manifest, cache)
    lin = reconstruct(fps, Options(root=root, use_dates=use_dates))
    out.mkdir(parents=True, exist_ok=True)
    (out / "lineage.json").write_text(json.dumps(lin.to_json(), indent=1, ensure_ascii=False))
    rows, report = None, ""
    if any(n.type for n in nodes):
        res = evaluate(lin, nodes)
        rows = res["rows"]
        report = format_report(res, "Frente al linaje documentado") + "\n" + format_report(
            evaluate(lin, nodes, revised=True), "Con el GT revisado en los nodos disputados")
        base_file = manifest.with_suffix(".card_base_model.json")
        if base_file.exists():
            report += f"\nLínea base (etiqueta base_model de la card): {card_baseline(nodes, json.loads(base_file.read_text()))}\n"
        (out / "report.md").write_text(report)
        typer.echo("\n" + report)
    read = sum(f.meta["bytes_read"] for f in fps)
    total = sum(f.meta["total_bytes"] for f in fps)
    sub = f"{len(nodes)} modelos · {read / 1e6:.0f} MB leídos de {total / 1e9:.0f} GB ({100 * read / total:.2f} %) · raíz: {root}"
    page = render_html(lin, out / "graph.html", title, rows, sub)
    typer.echo(f"Grafo: {page}")


@app.command()
def showcase(manifests: list[Path], out: Path = Path("out/index.html"), cache: Path = CACHE,
             root: str = "oldest", title: str = "Genealogía de modelos a partir de sus pesos"):
    """Página de presentación: un árbol radial interactivo por manifiesto, en un solo HTML."""
    sets = []
    for manifest in manifests:
        nodes, fps = _fingerprints(manifest, cache)
        lin = reconstruct(fps, Options(root=root))
        doc = yaml.safe_load(manifest.read_text()) or {}
        res = evaluate(lin, nodes) if any(n.type for n in nodes) else None
        base_file = manifest.with_suffix(".card_base_model.json")
        card = card_baseline(nodes, json.loads(base_file.read_text())) if res and base_file.exists() else None
        sets.append(dataset(lin, doc.get("name") or manifest.stem, res, card, doc.get("caveat") or ""))
    typer.echo(f"Presentación: {render_showcase(sets, out, title)}")


@app.command()
def synthetic(directory: Path, seed: int = 0):
    """Genera la familia sintética (linaje exacto) y su manifiesto."""
    from .synthetic import build_family

    typer.echo(build_family(directory, seed))


if __name__ == "__main__":
    app()
