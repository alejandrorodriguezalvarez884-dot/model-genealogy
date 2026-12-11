"""Visualización del grafo de linaje como HTML autocontenido (SVG + un poco de JS)."""

from __future__ import annotations

import html
import json
from pathlib import Path

import networkx as nx

from .graph import Lineage

KIND_LABEL = {"finetune": "fine-tune", "merge": "merge", "quantization": "cuantización", "base": "raíz"}
COL_W, ROW_H, PAD_X, PAD_Y, LABEL_W = 250, 26, 24, 34, 205


def _layout(lin: Lineage) -> dict[str, tuple[float, float]]:
    """Capas por distancia máxima a una raíz (izquierda → derecha); dentro de cada capa se
    ordena por la posición media de los padres para reducir cruces."""
    g = lin.digraph()
    layer = {}
    for n in nx.topological_sort(g):
        layer[n] = 1 + max((layer[p] for p in g.predecessors(n)), default=-1)
    cols: dict[int, list[str]] = {}
    for n in lin.ids:
        cols.setdefault(layer[n], []).append(n)
    y: dict[str, float] = {}
    for depth in sorted(cols):
        def key(n: str):
            ps = [y[p] for p in g.predecessors(n)]
            return (sum(ps) / len(ps) if ps else 1e9, lin.nodes[n].get("family", 0), n)
        for i, n in enumerate(sorted(cols[depth], key=key)):
            y[n] = i
    tallest = max(len(c) for c in cols.values())
    return {n: (PAD_X + layer[n] * COL_W, PAD_Y + (y[n] + (tallest - len(cols[layer[n]])) / 2) * ROW_H) for n in lin.ids}


def render_html(lin: Lineage, out: str | Path, title: str = "Linaje inferido", rows: list[dict] | None = None,
                subtitle: str = "") -> Path:
    pos = _layout(lin)
    truth = {r["id"]: r for r in rows or []}
    width = max(x for x, _ in pos.values()) + LABEL_W + PAD_X
    height = max(y for _, y in pos.values()) + PAD_Y
    svg = [f'<svg viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" height="{height:.0f}" role="img" '
           f'aria-label="{html.escape(title)}">']
    for e in lin.edges:
        (x1, y1), (x2, y2) = pos[e.parent], pos[e.child]
        mx = (x1 + x2) / 2
        svg.append(f'<path class="edge {e.kind}" data-a="{html.escape(e.parent)}" data-b="{html.escape(e.child)}" '
                   f'd="M{x1 + 6:.1f},{y1:.1f} C{mx:.1f},{y1:.1f} {mx:.1f},{y2:.1f} {x2 - 6:.1f},{y2:.1f}"/>')
    info = {}
    for n in lin.ids:
        x, y = pos[n]
        meta = lin.nodes[n]
        t = truth.get(n, {})
        wrong = t.get("parent_ok") is False
        cls = f'node {meta["kind"]}' + (" wrong" if wrong else "")
        shape = (f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="2"/>' if meta["kind"] == "quantization"
                 else f'<path d="M{x:.1f},{y - 6.5:.1f} l6.5,6.5 -6.5,6.5 -6.5,-6.5z"/>' if meta["kind"] == "merge"
                 else f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6 if meta["kind"] == "base" else 5}"/>')
        mark = " ≠ card" if wrong else ""
        svg.append(f'<g class="{cls}" data-id="{html.escape(n)}" tabindex="0">{shape}'
                   f'<text x="{x + 11:.1f}" y="{y + 4:.1f}">{html.escape(n)}<tspan class="flag">{mark}</tspan></text>'
                   f'<rect class="hit" x="{x - 10:.1f}" y="{y - ROW_H / 2:.1f}" width="{LABEL_W}" height="{ROW_H}"/></g>')
        edges = [e for e in lin.edges if e.child == n]
        detail = {k: v for k, v in (edges[0].detail if edges else {}).items() if k != "t_by_tensor"}
        info[n] = {"tipo": KIND_LABEL[meta["kind"]], "padres": lin.parents(n), "repo": meta.get("source"),
                   "distancia": [round(e.distance, 4) for e in edges], "detalle": detail, "avisos": meta["flags"],
                   "documentado": t.get("gt_parents"), "nota": t.get("note"),
                   "leído": f'{(meta.get("bytes_read") or 0) / 1e6:.1f} MB de {(meta.get("total_bytes") or 0) / 1e9:.2f} GB'}
    svg.append("</svg>")
    table = ["<table><thead><tr><th>Modelo</th><th>Tipo</th><th>Padres inferidos</th><th>Distancia</th>"
             "<th>Padres documentados</th><th>Avisos</th></tr></thead><tbody>"]
    for n in lin.ids:
        i = info[n]
        ok = truth.get(n, {}).get("parent_ok")
        table.append(f"<tr><td>{html.escape(n)}</td><td>{i['tipo']}</td><td>{html.escape(', '.join(i['padres']) or '—')}</td>"
                     f"<td>{', '.join(map(str, i['distancia'])) or '—'}</td>"
                     f"<td>{html.escape(', '.join(i['documentado'] or []) or '—')}{' ✗' if ok is False else ''}</td>"
                     f"<td>{html.escape('; '.join(i['avisos']))}</td></tr>")
    table.append("</tbody></table>")
    page = _TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__SUB__", html.escape(subtitle)) \
        .replace("__SVG__", "\n".join(svg)).replace("__TABLE__", "\n".join(table)) \
        .replace("__INFO__", json.dumps(info, ensure_ascii=False))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


_TEMPLATE = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--surface:#fff;--plane:#f9f9f9;--ink:#191919;--ink2:#666;--grid:#e4e4e4;--ft:#257de0;--merge:#f47230;--quant:#00b894;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){:root{--surface:#191919;--plane:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#383838;--ft:#338ced;--merge:#e76624;--quant:#00a888}}
*{box-sizing:border-box}body{margin:0;background:var(--plane);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1500px;margin:0 auto;padding:24px}h1{font-size:20px;margin:0 0 2px}p.sub{margin:0 0 14px;color:var(--ink2)}
.bar{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin-bottom:10px;color:var(--ink2);font-size:13px}
.key{display:inline-flex;align-items:center;gap:6px}.key svg{flex:none}
button{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--grid);border-radius:6px;padding:4px 10px;cursor:pointer}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;align-items:start}
@media (max-width:900px){.wrap{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:12px}.scroll{overflow:auto}
.edge{fill:none;stroke-width:1.5;opacity:.75}.edge.finetune{stroke:var(--ft)}.edge.merge{stroke:var(--merge);stroke-dasharray:6 3}
.edge.quantization{stroke:var(--quant);stroke-dasharray:1.5 3.5;stroke-linecap:round}
.node circle,.node rect:not(.hit),.node path{stroke:var(--surface);stroke-width:2}.node.base circle{fill:var(--ink)}
.node.finetune circle{fill:var(--ft)}.node.merge path{fill:var(--merge)}.node.quantization rect:not(.hit){fill:var(--quant)}
.node text{fill:var(--ink);font-size:12px;paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}.node .flag{fill:var(--crit);font-weight:600}.key .node rect{fill:var(--quant)}.node .hit{fill:transparent;stroke:none;cursor:pointer}
.node.wrong circle,.node.wrong path,.node.wrong rect:not(.hit){stroke:var(--crit)}
svg.dim .edge{opacity:.12}svg.dim .node{opacity:.3}svg.dim .edge.on{opacity:1;stroke-width:2.2}svg.dim .node.on{opacity:1}
#panel h2{font-size:14px;margin:0 0 6px;word-break:break-all}#panel dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:12.5px}
#panel dt{color:var(--ink2)}#panel dd{margin:0;word-break:break-word}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:500}[hidden]{display:none}
</style></head><body><main>
<h1>__TITLE__</h1><p class="sub">__SUB__</p>
<div class="bar">
<span class="key"><svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" class="edge finetune"/></svg>fine-tune</span>
<span class="key"><svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" class="edge merge"/></svg>merge (varios padres)</span>
<span class="key"><svg width="26" height="10"><line x1="0" y1="5" x2="26" y2="5" class="edge quantization"/></svg>cuantización</span>
<span class="key"><svg width="12" height="12" class="node base"><circle cx="6" cy="6" r="5"/></svg>raíz de familia</span>
<span class="key" style="color:var(--crit);font-weight:600">≠ card</span><span>padre inferido distinto del documentado</span>
<button id="toggle" type="button">Ver como tabla</button></div>
<div class="wrap"><div class="card scroll" id="graph">__SVG__</div>
<aside class="card" id="panel"><h2>Pasa el cursor por un modelo</h2><dl></dl></aside></div>
<div class="card scroll" id="table" hidden>__TABLE__</div>
</main><script>
const info=__INFO__,svg=document.querySelector('#graph svg'),panel=document.getElementById('panel');
const fmt=v=>Array.isArray(v)?(v.length?v.join(', '):'—'):(v&&typeof v==='object'?Object.entries(v).map(([k,x])=>k+': '+(Array.isArray(x)?x.join(' / '):x)).join(' · '):(v??'—'));
function show(id){const i=info[id];panel.querySelector('h2').textContent=id;const dl=panel.querySelector('dl');dl.textContent='';
 for(const[k,v]of Object.entries(i)){if(v==null||(Array.isArray(v)&&!v.length&&k!=='padres')||(typeof v==='object'&&!Array.isArray(v)&&!Object.keys(v).length))continue;
  const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=fmt(v);dl.append(dt,dd)}
 svg.classList.add('dim');svg.querySelectorAll('.on').forEach(e=>e.classList.remove('on'));const keep=new Set([id]);
 svg.querySelectorAll('.edge').forEach(e=>{if(e.dataset.a===id||e.dataset.b===id){e.classList.add('on');keep.add(e.dataset.a);keep.add(e.dataset.b)}});
 svg.querySelectorAll('.node').forEach(n=>{if(keep.has(n.dataset.id))n.classList.add('on')})}
svg.querySelectorAll('.node').forEach(n=>{n.addEventListener('mouseenter',()=>show(n.dataset.id));n.addEventListener('focus',()=>show(n.dataset.id));n.addEventListener('click',()=>show(n.dataset.id))});
svg.addEventListener('mouseleave',()=>svg.classList.remove('dim'));
document.getElementById('toggle').onclick=e=>{const t=document.getElementById('table'),g=document.querySelector('.wrap');t.hidden=!t.hidden;g.hidden=!t.hidden;e.target.textContent=t.hidden?'Ver como tabla':'Ver como grafo'};
</script></body></html>
"""
