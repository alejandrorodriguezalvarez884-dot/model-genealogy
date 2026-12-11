"""Vista de presentación: árbol filogenético radial e interactivo, una pestaña por familia.

El diseño (posiciones) se calcula aquí y es determinista; la página solo dibuja y anima.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import networkx as nx

from .graph import Lineage

RADIUS, MIN_STEP, KNEE = 330.0, 34.0, 0.004


def _stretch(d: float) -> float:
    """Escala logarítmica: casi todos los fine-tunes están a menos de 0,05 de su padre."""
    return math.log1p(d / KNEE)
KIND_ORDER = {"finetune": 0, "merge": 1, "quantization": 2, "base": 0}


def radial_layout(lin: Lineage) -> dict:
    """Árbol radial de la componente mayor. El radio crece con la distancia acumulada desde la raíz
    (longitud de rama = distancia entre pesos); cada nodo cuelga de su padre más cercano y los
    demás padres de un merge se dibujan como arcos. El resto de componentes van aparte."""
    incoming = defaultdict(list)
    for e in lin.edges:
        incoming[e.child].append(e)
    primary = {c: min(es, key=lambda e: e.distance) for c, es in incoming.items()}
    kids = defaultdict(list)
    for c, e in primary.items():
        kids[e.parent].append(c)

    def size(n: str) -> int:
        return 1 + sum(size(k) for k in kids[n])

    und = nx.Graph()
    und.add_nodes_from(lin.ids)
    und.add_edges_from((e.parent, e.child) for e in lin.edges)
    comps = sorted(nx.connected_components(und), key=lambda c: (-len(c), min(c)))
    main = comps[0]
    roots = sorted((n for n in main if n not in primary), key=lambda n: (-size(n), n))
    root, detached = roots[0], roots[1:]

    cum = {root: 0.0}
    order: list[str] = []

    def walk(n: str) -> None:
        children = sorted(kids[n], key=lambda k: (size(k) == 1, KIND_ORDER[lin.nodes[k]["kind"]], -size(k), k))
        if not children:
            order.append(n)
        for k in children:
            cum[k] = cum[n] + primary[k].distance
            walk(k)

    walk(root)
    far = max(cum.values()) or 1.0
    for d in detached:  # raíces de otra familia unidas solo por un merge: al borde, sin rama
        cum[d] = 0.7 * far
        walk(d)
    far = max(cum.values()) or 1.0

    angle: dict[str, float] = {}
    for i, leaf in enumerate(order):
        angle[leaf] = 2 * math.pi * (i + 0.5) / len(order)

    def settle(n: str) -> float:
        if n not in angle:
            angle[n] = sum(settle(k) for k in kids[n]) / len(kids[n])
        return angle[n]

    for r in [root, *detached]:
        settle(r)
    angle[root] = 0.0

    scale = RADIUS / _stretch(far)
    raw = {root: 0.0}

    def place(n: str) -> None:
        for k in kids[n]:
            raw[k] = max(_stretch(cum[k]) * scale, raw[n] + MIN_STEP)
            place(k)

    place(root)
    for d in detached:
        raw[d] = _stretch(cum[d]) * scale
        place(d)
    shrink = RADIUS / max(raw.values())
    rings = [{"d": d, "r": round(_stretch(d) * scale * shrink, 1)} for d in (0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8) if d < far]
    pos = {n: {"r": round(raw[n] * shrink, 1), "a": round(angle[n], 4), "leaf": not kids[n]} for n in raw}
    return {"root": root, "detached": detached, "pos": pos, "rings": rings,
            "primary": {c: e.parent for c, e in primary.items()},
            "islands": [sorted(c, key=lambda n: (n in primary, n)) for c in comps[1:]]}


def _mix_by_layer(detail: dict) -> list[dict]:
    """Peso del segundo padre por capa (media de los tensores de cada capa), si el merge lo trae."""
    layers = defaultdict(list)
    for key, t in (detail.get("t_by_tensor") or {}).items():
        m = re.match(r"L(\d+)\.", key)
        if m and t is not None and math.isfinite(t):
            layers[int(m.group(1))].append(min(1.0, max(0.0, t)))
    return [{"layer": k, "t": round(sum(v) / len(v), 3)} for k, v in sorted(layers.items())]


def dataset(lin: Lineage, name: str, res: dict | None = None, card=None, note: str = "") -> dict:
    """Todo lo que la página necesita de una familia: diseño, nodos, aristas y cifras."""
    lay = radial_layout(lin)
    truth = {r["id"]: r for r in (res or {}).get("rows", [])}
    nodes = {}
    for n in lin.ids:
        meta, t = lin.nodes[n], truth.get(n, {})
        es = sorted((e for e in lin.edges if e.child == n), key=lambda e: e.distance)
        detail = dict(es[0].detail) if es else {}
        mix = _mix_by_layer(detail)
        detail.pop("t_by_tensor", None)
        nodes[n] = {"kind": meta["kind"], "repo": meta.get("source"), "flags": meta.get("flags", []),
                    "parents": [e.parent for e in es], "dist": [round(e.distance, 4) for e in es],
                    "detail": detail, "mix": mix, "doc": t.get("gt_parents"), "ok": t.get("parent_ok"),
                    "disputed": bool(t.get("disputed")), "note": t.get("note"),
                    "mb": round((meta.get("bytes_read") or 0) / 1e6, 1), "gb": round((meta.get("total_bytes") or 0) / 1e9, 2),
                    **lay["pos"].get(n, {})}
    edges = [{"a": e.parent, "b": e.child, "kind": e.kind, "main": lay["primary"].get(e.child) == e.parent}
             for e in lin.edges if e.child in lay["pos"] and e.parent in lay["pos"]]
    doc_edges = [{"a": p, "b": n} for n, v in nodes.items() if v["ok"] is False
                 for p in v["doc"] or [] if p in lay["pos"] and n in lay["pos"] and p not in v["parents"]]
    read = sum(lin.nodes[n].get("bytes_read") or 0 for n in lin.ids)
    total = sum(lin.nodes[n].get("total_bytes") or 0 for n in lin.ids)
    stats = {"models": len(lin.ids), "read_mb": round(read / 1e6), "total_gb": round(total / 1e9, 1),
             "read_pct": round(100 * read / total, 2) if total else None}
    if res:
        mc = res["merge_counts"]
        stats |= {"parent": [res["parent"].hits, res["parent"].total], "base": [res["base"].hits, res["base"].total],
                  "merges": [mc["tp"], mc["tp"] + mc["fn"]], "merge_fp": mc["fp"]}
    if card is not None:
        stats["card"] = [card.hits, card.total]
    return {"name": name, "note": note, "root": lay["root"], "detached": lay["detached"], "rings": lay["rings"],
            "islands": lay["islands"], "nodes": nodes, "edges": edges, "doc_edges": doc_edges, "stats": stats}


def render_showcase(datasets: list[dict], out: str | Path, title: str = "Genealogía de modelos a partir de sus pesos") -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    page = _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(datasets, ensure_ascii=False).replace("</", "<\\/"))
    out.write_text(page, encoding="utf-8")
    return out


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--surface:#191919;--plane:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#383838;--ft:#338ced;--merge:#e76624;--quant:#00a888;--crit:#eb6263;--glow:rgba(51,140,237,.16)}
[data-theme=light]{--surface:#fff;--plane:#f9f9f9;--ink:#191919;--ink2:#666;--grid:#e4e4e4;--ft:#257de0;--merge:#f47230;--quant:#00b894;--crit:#dc3c3d;--glow:rgba(37,125,224,.10)}
*{box-sizing:border-box}html,body{margin:0}body{background:var(--plane);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1480px;margin:0 auto;padding:22px 24px 40px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:14px}
h1{font-size:22px;margin:0;letter-spacing:-.01em}header p{margin:3px 0 0;color:var(--ink2)}
button{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:6px 12px;cursor:pointer}
button:focus-visible,.node:focus-visible{outline:2px solid var(--ft);outline-offset:2px}
.tabs{display:flex;gap:6px;flex-wrap:wrap}.tabs button[aria-selected=true]{background:var(--ink);color:var(--plane);border-color:var(--ink)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0}
.tile{background:var(--surface);border:1px solid var(--grid);border-radius:12px;padding:12px 14px}
.tile b{display:block;font-size:26px;font-weight:650;letter-spacing:-.02em;line-height:1.15}.tile b small{font-size:14px;font-weight:500;color:var(--ink2)}
.tile span{color:var(--ink2);font-size:12.5px}.meter{height:4px;border-radius:2px;background:var(--grid);margin-top:8px;overflow:hidden}.meter i{display:block;height:100%;background:var(--ink);border-radius:2px}
.bar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;color:var(--ink2);font-size:13px;margin-bottom:10px}
.key{display:inline-flex;align-items:center;gap:6px;background:none;border:0;padding:2px 4px;color:var(--ink2)}.key[aria-pressed=false]{opacity:.4}
.spacer{flex:1}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:14px;align-items:start}
@media (max-width:980px){.wrap{grid-template-columns:1fr}}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:14px;padding:12px}
#stage{position:relative;overflow:hidden;background:radial-gradient(circle at 50% 50%,var(--glow),transparent 62%),var(--surface)}
#stage svg{display:block;width:100%;height:auto;max-height:82vh}
.ring{fill:none;stroke:var(--grid);stroke-width:1;stroke-dasharray:2 5}.ringlab{fill:var(--ink2);font-size:10px}
.edge{fill:none;stroke-width:2;stroke-linecap:round;opacity:.8}.edge.finetune{stroke:var(--ft)}.edge.merge{stroke:var(--merge)}
.edge.quantization{stroke:var(--quant);stroke-dasharray:1 5}.edge.second{stroke-dasharray:7 4;stroke-width:1.6;opacity:.7}
.edge.doc{stroke:var(--crit);stroke-width:1.4;stroke-dasharray:2 4;opacity:.9}.ringcap{fill:var(--ink2);font-size:10px}
.node{cursor:pointer;outline:none}.node .mark{stroke:var(--surface);stroke-width:2}
.node.base .mark{fill:var(--ink)}.node.finetune .mark{fill:var(--ft)}.node.merge .mark{fill:var(--merge)}.node.quantization .mark{fill:var(--quant)}
.node text{fill:var(--ink);font-size:11.5px;paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}
#stage .leader{stroke:var(--ink2);stroke-width:1;stroke-dasharray:1 4;opacity:.55}.node .halo{fill:none;stroke:var(--crit);stroke-width:2}.node .hit{fill:transparent}
.node.root text{font-size:13px;font-weight:650}.node text.inner{font-size:10.5px;fill:var(--ink2)}svg.dim .node.on text.inner{fill:var(--ink)}
svg.dim .edge,svg.dim .node{opacity:.13;transition:opacity .15s}svg.dim .edge.on{opacity:1;stroke-width:2.6}svg.dim .node.on{opacity:1}
.off{display:none}
@media (prefers-reduced-motion:no-preference){
 .grow .edge{stroke-dasharray:var(--len);stroke-dashoffset:var(--len);animation:draw .7s ease-out forwards;animation-delay:var(--delay)}
 .grow .node{opacity:0;animation:pop .35s ease-out forwards;animation-delay:var(--delay)}
 .grow .ring,.grow .ringlab{opacity:0;animation:pop .6s ease-out forwards}
 @keyframes draw{to{stroke-dashoffset:0}}@keyframes pop{to{opacity:1}}}
#panel{position:sticky;top:14px}#panel h2{font-size:15px;margin:0 0 2px;word-break:break-all}#panel .sub{color:var(--ink2);font-size:12.5px;margin-bottom:10px;word-break:break-all}
.chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--grid);border-radius:999px;padding:2px 9px;font-size:12px;margin:0 6px 8px 0}
.chip.bad{border-color:var(--crit)}.dot{width:8px;height:8px;border-radius:50%;flex:none}
dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:12.5px}dt{color:var(--ink2)}dd{margin:0;word-break:break-word}
h3{font-size:12px;font-weight:500;color:var(--ink2);margin:14px 0 6px}
.mix{display:grid;grid-template-columns:28px 1fr 38px;gap:3px 6px;align-items:center;font-size:11px;color:var(--ink2)}
.mix .track{height:8px;border-radius:2px;background:var(--grid);overflow:hidden}.mix .track i{display:block;height:100%;background:var(--merge);border-radius:2px}
.path{display:flex;flex-wrap:wrap;gap:4px;align-items:center;font-size:12px}.path span{border:1px solid var(--grid);border-radius:6px;padding:1px 6px}
.islands{margin-top:14px}.islands h3{margin-top:0}.isl{display:inline-flex;gap:6px;align-items:center;flex-wrap:wrap;border:1px solid var(--grid);border-radius:10px;padding:5px 9px;margin:0 8px 8px 0;font-size:12.5px;background:var(--surface);color:var(--ink);cursor:pointer}
.note{color:var(--ink2);font-size:12.5px;margin:10px 2px 0}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}th{color:var(--ink2);font-weight:500}
[hidden]{display:none!important}
</style></head><body><main>
<header><div><h1>__TITLE__</h1><p>Cada rama mide lo que cambiaron los pesos. Nada de esto sale de la model card.</p></div>
<div class="tabs" role="tablist" id="tabs"></div></header>
<section class="tiles" id="tiles"></section>
<div class="bar" id="legend"></div>
<div class="wrap"><div><div class="card" id="stage"></div><p class="note" id="note"></p>
<div class="islands" id="islands"></div></div>
<aside class="card" id="panel"></aside></div>
<div class="card" id="table" hidden style="margin-top:14px;overflow:auto"></div>
</main><script>
const DATA=__DATA__;
const NS='http://www.w3.org/2000/svg',C=510,RIM=344,LABEL={finetune:'fine-tune',merge:'merge',quantization:'cuantización',base:'raíz'};
const KINDS=[['finetune','fine-tune'],['merge','merge (varios padres)'],['quantization','cuantización']];
let cur=0,pinned=null,hidden=new Set();
const $=id=>document.getElementById(id);
const el=(t,a={},p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.append(e);return e};
const h=(t,a={},txt)=>{const e=document.createElement(t);for(const k in a)e.setAttribute(k,a[k]);if(txt!=null)e.textContent=txt;return e};
const xy=(r,a)=>[C+r*Math.sin(a),C-r*Math.cos(a)];
const es=n=>n.toLocaleString('es-ES');
function link(p,q){const[x0,y0]=xy(p.r,p.a),[x1,y1]=xy(q.r,q.a);if(p.r<1)return`M${x0},${y0}L${x1},${y1}`;
 const m=(p.r+q.r)/2,[a,b]=xy(m,p.a),[c,d]=xy(m,q.a);return`M${x0},${y0}C${a},${b} ${c},${d} ${x1},${y1}`}
function arc(p,q,pull){const[x0,y0]=xy(p.r,p.a),[x1,y1]=xy(q.r,q.a),mx=(x0+x1)/2,my=(y0+y1)/2;
 return`M${x0},${y0}Q${C+(mx-C)*pull},${C+(my-C)*pull} ${x1},${y1}`}
function mark(g,kind,x,y,big){if(kind==='quantization')return el('rect',{class:'mark',x:x-4.5,y:y-4.5,width:9,height:9,rx:2},g);
 if(kind==='merge')return el('path',{class:'mark',d:`M${x},${y-7}l7,7 -7,7 -7,-7z`},g);return el('circle',{class:'mark',cx:x,cy:y,r:big?8:5},g)}
function swatch(kind){const s=document.createElementNS(NS,'svg');s.setAttribute('width',kind==='line-doc'?26:14);s.setAttribute('height',14);
 if(kind==='line-doc')el('line',{class:'edge doc',x1:1,y1:7,x2:25,y2:7},s);else{const g=el('g',{class:'node '+kind},s);mark(g,kind,7,7,false)}return s}

function tiles(d){const t=$('tiles'),s=d.stats;t.textContent='';
 const add=(big,small,label,frac)=>{const c=h('div',{class:'tile'}),b=h('b',{},big);if(small)b.append(h('small',{},' '+small));c.append(b,h('span',{},label));
  if(frac!=null){const m=h('div',{class:'meter'}),i=h('i');i.style.width=(100*frac)+'%';m.append(i);c.append(m)}t.append(c)};
 if(s.parent)add(s.parent[0]+'/'+s.parent[1],'',"padres directos acertados",s.parent[0]/s.parent[1]);
 if(s.merges)add(s.merges[0]+'/'+s.merges[1],s.merge_fp+' falsos','merges detectados',s.merges[1]?s.merges[0]/s.merges[1]:0);
 if(s.card)add(s.card[0]+'/'+s.card[1],'','acierta la etiqueta base_model de la card',s.card[0]/s.card[1]);
 if(s.read_pct!=null)add(es(s.read_pct)+' %','de '+es(s.total_gb)+' GB','de los pesos leídos ('+es(s.read_mb)+' MB)',null);
 add(String(s.models),'','modelos analizados',null)}

function legend(d){const l=$('legend');l.textContent='';
 for(const[k,name]of KINDS){const b=h('button',{class:'key',type:'button','aria-pressed':!hidden.has(k)});b.append(swatch(k),name);
  b.onclick=()=>{hidden.has(k)?hidden.delete(k):hidden.add(k);draw(false)};l.append(b)}
 const r=h('span',{class:'key'});r.append(swatch('base'),'raíz de familia');l.append(r);
 if(d.doc_edges.length||Object.values(d.nodes).some(n=>n.ok===false)){const c=h('span',{class:'key'});c.append(swatch('line-doc'),'≠ card: lo que declara la documentación');l.append(c)}
 l.append(h('span',{class:'spacer'}));
 const tb=h('button',{type:'button'},$('table').hidden?'Ver como tabla':'Ocultar tabla');tb.onclick=()=>{$('table').hidden=!$('table').hidden;tb.textContent=$('table').hidden?'Ver como tabla':'Ocultar tabla'};
 const th=h('button',{type:'button'},'Claro / oscuro');th.onclick=()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==='dark'?'light':'dark'};l.append(tb,th)}

function ancestors(d,id){const seen=new Set([id]),stack=[id];while(stack.length){const n=stack.pop();for(const p of d.nodes[n].parents)if(!seen.has(p)){seen.add(p);stack.push(p)}}return seen}
function lineagePath(d,id){const out=[id];let n=id;while(d.nodes[n].parents.length){n=d.nodes[n].parents[0];out.unshift(n)}return out}

function panel(d,id){const p=$('panel');p.textContent='';
 if(!id){p.append(h('h2',{},'Explora el árbol'),h('div',{class:'sub'},'Pasa el cursor por un modelo para ver su ascendencia; haz clic para fijarlo.'));
  const dl=h('dl');[['Centro','el modelo raíz de la familia'],['Radio','distancia acumulada entre pesos desde la raíz'],['Línea continua','padre más cercano'],['Línea discontinua','otros padres de un merge']].forEach(([a,b])=>dl.append(h('dt',{},a),h('dd',{},b)));p.append(dl);return}
 const n=d.nodes[id];p.append(h('h2',{},id),h('div',{class:'sub'},n.repo||''));
 const chip=h('span',{class:'chip'}),dot=h('span',{class:'dot'});dot.style.background=`var(--${n.kind==='base'?'ink':n.kind==='finetune'?'ft':n.kind==='merge'?'merge':'quant'})`;chip.append(dot,LABEL[n.kind]);p.append(chip);
 if(n.ok===false)p.append(h('span',{class:'chip bad'},n.disputed?'≠ card (disputado)':'≠ card'));
 if(n.detail.lora_like)p.append(h('span',{class:'chip'},'delta de bajo rango (LoRA)'));
 const dl=h('dl'),row=(a,b)=>{if(b!=null&&b!=='')dl.append(h('dt',{},a),h('dd',{},b))};
 row('Padres inferidos',n.parents.length?n.parents.map((x,i)=>x+' ('+es(n.dist[i])+')').join(', '):'ninguno');
 if(n.doc)row('Padres documentados',n.doc.length?n.doc.join(', '):'ninguno');
 if(n.kind==='merge'){row('Método',n.detail.method);if(n.detail.weights)row('Pesos estimados',n.detail.weights.map(es).join(' / '));row('Residuo',n.detail.residual!=null?es(n.detail.residual):null);if(n.detail.incomplete)row('Aviso','falta un padre en el conjunto')}
 if(n.kind==='finetune'&&n.detail.frac_equal!=null)row('Valores idénticos al padre',es(Math.round(1000*n.detail.frac_equal)/10)+' %');
 if(n.kind==='quantization'&&n.detail.quant_types)row('Tipos',n.detail.quant_types.join(', '));
 row('Leído',es(n.mb)+' MB de '+es(n.gb)+' GB');if(n.flags.length)row('Avisos',n.flags.join('; '));if(n.note)row('Nota',n.note);p.append(dl);
 if(n.parents.length){p.append(h('h3',{},'Línea de ascendencia'));const w=h('div',{class:'path'});lineagePath(d,id).forEach((x,i)=>{if(i)w.append('→');w.append(h('span',{},x))});p.append(w)}
 if(n.mix.length&&n.parents.length===2){p.append(h('h3',{},'Mezcla por capa: peso de '+n.parents[1]));const m=h('div',{class:'mix'});
  for(const r of n.mix){const t=h('div',{class:'track'}),i=h('i');i.style.width=(100*r.t)+'%';t.append(i);m.append(h('span',{},'L'+r.layer),t,h('span',{},es(Math.round(100*r.t))+' %'))}p.append(m)}}

function focus(d,svg,id){if(!id){svg.classList.remove('dim');return}
 const keep=ancestors(d,id);for(const e of d.edges)if(e.a===id)keep.add(e.b);
 svg.classList.add('dim');svg.querySelectorAll('.on').forEach(e=>e.classList.remove('on'));
 svg.querySelectorAll('.edge').forEach(e=>{const a=e.dataset.a,b=e.dataset.b;if((keep.has(a)&&keep.has(b)&&(b===id||ancestors(d,id).has(b)))||a===id)e.classList.add('on')});
 svg.querySelectorAll('.node').forEach(n=>{if(keep.has(n.dataset.id))n.classList.add('on')})}

function table(d){const t=$('table');t.textContent='';const tb=h('table'),hd=h('tr');['Modelo','Tipo','Padres inferidos','Distancia','Padres documentados','Avisos'].forEach(x=>hd.append(h('th',{},x)));
 const head=h('thead');head.append(hd);const body=h('tbody');for(const[id,n]of Object.entries(d.nodes)){const r=h('tr');
  [id,LABEL[n.kind],n.parents.join(', ')||'—',n.dist.map(es).join(', ')||'—',(n.doc?n.doc.join(', ')||'—':'')+(n.ok===false?' ✗':''),n.flags.join('; ')].forEach(x=>r.append(h('td',{},x)));body.append(r)}
 tb.append(head,body);t.append(tb)}

function draw(animate){const d=DATA[cur],stage=$('stage');stage.textContent='';
 const svg=el('svg',{viewBox:`0 0 ${2*C} ${2*C}`,role:'img','aria-label':'Árbol radial de linaje de '+d.name,class:animate?'grow':''},stage);
 for(const r of d.rings){el('circle',{class:'ring',cx:C,cy:C,r:r.r},svg);el('text',{class:'ringlab',x:C+4,y:C-r.r-3},svg).textContent=es(r.d)}
 if(d.rings.length)el('text',{class:'ringcap',x:14,y:2*C-12},svg).textContent='Anillos: distancia acumulada entre pesos desde la raíz (escala logarítmica, aproximada)';
 const vis=id=>d.nodes[id].r!=null&&!hidden.has(d.nodes[id].kind),depth=id=>lineagePath(d,id).length-1;
 const gE=el('g',{},svg),gN=el('g',{},svg);
 for(const e of d.edges){if(!vis(e.a)||!vis(e.b))continue;const p=d.nodes[e.a],q=d.nodes[e.b];
  const path=el('path',{class:`edge ${e.kind}${e.main?'':' second'}`,d:e.main?link(p,q):arc(p,q,.55),'data-a':e.a,'data-b':e.b},gE);
  if(animate&&e.main&&e.kind!=='quantization'){path.style.setProperty('--len',path.getTotalLength());path.style.setProperty('--delay',(depth(e.b)-1)*.28+'s')}
  else if(animate){path.style.animation='pop .5s ease-out forwards';path.style.opacity=0;path.style.animationDelay=(depth(e.b)*.28)+'s'}}
 for(const e of d.doc_edges){if(!vis(e.a)||!vis(e.b))continue;const path=el('path',{class:'edge doc',d:arc(d.nodes[e.a],d.nodes[e.b],.8),'data-a':e.a,'data-b':e.b},gE);
  if(animate){path.style.animation='pop .5s ease-out forwards';path.style.opacity=0;path.style.animationDelay='1.4s'}}
 for(const[id,n]of Object.entries(d.nodes)){if(!vis(id))continue;const[x,y]=xy(n.r,n.a),isRoot=id===d.root;
  const g=el('g',{class:`node ${n.kind}${isRoot?' root':''}`,'data-id':id,tabindex:0,role:'button','aria-label':id+', '+LABEL[n.kind]},gN);
  if(animate)g.style.setProperty('--delay',(depth(id)*.28+.2)+'s');
  if(n.ok===false)el('circle',{class:'halo',cx:x,cy:y,r:10.5},g);mark(g,n.kind,x,y,isRoot);
  const t=el('text',{},g);t.textContent=id+(n.ok===false?' ≠ card':'');
  if(isRoot){t.setAttribute('x',x);t.setAttribute('y',y+24);t.setAttribute('text-anchor','middle')}
  else if(!n.leaf){t.setAttribute('x',x);t.setAttribute('y',y-(n.ok===false?15:10));t.setAttribute('text-anchor','middle');t.setAttribute('class','inner')}
  else{const deg=n.a*180/Math.PI,flip=deg>180,off=n.ok===false?15:11;let lx=x,ly=y;
   if(n.leaf&&n.r<RIM-20){[lx,ly]=xy(RIM,n.a);const[sx,sy]=xy(n.r+(n.ok===false?13:9),n.a),[ex,ey]=xy(RIM+6,n.a);el('line',{class:'leader',x1:sx,y1:sy,x2:ex,y2:ey},g)}
   t.setAttribute('transform',`translate(${lx},${ly}) rotate(${flip?deg+90:deg-90})`);
   t.setAttribute('x',flip?-off:off);t.setAttribute('y',4);t.setAttribute('text-anchor',flip?'end':'start')}
  el('circle',{class:'hit',cx:x,cy:y,r:14},g);
  const show=()=>{if(!pinned){focus(d,svg,id);panel(d,id)}};
  g.addEventListener('mouseenter',show);g.addEventListener('focus',show);
  g.addEventListener('click',ev=>{ev.stopPropagation();pinned=pinned===id?null:id;focus(d,svg,id);panel(d,id)});
  g.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();g.dispatchEvent(new Event('click'))}});
  g.addEventListener('mouseleave',()=>{if(!pinned){focus(d,svg,null);panel(d,null)}})}
 svg.addEventListener('click',()=>{pinned=null;focus(d,svg,null);panel(d,null)});
 if(pinned&&vis(pinned)){focus(d,svg,pinned);panel(d,pinned)}else{pinned=null;panel(d,null)}
 const isl=$('islands');isl.textContent='';
 if(d.islands.length){isl.append(h('h3',{},'Fuera de la familia (controles y modelos sin parentesco detectado)'));
  for(const group of d.islands){const b=h('button',{class:'isl',type:'button'});group.forEach((id,i)=>{if(i)b.append('→');const s=h('span',{class:'dot'});const k=d.nodes[id].kind;
    s.style.background=`var(--${k==='base'?'ink':k==='finetune'?'ft':k==='merge'?'merge':'quant'})`;if(k==='quantization')s.style.borderRadius='2px';b.append(s,id)});
   b.onclick=ev=>{ev.stopPropagation();pinned=null;panel(d,group[group.length-1]);focus(d,svg,null)};isl.append(b)}}
 $('note').textContent=d.note;legend(d);tiles(d);table(d)}

const tabs=$('tabs');DATA.forEach((d,i)=>{const b=h('button',{type:'button',role:'tab','aria-selected':i===0},d.name);
 b.onclick=()=>{cur=i;pinned=null;tabs.querySelectorAll('button').forEach((x,j)=>x.setAttribute('aria-selected',j===i));draw(true)};tabs.append(b)});
if(DATA.length<2)tabs.hidden=true;
draw(true);
</script></body></html>
"""
