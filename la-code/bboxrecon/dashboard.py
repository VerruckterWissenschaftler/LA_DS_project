"""Дашборд для аналізу згенерованого датасету (епізодів протоколу дропауту).

Два варіанти:
* plot_overview(episodes)      — matplotlib-фігура для Jupyter;
* build_html_dashboard(...)     — самодостатній інтерактивний HTML
  (vanilla JS + canvas, без CDN): фільтри, KPI, розподіли, перегляд епізоду.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .dropout import burst_lengths

COORDS = ["cx", "cy", "w", "h"]


# ----------------------------------------------------------------------------
# Агрегації (спільні для matplotlib і HTML)
# ----------------------------------------------------------------------------
def summary_table(episodes) -> list[dict]:
    """Агрегати по (source, mode, missing_rate)."""
    groups = defaultdict(list)
    for e in episodes:
        groups[(e.source, e.config.mode, e.config.missing_rate)].append(e)
    rows = []
    for (src, mode, p), eps in sorted(groups.items()):
        res = np.concatenate([(e.y - e.gt)[e.mask] for e in eps])
        bl = np.concatenate([burst_lengths(e.mask) for e in eps] or [np.zeros(0)])
        rows.append({
            "source": src, "mode": mode, "target_rate": p, "n_episodes": len(eps),
            "realized_rate": float(np.mean([e.stats["missing_rate"] for e in eps])),
            "mean_burst": float(bl.mean()) if bl.size else 0.0,
            "max_burst": int(bl.max()) if bl.size else 0,
            **{f"noise_std_{c}": float(res[:, k].std()) for k, c in enumerate(COORDS)},
        })
    return rows


# ----------------------------------------------------------------------------
# Matplotlib
# ----------------------------------------------------------------------------
def plot_overview(episodes, episode_idx: int = 0, figsize=(15, 10)):
    import matplotlib.pyplot as plt

    colors = {"random": "#2a78c8", "bursty": "#e0702a"}
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(3, 4)

    # 1. target vs realized
    ax = fig.add_subplot(gs[0, 0])
    for mode, c in colors.items():
        pts = [(e.config.missing_rate, e.stats["missing_rate"]) for e in episodes if e.config.mode == mode]
        if pts:
            x, y = np.array(pts).T
            ax.scatter(x + (0.005 if mode == "bursty" else -0.005), y, s=10, alpha=.5, c=c, label=mode)
    lim = [0, max(0.6, max(e.config.missing_rate for e in episodes) + .1)]
    ax.plot(lim, lim, "k--", lw=.8)
    ax.set(title="Цільовий vs фактичний % пропусків", xlabel="target p", ylabel="realized")
    ax.legend()

    # 2. burst length histogram
    ax = fig.add_subplot(gs[0, 1])
    for mode, c in colors.items():
        bl = np.concatenate([burst_lengths(e.mask) for e in episodes if e.config.mode == mode] or [np.zeros(0)])
        if bl.size:
            ax.hist(bl, bins=np.arange(1, min(bl.max(), 60) + 2) - .5, alpha=.55, color=c, label=mode, density=True)
    ax.set(title="Довжина серій пропусків", xlabel="кадрів", yscale="log")
    ax.legend()

    # 3. noise residuals
    ax = fig.add_subplot(gs[0, 2])
    res = np.concatenate([(e.y - e.gt)[e.mask] for e in episodes])
    for k, c in enumerate(COORDS):
        ax.hist(res[:, k], bins=60, histtype="step", label=f"{c} σ={res[:, k].std():.2f}", density=True)
    ax.set(title="Шум вимірювань y − gt (спостережені)")
    ax.legend(fontsize=8)

    # 4. track lengths
    ax = fig.add_subplot(gs[0, 3])
    for src in sorted({e.source for e in episodes}):
        ax.hist([e.gt.shape[0] for e in episodes if e.source == src], bins=30, alpha=.6, label=src)
    ax.set(title="Довжина треків T", xlabel="кадрів")
    ax.legend()

    # 5. episode viewer
    e = episodes[episode_idx]
    t = np.arange(e.gt.shape[0])
    ax = fig.add_subplot(gs[1:, 0:2])
    ax.plot(e.gt[:, 0], e.gt[:, 1], "k-", lw=1, label="GT")
    ax.scatter(e.y[:, 0], e.y[:, 1], s=8, c="#2a78c8", label="спостереження")
    ax.scatter(e.gt[~e.mask, 0], e.gt[~e.mask, 1], s=8, c="#d33", marker="x", label="пропущено")
    ax.invert_yaxis()
    ax.set(title=f"Епізод #{episode_idx}: {e.source}/{e.track_id} · {e.config.mode} p={e.config.missing_rate}",
           xlabel="cx", ylabel="cy")
    ax.legend()
    for k, c in enumerate(COORDS):
        ax = fig.add_subplot(gs[1 + k // 2, 2 + k % 2])
        ax.plot(t, e.gt[:, k], "k-", lw=1)
        ax.plot(t, e.y[:, k], ".", ms=3, c="#2a78c8")
        for s in np.flatnonzero(~e.mask):
            ax.axvspan(s - .5, s + .5, color="#d33", alpha=.12, lw=0)
        ax.set(title=c, xlabel="t")
    return fig


# ----------------------------------------------------------------------------
# HTML
# ----------------------------------------------------------------------------
def _episode_payload(e, i):
    r = lambda a: np.round(a, 2).tolist()  # noqa: E731
    y = [np.round(row, 2).tolist() if ok else None for row, ok in zip(e.y, e.mask)]
    return {
        "i": i, "src": e.source, "tid": e.track_id, "mode": e.config.mode,
        "p": e.config.missing_rate, "sigma": list(e.config.sigma), "seed": e.seed,
        "stats": e.stats, "gt": r(e.gt), "y": y, "mask": e.mask.astype(int).tolist(),
        "bursts": burst_lengths(e.mask).tolist(),
    }


def build_html_dashboard(episodes, out_path: str, title: str = "Аналіз датасету: дропаут bbox",
                         max_episodes: int = 600) -> str:
    """Записує інтерактивний HTML-дашборд. Повертає шлях."""
    eps = episodes
    if len(eps) > max_episodes:
        idx = np.linspace(0, len(eps) - 1, max_episodes).astype(int)
        eps = [episodes[i] for i in idx]
    data = {"episodes": [_episode_payload(e, i) for i, e in enumerate(eps)],
            "n_total": len(episodes)}
    html = _HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


_HTML = r"""<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mut:#6b6b66;--line:#e3e2dc;--rnd:#2a78c8;--bst:#e0702a;--miss:#d33;}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#242422;--ink:#ecebe6;--mut:#a09f98;--line:#3a3936;}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:20px 28px 8px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mut)}
.bar{display:flex;gap:14px;flex-wrap:wrap;padding:8px 28px 4px;align-items:center}
select{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;padding:12px 28px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mut);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;padding:4px 28px 14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card h3{margin:0 0 6px;font-size:14px}.card p{margin:0 0 6px;color:var(--mut);font-size:12px}
canvas{width:100%;height:260px;display:block}.tall canvas{height:380px}
.leg{display:flex;gap:14px;font-size:12px;color:var(--mut)}.leg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}th{color:var(--mut);font-weight:500}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
.ts{display:grid;grid-template-columns:1fr 1fr;gap:8px}.ts canvas{height:150px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:4px 8px;border-radius:5px;font-size:12px;display:none}
</style></head><body>
<header><h1>__TITLE__</h1><div class="sub" id="sub"></div></header>
<div class="bar">
 <label>Джерело <select id="fSrc"></select></label>
 <label>Режим <select id="fMode"></select></label>
 <label>% пропусків <select id="fP"></select></label>
 <span class="leg"><span><i style="background:var(--rnd)"></i>random</span><span><i style="background:var(--bst)"></i>bursty</span><span><i style="background:var(--miss)"></i>пропуск</span></span>
</div>
<div class="kpis" id="kpis"></div>
<div class="grid">
 <div class="card"><h3>Цільовий vs фактичний % пропусків</h3><p>Кожна точка — епізод. Пунктир — ідеальна відповідність.</p><canvas id="cRate"></canvas></div>
 <div class="card"><h3>Розподіл довжин серій пропусків</h3><p>Частка серій (лог-шкала). Bursty дає довгі «дірки» при тому ж %.</p><canvas id="cBurst"></canvas></div>
 <div class="card"><h3>Шум вимірювань (y − gt) на спостережених кадрах</h3><p>Гістограми по координатах cx, cy, w, h.</p><canvas id="cNoise"></canvas></div>
 <div class="card"><h3>Найдовша дірка в епізоді vs % пропусків</h3><p>Ключовий фактор складності реконструкції.</p><canvas id="cMax"></canvas></div>
</div>
<div class="grid">
 <div class="card" style="grid-column:1/-1"><h3>Зведена таблиця</h3><div id="tbl"></div></div>
</div>
<div class="grid">
 <div class="card tall"><h3>Перегляд епізоду <select id="fEp" style="margin-left:8px;max-width:420px"></select></h3><p id="epInfo"></p><canvas id="cTraj"></canvas><canvas id="cMask" style="height:26px;margin-top:6px"></canvas></div>
 <div class="card"><h3>Часові ряди координат</h3><p>Лінія — GT, точки — спостереження, червоні смуги — пропущені кадри.</p><div class="ts"><canvas id="t0"></canvas><canvas id="t1"></canvas><canvas id="t2"></canvas><canvas id="t3"></canvas></div></div>
</div>
<div id="tip"></div>
<script>
const D=__DATA__;const E=D.episodes;const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COL={random:()=>css('--rnd'),bursty:()=>css('--bst')};const C=['cx','cy','w','h'];
const uniq=a=>[...new Set(a)].sort((x,y)=>x>y?1:-1);
function fill(id,vals,all=true){const s=document.getElementById(id);s.innerHTML=(all?'<option value="*">усі</option>':'')+vals.map(v=>`<option>${v}</option>`).join('');s.onchange=render;}
fill('fSrc',uniq(E.map(e=>e.src)));fill('fMode',uniq(E.map(e=>e.mode)));fill('fP',uniq(E.map(e=>e.p)));
document.getElementById('sub').textContent=`${D.n_total} епізодів у датасеті`+(D.n_total>E.length?` (у дашборді вибірка ${E.length})`:'');
const sel=()=>{const v=id=>document.getElementById(id).value;return E.filter(e=>(v('fSrc')=='*'||e.src==v('fSrc'))&&(v('fMode')=='*'||e.mode==v('fMode'))&&(v('fP')=='*'||String(e.p)==v('fP')));};
function ctx(id){const c=document.getElementById(id),r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;const g=c.getContext('2d');g.scale(d,d);g.W=r.width;g.H=r.height;g.font='11px system-ui';return g;}
function axes(g,x0,x1,y0,y1,o={}){const m={l:44,r:10,t:8,b:24,...o.m};const sx=v=>m.l+(v-x0)/(x1-x0||1)*(g.W-m.l-m.r);const sy=o.logy?v=>g.H-m.b-(Math.log10(v)-Math.log10(y0))/(Math.log10(y1)-Math.log10(y0)||1)*(g.H-m.t-m.b):v=>g.H-m.b-(v-y0)/(y1-y0||1)*(g.H-m.t-m.b);
 g.strokeStyle=css('--line');g.fillStyle=css('--mut');g.lineWidth=1;const nt=o.nt||5;
 for(let i=0;i<=nt;i++){const v=o.logy?Math.pow(10,Math.log10(y0)+i*(Math.log10(y1)-Math.log10(y0))/nt):y0+i*(y1-y0)/nt;const y=sy(v);g.beginPath();g.moveTo(m.l,y);g.lineTo(g.W-m.r,y);g.stroke();g.textAlign='right';g.fillText(fmt(v),m.l-4,y+3);}
 for(let i=0;i<=nt;i++){let v=x0+i*(x1-x0)/nt;if(o.xint)v=Math.round(v);g.textAlign='center';g.fillText(fmt(v),sx(v),g.H-m.b+14);}
 if(o.xl){g.textAlign='right';g.fillText(o.xl,g.W-m.r,g.H-2);}return{sx,sy,m};}
const fmt=v=>v===0?'0':Math.abs(v)>=100?v.toFixed(0):Math.abs(v)>=1?v.toFixed(1):Math.abs(v)>=0.01?v.toFixed(2):v.toExponential(0);
let hits=[];const tip=document.getElementById('tip');
function hover(id,list){document.getElementById(id).onmousemove=ev=>{const r=ev.target.getBoundingClientRect(),x=ev.clientX-r.left,y=ev.clientY-r.top;let best=null,bd=64;for(const h of list){const d=(h.x-x)**2+(h.y-y)**2;if(d<bd){bd=d;best=h;}}if(best){tip.style.display='block';tip.style.left=ev.clientX+12+'px';tip.style.top=ev.clientY+12+'px';tip.textContent=best.t;}else tip.style.display='none';};document.getElementById(id).onmouseleave=()=>tip.style.display='none';}
function kpis(S){const all=S.flatMap(e=>e.bursts);const mr=S.reduce((a,e)=>a+e.stats.missing_rate,0)/(S.length||1);const T=S.reduce((a,e)=>a+e.gt.length,0);
 const k=[['Епізодів',S.length],['Кадрів сумарно',T.toLocaleString('uk')],['Сер. % пропусків',(100*mr).toFixed(1)+'%'],['Сер. серія пропусків',(all.reduce((a,b)=>a+b,0)/(all.length||1)).toFixed(2)],['Макс. серія',Math.max(0,...all)],['Треків',new Set(S.map(e=>e.src+e.tid)).size]];
 document.getElementById('kpis').innerHTML=k.map(([a,b])=>`<div class="kpi"><b>${b}</b><span>${a}</span></div>`).join('');}
function rateChart(S){const g=ctx('cRate');const mx=Math.max(.6,...S.map(e=>Math.max(e.p,e.stats.missing_rate)))+.05;const {sx,sy}=axes(g,0,mx,0,mx,{xl:'target p'});
 g.setLineDash([4,4]);g.strokeStyle=css('--mut');g.beginPath();g.moveTo(sx(0),sy(0));g.lineTo(sx(mx),sy(mx));g.stroke();g.setLineDash([]);const H=[];
 S.forEach(e=>{const x=sx(e.p)+(e.mode=='bursty'?5:-5)+(Math.random()-.5)*6,y=sy(e.stats.missing_rate);g.fillStyle=COL[e.mode]();g.globalAlpha=.55;g.beginPath();g.arc(x,y,3,0,7);g.fill();H.push({x,y,t:`#${e.i} ${e.mode} p=${e.p} → ${(100*e.stats.missing_rate).toFixed(1)}%`});});g.globalAlpha=1;hover('cRate',H);}
function burstChart(S){const g=ctx('cBurst');const modes=uniq(S.map(e=>e.mode));const mxL=Math.min(40,Math.max(2,...S.flatMap(e=>e.bursts)));const h={};
 modes.forEach(m=>{const b=S.filter(e=>e.mode==m).flatMap(e=>e.bursts);const c=new Array(mxL+1).fill(0);b.forEach(v=>c[Math.min(v,mxL)]++);h[m]=c.map(v=>v/(b.length||1));});
 const ymax=Math.max(...Object.values(h).flat(),.01);const ymin=1e-3;const {sx,sy}=axes(g,0.5,mxL+.5,ymin,1,{logy:true,nt:3,xint:true,xl:'довжина серії (кадрів)'});const H=[];const bw=(sx(2)-sx(1))/(modes.length+.5);
 modes.forEach((m,j)=>{g.fillStyle=COL[m]();h[m].forEach((v,L)=>{if(L<1||v<=0)return;const x=sx(L)-bw*modes.length/2+j*bw,y=sy(Math.max(v,ymin));g.fillRect(x,y,bw-1,g.H-24-y);H.push({x:x+bw/2,y,t:`${m}: L=${L}${L==mxL?'+':''} → ${(100*v).toFixed(1)}%`});});});hover('cBurst',H);}
function noiseChart(S){const g=ctx('cNoise');const R=[[],[],[],[]];S.forEach(e=>e.y.forEach((r,t)=>{if(r)for(let k=0;k<4;k++)R[k].push(r[k]-e.gt[t][k]);}));
 const lim=Math.max(1,...R.map(a=>{const s=Math.sqrt(a.reduce((x,v)=>x+v*v,0)/(a.length||1));return 4*s;}));const nb=50;const pal=['#2a78c8','#7a4fc0','#1f9d6b','#c8507a'];let ymax=0;const Hs=R.map(a=>{const c=new Array(nb).fill(0);a.forEach(v=>{const i=Math.floor((v+lim)/(2*lim)*nb);if(i>=0&&i<nb)c[i]++;});const n=c.map(v=>v/(a.length||1));ymax=Math.max(ymax,...n);return n;});
 const {sx,sy}=axes(g,-lim,lim,0,ymax*1.1,{xl:'пікселі'});Hs.forEach((c,k)=>{g.strokeStyle=pal[k];g.lineWidth=1.6;g.beginPath();c.forEach((v,i)=>{const x=sx(-lim+(i+.5)*2*lim/nb);i?g.lineTo(x,sy(v)):g.moveTo(x,sy(v));});g.stroke();const s=Math.sqrt(R[k].reduce((x,v)=>x+v*v,0)/(R[k].length||1));g.fillStyle=pal[k];g.textAlign='left';g.fillText(`${C[k]} σ=${s.toFixed(2)}`,52,16+14*k);});}
function maxChart(S){const g=ctx('cMax');const mx=Math.max(2,...S.map(e=>e.stats.max_burst));const xm=Math.max(.6,...S.map(e=>e.stats.missing_rate))+.05;const {sx,sy}=axes(g,0,xm,0,mx*1.05,{xl:'фактичний % пропусків'});const H=[];
 S.forEach(e=>{const x=sx(e.stats.missing_rate),y=sy(e.stats.max_burst);g.fillStyle=COL[e.mode]();g.globalAlpha=.55;g.beginPath();g.arc(x,y,3,0,7);g.fill();H.push({x,y,t:`#${e.i} ${e.mode}: макс. дірка ${e.stats.max_burst} кадрів`});});g.globalAlpha=1;hover('cMax',H);}
function table(S){const grp={};S.forEach(e=>{const k=[e.src,e.mode,e.p].join('|');(grp[k]=grp[k]||[]).push(e);});
 const rows=Object.entries(grp).sort().map(([k,es])=>{const [s,m,p]=k.split('|');const b=es.flatMap(e=>e.bursts);const mr=es.reduce((a,e)=>a+e.stats.missing_rate,0)/es.length;const R=[0,0,0,0],n=[0];es.forEach(e=>e.y.forEach((r,t)=>{if(r){n[0]++;for(let j=0;j<4;j++)R[j]+=(r[j]-e.gt[t][j])**2;}}));
  return `<tr><td>${s}</td><td>${m}</td><td>${p}</td><td>${es.length}</td><td>${(100*mr).toFixed(1)}%</td><td>${(b.reduce((a,v)=>a+v,0)/(b.length||1)).toFixed(2)}</td><td>${Math.max(0,...b)}</td>${R.map(v=>`<td>${Math.sqrt(v/(n[0]||1)).toFixed(2)}</td>`).join('')}</tr>`;});
 document.getElementById('tbl').innerHTML=`<table><tr><th>джерело</th><th>режим</th><th>p</th><th>епізодів</th><th>факт. %</th><th>сер. серія</th><th>макс. серія</th><th>σ cx</th><th>σ cy</th><th>σ w</th><th>σ h</th></tr>${rows.join('')}</table>`;}
function episode(){const S=sel();const id=+document.getElementById('fEp').value;const e=E.find(x=>x.i==id)||S[0];if(!e)return;
 document.getElementById('epInfo').textContent=`${e.src}/${e.tid} · ${e.mode} · p=${e.p} · σ=[${e.sigma}] · seed=${e.seed} · T=${e.gt.length} · фактично ${(100*e.stats.missing_rate).toFixed(1)}% · серій ${e.stats.n_bursts}, макс ${e.stats.max_burst}`;
 const g=ctx('cTraj');const xs=e.gt.map(r=>r[0]),ys=e.gt.map(r=>r[1]);const pad=20;const x0=Math.min(...xs)-pad,x1=Math.max(...xs)+pad,y0=Math.min(...ys)-pad,y1=Math.max(...ys)+pad;
 const {sx,sy}=axes(g,x0,x1,y1,y0,{xl:'cx (вісь y вниз, як у зображенні)'});
 g.strokeStyle=css('--ink');g.lineWidth=1.4;g.beginPath();e.gt.forEach((r,t)=>t?g.lineTo(sx(r[0]),sy(r[1])):g.moveTo(sx(r[0]),sy(r[1])));g.stroke();const H=[];
 e.gt.forEach((r,t)=>{if(!e.mask[t]){g.strokeStyle=css('--miss');const x=sx(r[0]),y=sy(r[1]);g.beginPath();g.moveTo(x-3,y-3);g.lineTo(x+3,y+3);g.moveTo(x+3,y-3);g.lineTo(x-3,y+3);g.stroke();H.push({x,y,t:`t=${t} пропущено`});}});
 e.y.forEach((r,t)=>{if(r){const x=sx(r[0]),y=sy(r[1]);g.fillStyle=COL[e.mode]();g.beginPath();g.arc(x,y,2.5,0,7);g.fill();H.push({x,y,t:`t=${t} y=(${r.join(', ')})`});}});hover('cTraj',H);
 const m=ctx('cMask');const w=m.W/e.mask.length;e.mask.forEach((v,t)=>{m.fillStyle=v?css('--line'):css('--miss');m.fillRect(t*w,0,Math.max(w,1),m.H);});
 for(let k=0;k<4;k++){const g=ctx('t'+k);const v=e.gt.map(r=>r[k]).concat(e.y.filter(Boolean).map(r=>r[k]));const lo=Math.min(...v),hi=Math.max(...v);const {sx,sy}=axes(g,0,e.gt.length-1,lo,hi,{nt:3,xint:true,xl:C[k]});
  g.fillStyle=css('--miss');g.globalAlpha=.15;e.mask.forEach((o,t)=>{if(!o)g.fillRect(sx(t-.5),8,sx(1)-sx(0),g.H-32);});g.globalAlpha=1;
  g.strokeStyle=css('--ink');g.lineWidth=1.2;g.beginPath();e.gt.forEach((r,t)=>t?g.lineTo(sx(t),sy(r[k])):g.moveTo(sx(t),sy(r[k])));g.stroke();
  g.fillStyle=COL[e.mode]();e.y.forEach((r,t)=>{if(r){g.beginPath();g.arc(sx(t),sy(r[k]),1.8,0,7);g.fill();}});}}
function render(){const S=sel();kpis(S);rateChart(S);burstChart(S);noiseChart(S);maxChart(S);table(S);
 const s=document.getElementById('fEp');const cur=s.value;s.innerHTML=S.slice(0,400).map(e=>`<option value="${e.i}">#${e.i} ${e.src}/${e.tid} · ${e.mode} p=${e.p} · seed ${e.seed}</option>`).join('');if(S.some(e=>String(e.i)==cur))s.value=cur;s.onchange=episode;episode();}
render();addEventListener('resize',render);matchMedia('(prefers-color-scheme:dark)').addEventListener('change',render);
</script></body></html>"""
