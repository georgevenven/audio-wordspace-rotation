"""Compare the four released tasks with Table 4, showing alternate decisions on demand."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
main=json.loads((ROOT/'four/summary.json').read_text())
out=[]
names=['Birds','Amphibians','Insects','Mammals']
for name,(t,q) in zip(names,main.items(),strict=True):
    x=q['all']
    out.append(dict(name=name,n=x['n'],t2=q['t2_percent'],**{k:v['accuracy']*100 for k,v in x['scores'].items()}))
html="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Taxon presence on BEANS-Next</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:13px var(--font-sans,system-ui,sans-serif);color:var(--foreground,#16252c);font-variant-numeric:tabular-nums}
main{--ink:var(--foreground,#16252c);--dim:var(--muted-foreground,#526375);--edge:var(--border,#d9e1e4);--perch:var(--chart-2,#13856f);--ref:var(--ink)}
nav{display:flex;gap:18px;border-bottom:1px solid var(--edge);margin-bottom:10px}
button{color:var(--dim);font:inherit;font-weight:500;border:0;border-bottom:2px solid transparent;background:none;cursor:pointer;padding:6px 0 9px}
button[aria-pressed=true]{font-weight:650;color:var(--ink);border-color:var(--perch)}
#explain,footer{font-size:12px;color:var(--dim);line-height:1.5}
#explain{margin:0 0 12px}
.row{display:grid;align-items:center;grid-template-columns:120px 1fr 73px 58px 59px;gap:8px;min-height:43px}
.header{font-size:12px;color:var(--dim);min-height:22px}
.num{text-align:right}
.label{font-weight:550}
.label small{display:block;font-size:11px;font-weight:400;color:var(--dim);margin-top:2px}
.ruler,.axis{position:relative;height:27px}
.axis{height:16px;color:var(--dim);font-size:10px}
.axis span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.axis span:first-child{transform:none}.axis span:last-child{transform:translateX(-100%)}
.track{position:absolute;left:0;right:0;top:13px;background:var(--edge);height:1px}
.tick{position:absolute;height:7px;top:10px;width:1px;background:var(--edge)}
.gap{position:absolute;top:11px;height:5px;background:color-mix(in srgb,var(--perch) 55%,var(--edge));border-radius:2px}
.dot{position:absolute;top:13.5px;transform:translate(-50%,-50%);width:11px;height:11px;background:var(--perch);border-radius:50%}
.flag{position:absolute;top:13.5px;transform:translate(-50%,-50%);width:2.5px;height:20px;background:var(--ref);border-radius:2px}
.header i{display:inline-block;vertical-align:middle;background:var(--perch);width:8px;height:8px;border-radius:50%;margin-right:4px}
.header i.line{background:var(--ref);width:2.5px;height:12px;border-radius:1px}
.ours{font-weight:650}
.avg{border-top:1px solid var(--edge);margin-top:5px;min-height:45px;font-weight:620}
footer{margin-top:7px}
@media(max-width:550px){.row{grid-template-columns:82px 1fr 48px 36px 40px;gap:5px;min-height:43px;font-size:12px}.header{min-height:22px;font-size:10px}.axis span:nth-child(2),.axis span:nth-child(4){display:none}nav{gap:13px}button{font-size:12px}.label small{font-size:10px}.header i{margin-right:3px}#explain,footer{font-size:11px}.dot{width:9px;height:9px}}
</style></head><body><main>
<nav aria-label="Decision rule"><button id="prior">Training share</button><button id="rank">Balanced rank</button><button id="top">Top species</button></nav>
<div id="explain"></div>
<div id="plot" aria-live="polite"></div>
<footer>Accuracy on the four BEANS-Next taxon-presence tasks. Gaps are in percentage points. T2 values come from Table 4. The mean weights all four tasks equally.</footer>
</main>
<script>
const data=DATA, notes={prior:'For each clip, compare the summed Perch scores with the group’s share of its training recordings.',rank:'Predict presence for the top half of each task, using the benchmark’s known class balance.',top:'Predict presence if the highest-scoring Perch label belongs to the requested group.'};
function show(k){
document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.id===k));
document.getElementById('explain').textContent=notes[k];
const low=k==='top'?60:80, scale=v=>100*(v-low)/(100-low),ticks=[0,25,50,75,100];
const avg={name:'Mean',t2:data.reduce((s,v)=>s+v.t2,0)/4,[k]:data.reduce((s,v)=>s+v[k],0)/4};
const head='<div class="row header"><span>Task</span><div class="axis">'+ticks.map(t=>'<span style="left:'+t+'%">'+(low+(100-low)*t/100)+'%</span>').join('')+'</div><span class="num"><i></i>Perch</span><span class="num"><i class="line"></i>T2</span><span class="num">Gap</span></div>';
document.getElementById('plot').innerHTML=head+[...data,avg].map(v=>{
const a=scale(v[k]),b=scale(v.t2),d=v[k]-v.t2;
return '<div class="row '+(v.n?'':'avg')+'"><span class="label">'+v.name+(v.n?'<small>'+v.n.toLocaleString('en-US')+' questions</small>':'')+'</span><div class="ruler" aria-hidden="true"><div class="track"></div>'+ticks.map(t=>'<i class="tick" style="left:'+t+'%"></i>').join('')+'<i class="gap" style="left:'+Math.min(a,b)+'%;width:'+Math.abs(a-b)+'%"></i><i class="flag" style="left:'+b+'%"></i><i class="dot" style="left:'+a+'%"></i></div><span class="num ours">'+v[k].toFixed(2)+'</span><span class="num">'+v.t2.toFixed(1)+'</span><span class="num">'+(d>0?'+':'−')+Math.abs(d).toFixed(2)+'</span></div>';
}).join('');
}
document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>show(b.id)));show('prior');
</script></body></html>"""
(ROOT/'comparison.html').write_text(html.replace('DATA',json.dumps(out)))
