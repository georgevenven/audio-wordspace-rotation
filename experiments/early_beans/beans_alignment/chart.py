"""Build a compact comparison directly from scored predictions."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
pilot=json.loads((ROOT/'summary.json').read_text())
pairs=json.loads((ROOT/'paired/summary.json').read_text())['paired']
m=pairs['by_mode']
labels=[('direct','Direct measurements'),('combined','Direct + SongMAE'),('neural','SongMAE'),('reversed','SongMAE, reversed'),('mel','Log-mel')]
data=[dict(name='Paired test',caption='Two real descriptions and two recordings per pair',n=96,chance=50,
    rows=[[label,int(m[k]['total'])] for k,label in labels],
    foot='Only SongMAE was tested in both orders. Reversing the recordings changed the answer on 76 of 96 pairs.')]
for k,title,subtitle,chance,foot in [
    ('t1-description-mcq','Tier 1 descriptions','One recording and four options per question',25,
     'This panel uses the first 96 recordings. On 192 more, Astra chose 183 correct descriptions from text alone after the options were reordered.'),
    ('t2-behavior','Tier 2 behavior','One recording and three options per question',100/3,
     'The correct and swapped SongMAE profiles gave the same total. The two runs disagreed on 10 of 48 questions.')]:
    p=pilot[k]
    data.append(dict(name=title,caption=subtitle,n=p['n'],chance=chance,foot=foot,
        rows=[[label,p['hits'][key]] for key,label in [('text','Text alone'),('neural','SongMAE'),('wrong','SongMAE, wrong clip'),('mel','Log-mel')]]))
template="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BEANS-Next audio grounding checks</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px var(--font-sans,system-ui);color:var(--foreground,#1a2833);font-variant-numeric:tabular-nums}
nav{display:flex;gap:14px;border-bottom:1px solid var(--border,#d3d9df)}
button{font:inherit;font-size:13px;font-weight:520;border:0;background:transparent;padding:6px 0 8px;color:var(--muted-foreground,#556674);cursor:pointer;border-bottom:2px solid transparent}
button[aria-pressed=true]{color:var(--foreground,#1a2833);font-weight:670;border-bottom-color:currentColor}
#caption{margin:14px 0 0;font-weight:600;line-height:1.4}#caption span{font-weight:400;color:var(--muted-foreground,#556674)}
.chart{display:grid;grid-template-columns:minmax(128px,165px) minmax(92px,1fr) 108px;column-gap:12px;align-items:center;font-size:13px}
.measure{height:34px;position:relative;display:flex;align-items:center}
.measure:after{content:'';border-left:1px dashed var(--foreground,#1a2833);opacity:.57;position:absolute;left:var(--chance);height:100%;top:0}
.track{height:12px;width:100%;background:color-mix(in srgb,var(--foreground,#1a2833) 7%,transparent);border-radius:2px}
.fill{height:100%;border-radius:2px;background:var(--info,#287ca5)}
.fill.acoustic{background:var(--success,#117d6d)}
.fill.alt{background:var(--muted-foreground,#68788d)}
.score{text-align:right;white-space:nowrap}.score b{font-weight:650}.score small{font-size:12px;color:var(--muted-foreground,#556674);margin-left:9px}
.scale{grid-column:2;position:relative;height:28px;color:var(--muted-foreground,#556674);font-size:11px}
.scale div{position:absolute;top:7px;white-space:nowrap;transform:translateX(-50%);left:var(--chance)}
#foot{color:var(--muted-foreground,#556674);font-size:12.5px;line-height:1.45;margin:12px 0 4px;max-width:670px}
@media(max-width:510px){nav{gap:11px}button{font-size:12px}.chart{grid-template-columns:118px 1fr 51px;font-size:12px;column-gap:7px}.score small{display:block;font-size:10px;margin:1px 0 0}.measure{height:40px}#caption{font-size:13px}}
</style></head><body><main><nav aria-label="Select task"></nav>
<div id="caption"></div><div class="chart" aria-live="polite"></div><div id="foot"></div></main>
<script>
const sets=DATA;
const nav=document.querySelector('nav'),chart=document.querySelector('.chart');
function show(i){
const d=sets[i];[...nav.children].forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
document.getElementById('caption').innerHTML=d.caption+' <span> · '+d.n+(i?' questions':' pairs')+'</span>';
chart.style.setProperty('--chance',d.chance+'%');
chart.innerHTML='<div class="scale"><div>Chance '+Number(d.chance.toFixed(1))+'%</div></div><div></div>';
for(const [label,hits] of d.rows){
const pct=100*hits/d.n,cls=label.includes('SongMAE')&&!label.includes('wrong')?'acoustic':(label.startsWith('Direct')?'':'alt');
chart.insertAdjacentHTML('beforeend','<div>'+label+'</div><div class="measure"><div class="track"><div class="fill '+cls+'" style="width:'+pct+'%"></div></div></div><div class="score"><b>'+pct.toFixed(1)+'%</b><small>'+hits+'/'+d.n+'</small></div>');
}
document.getElementById('foot').textContent=d.foot;}
sets.forEach((d,i)=>{let b=document.createElement('button');b.textContent=d.name;b.onclick=()=>show(i);nav.append(b)});show(0);
</script></body></html>"""
(ROOT/'chart.html').write_text(template.replace('DATA',json.dumps(data)))
