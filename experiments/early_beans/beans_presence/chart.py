"""Build a responsive, local comparison from the verified summaries."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
read=lambda rel:json.loads((ROOT/rel).read_text())
first=read('summary.json')
second=read('transfer/summary.json')
simple=read('transfer/rules.json')
tasks=['bird-presence','amphibian-presence']
main=[('neural','SongMAE'),('swapped','SongMAE, swapped'),('mel','Log-mel'),('direct','Direct measurements'),
      ('combined','Direct + SongMAE'),('hz_rule','2 kHz rule')]
extra=[('neural','SongMAE means'),('swapped','Swapped answers'),('mel','Log-mel means'),
       ('knn','7 nearest neighbors'),('family_majority','Family lookup'),('hz_rule','2 kHz rule')]
def counts(v):return [v['hits'],v['TP'],v['TN']]
def values(data,layout):
    return [[name,*[counts((simple[t] if key=='family_majority' else data[t]['scores'])[key]) for t in tasks]]
            for key,name in layout]
data=[values(first,main),values(second,extra)]
html="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bird and amphibian presence on BEANS-Next</title>
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#152c3c);font:14px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
nav{display:flex;align-items:center;gap:17px;border-bottom:1px solid var(--border,#d2dce0);margin:0 0 13px}
button,select{background:transparent;color:var(--muted-foreground,#5f7079);font:inherit;font-size:13px;cursor:pointer}
button{padding:7px 0 9px;border:0;border-bottom:2px solid transparent;font-weight:520}
button[aria-pressed=true]{color:inherit;border-bottom-color:currentColor;font-weight:650}
select{margin-left:auto;max-width:155px;padding:4px 2px;border:1px solid var(--border,#d2dce0);border-radius:5px;background-color:var(--background,white);color:var(--foreground,#152c3c)}
#caption{font-size:12.5px;color:var(--muted-foreground,#5f7079);line-height:1.45}
#plot{display:grid;grid-template-columns:minmax(116px,168px) repeat(2,minmax(0,1fr));column-gap:22px;align-items:center;margin-top:12px}
.hd{font-weight:650;display:flex;align-items:center;gap:6px;margin-bottom:6px}.dot{height:9px;width:9px;border-radius:100%;background:var(--info,#2c72ca)}
.hd:last-of-type .dot{background:var(--success,#008465)}
.legend{font-size:11px;color:var(--muted-foreground,#5f7079);margin-bottom:5px;display:flex;gap:5px;align-items:center}
.icon{height:13px;border-left:1px dashed currentColor}.label{font-size:13px;line-height:1.25}
.cell{display:flex;align-items:center;gap:6px;font-size:13px;font-weight:600;height:36px}
.number{width:46px;text-align:right}.rail{flex:1;display:flex;height:100%;position:relative;align-items:center}
.show .rail:after{content:'';position:absolute;top:0;left:50%;height:100%;border-left:1px dashed var(--foreground,#152c3c);opacity:.65}
.background{width:100%;height:12px;background:color-mix(in srgb,var(--foreground,#152c3c) 8%,transparent);border-radius:2px}
.bar{height:100%;border-radius:2px;background:var(--info,#2c72ca)}
.frog .bar,.hd.frog .dot{background:var(--success,#008465)}
.control .bar{background:var(--muted-foreground,#5f7079);opacity:.68}
#note{font-size:12.5px;margin:13px 0 4px;line-height:1.45;color:var(--muted-foreground,#5f7079)}
@media(max-width:530px){nav{gap:10px;flex-wrap:wrap}button,select{font-size:12px}select{max-width:103px}
#plot{column-gap:10px;grid-template-columns:100px repeat(2,minmax(0,1fr))}.hd{font-size:12px}
.label{font-size:12px}.cell{height:42px;display:grid;grid-template-rows:19px 20px;gap:0;align-items:end}
.rail{grid-row:2;overflow:hidden}.background{height:8px}.number{width:auto;text-align:left;font-size:12px}.show .rail:after{height:90%;top:5%}.legend{font-size:10px}}
</style></head><body><main>
<nav aria-label="Results"><button id="direct">Astra Low</button><button id="transfer">New species</button>
<select id="metric" aria-label="Performance measure"><option>Accuracy</option><option>Sensitivity</option><option>Specificity</option></select></nav>
<div id="caption"></div><div id="plot" aria-live="polite"></div><div id="note"></div>
</main><script>
const data=DATA,by=id=>document.getElementById(id);
let section=0;
function show(which){
section=which;const metric=by('metric').selectedIndex;
const stat=['200 recordings','100 positives','100 negatives'][metric],n=[200,100,100][metric];
by('direct').setAttribute('aria-pressed',which===0);by('transfer').setAttribute('aria-pressed',which===1);
by('caption').textContent=which===0?'BEANS-Next Tier 2 · '+stat+' per task · Same clips in each condition':'Local transfer from Astra predictions · '+stat+' per task · No further model calls';
const el=by('plot');el.className=metric===0?'show':'';
el.innerHTML='<div class="legend">'+(metric===0?'<span class="icon"></span>50% chance':['','True positive rate','True negative rate'][metric])+'</div><div class="hd"><span class="dot"></span>Birds</div><div class="hd frog"><span class="dot"></span>Amphibians</div>';
data[which].forEach(([name,...vals],i)=>{
 const label=document.createElement('div');label.className='label';label.textContent=name;el.append(label);
 vals.forEach((v,j)=>{const c=v[metric],percent=c*100/n;
 let b=document.createElement('div');b.className='cell '+(j?'frog ':'')+([1,5].includes(i)?'control':'');b.title=c+' of '+n;
 b.innerHTML='<div class="rail"><div class="background"><div class="bar" style="width:'+percent+'%"></div></div></div><div class="number">'+percent.toFixed(1)+'%</div>';el.append(b);});
});
by('note').textContent=which===0?'Astra received text descriptions of acoustic features. The swapped run used another clip from the same source. The 2 kHz rule used frequency alone.':'The first four rules compare new clips with clips Astra labeled. The exploratory lookup uses Astra’s majority answer for the nearest synthetic sound family.';
}
by('direct').onclick=()=>show(0);by('transfer').onclick=()=>show(1);by('metric').onchange=()=>show(section);show(0);
</script></body></html>"""
(ROOT/'chart.html').write_text(html.replace('DATA',json.dumps(data)))
