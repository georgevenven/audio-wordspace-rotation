<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Field recordings · 54 acoustic groups</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px var(--font-sans,system-ui,sans-serif);color:var(--foreground,#152829);font-variant-numeric:tabular-nums}
main{margin:0 auto;max-width:1040px;--sub:var(--muted-foreground,#53666a);--fg:var(--foreground,#172829);--edge:var(--border,#d7e0e0);--green:var(--chart-2,#0b816d);--blue:var(--chart-1,#3960bd);--orange:var(--chart-3,#b12845)}
header,nav,section{display:flex;align-items:center;gap:8px}header{justify-content:space-between;border-bottom:1px solid var(--edge);padding:8px 0;flex-wrap:wrap}
button,select{background:transparent;cursor:pointer;font:inherit;color:inherit;border:1px solid var(--edge);border-radius:5px;padding:6px 9px}
button[aria-pressed=true]{background:var(--green);color:var(--background,white);border-color:var(--green)}button:disabled{opacity:.4;cursor:auto}
option{color:var(--fg);background:var(--background,white)}
h2{font-size:19px;margin:16px 0 5px}
p,.meta{color:var(--sub);font-size:13px;line-height:1.5;margin:6px 0 10px}
.detail{padding-top:4px;margin:0 0 8px}.frame{display:block;width:100%;border-radius:6px;min-height:30px}
.grid{display:grid;grid-template-columns:1.3fr repeat(4,minmax(62px,1fr));gap:10px;align-items:center;min-height:41px;border-bottom:1px solid var(--edge)}
.grid>div{position:relative;display:flex;justify-content:center;align-items:center}
.grid>div:first-child{display:block;font-size:13px;font-weight:590}
.grid span{z-index:1}
.grid i{position:absolute;height:4px;bottom:-5px;left:0;border-radius:2px;background:var(--green)}
.grid .top{font-weight:750}
section{display:flex;flex-wrap:wrap;margin-top:12px}
section button{font-size:12px;line-height:1.25;padding:5px 7px;min-width:32px}
section button.error{border:1px dashed var(--orange)}
section button.picked{outline:2px solid var(--fg);outline-offset:1px}
label{font-size:12px}
@media(min-width:1050px){main{padding-top:16px}}
@media(max-width:570px){body{font-size:12px}.grid{grid-template-columns:82px repeat(4,minmax(45px,1fr));gap:4px}.grid>div:first-child{font-size:11px}.grid>div{font-size:11px}.grid.head>div{font-size:10px}nav{gap:5px}.meta,p{font-size:11px}h2{font-size:16px}button,select{padding:5px 7px}.frame{border-radius:3px}.detail{overflow-x:auto}.frame{width:800px}section{gap:6px}}
</style></head><body><main>
<header><nav aria-label="Encoder"><button id="perch">Perch</button><button id="song">SongMAE</button></nav>
<nav aria-label="Choose group"><button id="prev" aria-label="Previous group">←</button><select id="group" aria-label="Group"></select><button id="next" aria-label="Next group">→</button></nav></header>
<h2 id="summary"></h2><p id="stats"></p>
<div class="detail"><img class="frame" id="tile" alt="Three spectrograms used to label the group"></div>
<p id="ex"></p>
<div id="table" aria-live="polite"></div>
<p id="other"></p>
<p>Each image shows 2.5 seconds with a linear 0–8 kHz vertical scale. Brighter marks indicate greater energy. The labels give the 10th, 50th and 90th percentiles of dominant frequency, tonal concentration, bursts per second and median burst duration.</p>
<section id="index" aria-label="All groups"></section>
<p>Dashed outlines mark groups whose dominant animal Astra missed. The original prompts contained no species or class answers. Reference labels below the plots are shown here only for review. Group composition excludes all 159 displayed recordings from either encoder.</p>
</main><script>
const records=GROUP_DATA;
const get=id=>document.getElementById(id),names=['Birds','Amphibians','Insects','Mammals'];
const index=a=>a.indexOf(Math.max(...a)), fmt=n=>String(n).padStart(2,'0');
let system='perch',j=0;
function render(model,num){
system=model;j=(num+27)%27;
const data=records[system],a=data[j],actual=index(a.truth),pred=index(a.joint),solo=index(a.solo);
for(const m of ['perch','song'])get(m).setAttribute('aria-pressed',m===system);
get('group').innerHTML=data.map((x,i)=>'<option value="'+i+'">Group '+fmt(i+1)+'</option>').join('');
get('group').value=j;
get('summary').textContent='Group '+fmt(j+1)+'  ·  '+names[pred]+' predicted, '+names[actual].toLowerCase()+' most common';
get('stats').textContent=a.truth[actual]+' of '+a.n+' unshown recordings belong to the most common class. '+a.within.toFixed(1)+'% of neighbor links stayed within the group. Its strongest links were to groups '+a.linked.map(v=>fmt(v[0])+' ('+v[1]+'%)').join(' and ')+'.';
get('tile').src=a.img;
get('ex').textContent='Actual examples from left to right — '+a.representatives.join(' · ')+'.';
let t='<div class="grid head"><div>Class share</div>'+names.map(n=>'<div>'+n+'</div>').join('')+'</div>';
for(let [label,arr,col] of [['Grouped',a.joint,'var(--green)'],['Separate',a.solo,'var(--blue)'],['Actual',a.truth.slice(0,4).map(v=>v/a.n*100),'var(--fg)']]){
t+='<div class="grid"><div>'+label+'</div>'+arr.map((n,i)=>'<div class="'+(index(arr)===i?'top':'')+'"><i style="width:'+n+'%;background:'+col+'"></i><span>'+n.toFixed(1)+'%</span></div>').join('')+'</div>';
}
get('table').innerHTML=t;
get('other').textContent='Grouped is Astra’s estimate for the triplet. Separate averages three shuffled individual ratings. Actual is the distribution among unshown members.'+(a.truth[4]?' Other classes account for '+a.truth[4]+' recordings.':'');
get('index').innerHTML=data.map((v,i)=>'<button type="button" class="'+(index(v.joint)!==index(v.truth)?'error ':'')+(j===i?'picked':'')+'" data-id="'+i+'">'+fmt(i+1)+'</button>').join('');
for(let b of get('index').querySelectorAll('button'))b.onclick=()=>render(system,+b.dataset.id);
}
for(let m of ['perch','song'])get(m).onclick=()=>render(m,0);
get('prev').onclick=()=>render(system,j-1);get('next').onclick=()=>render(system,j+1);get('group').onchange=e=>render(system,+e.target.value);
render(system,0);
</script></body></html>
