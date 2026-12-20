<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Astra Low on amphibians, insects and mammals</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#1c2831);font:13px/1.4 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{--ink:var(--foreground,#1c2831);--sub:var(--muted-foreground,#55616d);--edge:var(--border,#d2dbe2);--teal:var(--chart-2,#117468);--blue:var(--chart-1,#3568bf);--gray:var(--muted-foreground,#687887);--label:163px;--value:58px}
header,nav,.bands,.sub,.numrow,.axis,.focus{display:flex;align-items:center}
header{justify-content:space-between;gap:10px;margin-bottom:9px}
header strong{font-weight:630;font-size:13px}
button,select{font:inherit;color:inherit;background:transparent;text-align:left;border:none;padding:0;cursor:pointer}
select{font-weight:540;border:1px solid var(--edge);border-radius:6px;padding:4px 5px;max-width:50%;font-size:12px}
option{background:var(--background,#fff);color:var(--foreground,#1c2831)}
nav{gap:clamp(12px,3.4vw,26px);border-bottom:1px solid var(--edge)}
nav button{font-weight:540;padding:4px 0 8px;border-bottom:2px solid transparent;color:var(--sub)}
nav [aria-pressed="true"]{font-weight:670;color:var(--ink);border-color:var(--ink)}
button:focus-visible,select:focus-visible{outline:2px solid var(--ring,#4489a1);outline-offset:1px}
.sub{justify-content:space-between;color:var(--sub);margin:11px 0 7px;gap:9px;font-size:12px}
.plot{position:relative}
.axis{height:21px;margin-left:var(--label);margin-right:var(--value);position:relative;color:var(--sub);font-size:11px}
.axis span{position:absolute;transform:translateX(-50%)}
.axis span.mid{color:var(--ink);font-weight:650}
.guide{position:absolute;left:var(--label);right:var(--value);bottom:0;top:21px;pointer-events:none}
.guide i{position:absolute;top:0;bottom:0;width:0;border-left:1px solid color-mix(in srgb,var(--edge) 70%,transparent)}
.guide .mid{border-left:1px dashed color-mix(in srgb,var(--ink) 60%,transparent)}
.group{padding-top:6px;position:relative}
.gname{color:var(--sub);font-size:11px;text-transform:uppercase;letter-spacing:.075em;font-weight:660;height:18px}
.numrow{height:28px;position:relative;width:100%;border-radius:5px}
.numrow:hover,.numrow[aria-pressed="true"]{background:color-mix(in srgb,var(--hue) 8%,transparent)}
.label{width:var(--label);padding-left:6px;font-size:13px;white-space:nowrap}
.numrow[aria-pressed="true"] .label{font-weight:640}
.val{width:var(--value);text-align:right;padding-right:3px;font-weight:640}
.track{height:18px;flex:1;position:relative}
.track b{position:absolute;top:50%;height:4px;border-radius:2px;transform:translateY(-50%);background:var(--hue);opacity:.57}
.track em{position:absolute;top:50%;width:10px;height:10px;background:var(--hue);border-radius:50%;transform:translate(-50%,-50%)}
.track em.lead{outline:1.5px solid var(--hue);outline-offset:2px}
.track i{position:absolute;top:50%;height:2px;transform:translateY(-50%);background:var(--hue);opacity:.38}
.focus{border-top:1px solid var(--edge);margin-top:12px;padding:11px 0 2px;justify-content:space-between;gap:8px;flex-wrap:wrap}
.focus strong{font-weight:630}
.focus span,.note{color:var(--sub);font-size:12px}
.bands{gap:15px;margin-top:6px}
.band{flex:1 1 0;min-width:0}
.band p{margin:0 0 4px;display:flex;justify-content:space-between;font-size:12px;gap:2px;align-items:baseline}
.band p b{font-weight:610}
.rail{height:4px;border-radius:2px;overflow:hidden;background:color-mix(in srgb,var(--sub) 15%,transparent)}
.rail i{display:block;height:4px;background:var(--hue)}
.note{margin:12px 0 0;line-height:1.45}
@media(max-width:540px){
main{--label:118px;--value:45px}
nav{gap:0;justify-content:space-between}
header strong{font-size:12px}
nav button,.sub,select,.note,.focus span{font-size:11px}
.sub{align-items:flex-start}
.label{padding-left:3px;font-size:11.5px}.val{font-size:12px;padding-right:1px}
.bands{gap:8px}.band p{display:block;font-size:10.5px}.band p b{display:block;font-size:12px;margin-top:1px}
.axis{font-size:10px}.focus{gap:3px}.focus span{flex-basis:100%}.numrow{height:28px}
}
@media(max-width:330px){main{--label:95px;--value:42px}nav button{font-size:10px}.label{font-size:10.5px}.sub{display:block}.sub span{display:block}.bands{display:grid;grid-template-columns:1fr 1fr}}
header{margin-top:12px;margin-bottom:7px}header strong{font-weight:550}
select{max-width:60%;min-width:70px}
.sub{margin-top:7px;margin-bottom:5px}.note{margin-top:10px}
.foot{margin-top:8px;color:var(--sub);font-size:12px}
.gname{height:17px;font-size:10.5px;letter-spacing:.09em}
.flex{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.focus{margin-top:9px;padding-top:9px}
.cellgrid{display:grid;gap:5px;grid-template-columns:1.1fr repeat(3,1fr);align-items:center;margin-top:12px}
.cellgrid div{font-size:12px;color:var(--sub);padding:6px 0;line-height:1.18}
.cellgrid .center{text-align:center}
.cellgrid .tile{padding:12px 0;color:var(--ink);text-align:center;border-radius:5px;font-size:16px;font-weight:570}
.cellgrid .tile b,.cellgrid .tile small{display:block}.cellgrid .tile small{font-weight:480;font-size:11px;margin-top:3px}
#matrixSelect{max-width:60%}.detailtext{font-size:12px;color:var(--sub);line-height:1.45;margin-top:7px}
.ranks{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0}.ranks b{display:block;font-size:16px;color:var(--ink)}
.ranks div{font-size:12px;color:var(--sub)}
.metric{margin:12px 0 5px;display:flex;justify-content:space-between;align-items:center;gap:4px}
.note strong{color:var(--ink);font-weight:560}
@media(max-width:540px){.cellgrid{gap:3px}.cellgrid div{font-size:10px}.ranks div{font-size:10.5px}.cellgrid .tile{padding:10px 0;font-size:15px}.detailtext,.metric,.foot{font-size:11px}.ranks{gap:5px}.ranks b{font-size:13px}.gname{font-size:10px}.axis span{font-size:10px}header{gap:6px}header strong{font-size:11.5px}}
@media(max-width:330px){.cellgrid div{font-size:9px}.cellgrid .tile{font-size:13px}.cellgrid .tile small{font-size:9px}.label{font-size:10px}.sub{display:flex;flex-wrap:wrap}.axis span{font-size:9px}header strong{font-size:10px}nav button{font-size:10px}}
</style></head>
<body><main>
<nav id="tabs" aria-label="View"></nav>
<header><strong id="head"></strong><select id="slice" aria-label="Choose the subset"></select></header>
<div id="sub" class="sub"></div>
<section id="graph"></section>
<section id="detail" aria-live="polite"></section>
<p class="note" id="note"></p>
</main><script>
const D=%%DATA%%;
const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%';
const short=['Amphibians','Insects','Mammals'];
const sets=[
 ['Perch with Astra','teal',[['perch_full','All 7 edits'],['perch_repeat','Reordered repeat'],['perch_bands','4 bands'],['perch_timing','3 timing edits'],['perch_pair','Reverse + shuffle']]],
 ['Other inputs to Astra','blue',[['song_full','SongMAE · 7 edits'],['mel_full','Log-mel · 7 edits'],['direct','Direct measures']]],
 ['Fixed rules without Astra','gray',[['freq_rule','Dominant frequency'],['band_rule','3 Perch bands']]]];
const labels=Object.fromEntries(sets.flatMap(([name,hue,rows])=>rows.map(([k,l])=>[k,{name:(name.startsWith('Perch')?'Perch · ':'')+l,hue}])));
const menu={all:'All 270 clips',absent_608:'Different species · 150',shared_608:'Shared species · 120'};
const matches={perch_sum:'Reversal + shuffle sum',perch_two_digits:'Both digits individually',frequency_band:'Dominant frequency band',sum_and_band:'Sum and frequency band†',binary_and_band:'Bird flag and band†',triplets:'Within one semitone†'};
const dates={since_april:'Since Apr 2025 · 177',before_april:'Before Apr 2025 · 93',since_april_absent_608:'Since Apr · different species · 92'};
let period='since_april',view=0,condition='perch_full',stratum='all',balance='perch_two_digits';
function setOptions(obj,current,id){
 const el=$(id);el.innerHTML='';
 for(const [k,v] of Object.entries(obj)){
  let q=document.createElement('option');q.value=k;q.textContent=v;el.appendChild(q)
 }
 el.value=current;
}
function selectTab(i){
 view=i;
 [...$('tabs').children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 $('head').textContent=i===2?'Balance classes by':i===3?'Observation dates':'GPT-6.3 Astra Low';
 setOptions(i===2?matches:i===3?dates:menu,i===2?balance:i===3?period:stratum,'slice');
 draw()
}
function getScore(k){
 if(view===3)return D.dates[period].methods[k].balanced_accuracy;
 if(view===2)return D.matched[balance].accuracy[k];
 return D.methods[k][stratum].accuracy;
}
function recalls(values,color){
 return '<div class="bands" style="--hue:var(--'+color+')">'+short.map((s,j)=>'<div class="band"><p>'+s+' <b>'+pct(values[j])+'</b></p><div class="rail"><i style="width:'+values[j]*100+'%"></i></div></div>').join('')+'</div>';
}
function detail(){
 const k=condition,r=D.methods[k][stratum],color=labels[k].hue;
 let side='',info='';
 if(view===0){
  const count=Number.isInteger(r.correct)?r.correct:r.correct.toFixed(1);
  side=count+' / '+r.n+(k==='band_rule'?' with split ties':' correct')+' · 95% CI '+r.ci95.map(pct).join(' to ');
  info=recalls(r.recall,color);
 }else if(view===3){
  const m=D.dates[period],v=m.methods[k];
  side=v.correct+' / '+m.n+' correct · '+pct(v.balanced_accuracy)+' balanced';
  info=recalls(v.correct_by_class.map((x,j)=>x/m.per_class[j]),color);
 }else{
  const raw=D.methods[k].all.accuracy, v=getScore(k);
  side=pct(raw)+' overall · '+pct(v)+' after balancing';
  if(balance==='triplets'){
   side=pct(raw)+' overall · '+pct(v)+' on matched clips';
   info='<div class="detailtext">Each group contains one amphibian, one insect and one mammal. Their median dominant frequencies span at most one semitone.</div>';
  }else info='<div class="detailtext">Each class contributes equal weight at every retained value. A prediction based only on that value averages 33.3%.</div>';
 }
 $('detail').innerHTML='<div class="focus"><strong>'+labels[k].name+'</strong><span>'+side+'</span></div>'+info;
 document.querySelectorAll('.numrow').forEach(b=>b.setAttribute('aria-pressed',b.dataset.key===k));
}
function matrix(){
 if(!D.methods[condition][stratum].pairwise)condition='perch_full';
 const k=condition, r=D.methods[k][stratum],hue=labels[k].hue;
 $('sub').innerHTML='<span>'+r.n+' clips · '+r.n/3+' per class</span><span>'+pct(r.accuracy)+' correct</span>';
 let body='<div class="metric"><strong>Input to Astra</strong><select id="matrixSelect" aria-label="Input"></select></div>';
 body+='<div class="detailtext">Rows show the labeled animal. Columns show Astra’s first choice.</div><div class="cellgrid"><div></div>'+short.map(s=>'<div class="center">'+s+'</div>').join('');
 for(let i=0;i<3;i++){
  body+='<div>'+short[i]+'</div>';
  for(let j=0;j<3;j++){
   let n=r.confusion[i][j],p=n/(r.n/3),fill=i===j?'var(--'+hue+')':'var(--gray)';
   body+='<div class="tile" style="background:color-mix(in srgb,'+fill+' '+(6+p*(i===j?46:24))+'%,transparent)"><b>'+n+'</b><small>'+pct(p)+'</small></div>';
  }
 }
 body+='</div>';
 $('graph').innerHTML=body;
 setOptions(Object.fromEntries(Object.entries(labels).filter(([k])=>D.methods[k].all.pairwise).map(([k,v])=>[k,v.name])),k,'matrixSelect');
 $('matrixSelect').onchange=e=>{condition=e.target.value;draw()};
 const pairs=['Amphibian vs insect','Amphibian vs mammal','Insect vs mammal'];
 $('detail').innerHTML='<div class="focus"><strong>Pairwise ranking accuracy</strong><span>Chance 50%</span></div><div class="ranks">'+Object.values(r.pairwise).map((p,i)=>'<div>'+pairs[i]+'<b>'+pct(p.accuracy)+'</b>'+p.wins+' of '+p.n+'</div>').join('')+'</div>';
 $('note').textContent='Each ranking contains all three choices. For each pair, we check which animal ranked higher on clips belonging to those two classes.';
}
function draw(){
 if(view===1){matrix();return}
 let groups=sets,ctx=D.strata[stratum],extra='';
 if(view===3){
  groups=sets.slice(0,2);
  const m=D.dates[period];
  if(!(condition in m.methods))condition='perch_full';
  $('sub').innerHTML='<span>'+m.n+' clips · '+m.species+' species</span><span>Balanced accuracy</span>';
 }else if(view===2){
  let m=D.matched[balance];
  if(balance.endsWith('and_band')||balance==='triplets')groups=sets.slice(0,2);
  if(!(condition in m.accuracy))condition='perch_full';
  $('sub').innerHTML='<span>'+m.files+' contributing clips</span><span>Weight per class '+m.mass_per_class+'</span>';
  if(balance==='triplets')$('sub').innerHTML='<span>'+m.files+' contributing clips</span><span>'+m.mass_per_class+' matched groups</span>';
  extra=balance.endsWith('and_band')?'† Exploratory joint check. ':'';
 }else{
  $('sub').innerHTML='<span>'+ctx.per_class[0]+' per class · '+ctx.species+' species</span><span>95% intervals by species</span>';
 }
 const lo=.15,hi=.70,ref=1/3,at=v=>(v-lo)*100/(hi-lo)+'%';
 const ticks=[.2,ref,.45,.55,.65];
 let a=ticks.map(x=>'<span class="'+(x===ref?'mid':'')+'" style="left:'+at(x)+'">'+(x===ref?'33%':Math.round(x*100)+'%')+'</span>').join('');
 let l=ticks.map(x=>'<i class="'+(x===ref?'mid':'')+'" style="left:'+at(x)+'"></i>').join('');
 let h='<div class="plot"><div class="axis">'+a+'</div><div class="guide">'+l+'</div>';
 for(let [group,c,rows] of groups){
  h+='<section class="group" style="--hue:var(--'+c+')"><div class="gname">'+group+'</div>';
  for(let [k,s] of rows){
   const x=getScore(k),ci=view===0?D.methods[k][stratum].ci95:null;
   const [a,b]=ci||[Math.min(x,ref),Math.max(x,ref)];
   const text=labels[k].name+' · '+pct(x)+(ci?' ('+ci.map(pct).join(' to ')+')':'');
   const f=ci?'b':'i';
   h+='<button class="numrow" data-key="'+k+'" title="'+text+'" aria-label="'+text+'"><span class="label">'+s+'</span><span class="track"><'+f+' style="left:'+at(a)+';width:'+((b-a)*100/(hi-lo))+'%"></'+f+'><em style="left:'+at(x)+'"></em></span><span class="val">'+pct(x)+'</span></button>';
  }
  h+='</section>';
 }
 $('graph').innerHTML=h+'</div>';
 document.querySelectorAll('.numrow').forEach(b=>b.onclick=()=>{condition=b.dataset.key;detail()});
 $('note').innerHTML=view===0?'The dashed line marks one-in-three chance. Select a row for recall by class. Species overlap refers to the earlier 608 clips. The reordered run changed both the clip order and class codes.':extra+'The two digits measure the changes from reversing and shuffling audio. The old bird flag used a sum of at least 9. Balancing reweights the original decisions without another model call.';
 if(view===3)$('note').textContent='Exploratory check. Perch’s iNaturalist data was downloaded in March 2025. We use the observation creation date and average the three class recalls equally. Different species refers to the earlier 608 clips.';
 if(view===2&&balance==='triplets')$('note').textContent='† Exploratory check. Groups were formed in ascending frequency order without reusing recordings. The original three-way choices were scored again on this subset.';
 detail()
}
['Accuracy','Class errors','Shortcut checks','Dates'].forEach((name,i)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>selectTab(i);$('tabs').appendChild(b)});
$('slice').onchange=e=>{if(view===2)balance=e.target.value;else if(view===3)period=e.target.value;else stratum=e.target.value;draw()};
selectTab(0);
</script></body></html>
