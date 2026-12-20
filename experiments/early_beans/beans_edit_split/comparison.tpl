<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which audio edits help Astra?</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#1c2831);font:13px/1.4 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{--ink:var(--foreground,#1c2831);--sub:var(--muted-foreground,#55616d);--edge:var(--border,#d2dbe2);--teal:var(--chart-2,#117468);--blue:var(--chart-1,#3568bf);--gray:var(--muted-foreground,#687887);--label:157px;--value:58px}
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
main{--label:114px;--value:45px}
nav{gap:0;justify-content:space-between}
header strong{font-size:12px}
nav button,.sub,select,.note,.focus span{font-size:11px}
.sub{align-items:flex-start}
.label{padding-left:3px;font-size:11.5px}.val{font-size:12px;padding-right:1px}
.bands{gap:8px}.band p{display:block;font-size:10.5px}.band p b{display:block;font-size:12px;margin-top:1px}
.axis{font-size:10px}.focus{gap:3px}.focus span{flex-basis:100%}.numrow{height:28px}
}
@media(max-width:330px){main{--label:95px;--value:42px}nav button{font-size:10px}.label{font-size:10.5px}.sub{display:block}.sub span{display:block}.bands{display:grid;grid-template-columns:1fr 1fr}}
nav{margin-bottom:12px}
header b{font-weight:570}header label{font-size:12px;color:var(--sub)}
.pickers{display:flex;gap:6px;flex:1;justify-content:flex-end}
.pickers select{max-width:49%;min-width:0}
.axis{height:23px}.guide{top:23px}.numrow[aria-pressed=true] .val{font-weight:690}
.note strong{color:var(--ink);font-weight:565}.change{font-variant-numeric:tabular-nums;margin-top:6px;font-size:12px;line-height:1.5}
.compare{margin-top:11px;border-top:1px solid var(--edge);padding-top:9px}
.headline{font-weight:620;margin-top:8px}
.kicker{margin-top:6px;font-size:12px;color:var(--sub)}
.long{font-size:12px;line-height:1.5;color:var(--sub);margin:12px 0 1px}
.deltas{--label:157px;--value:68px}
.deltas .group{margin:8px 0}
.deltas .track{height:20px}
.deltas .numrow{height:34px}
.deltas .axis{height:24px}
.zone{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:8px}
.zone small{display:block;color:var(--sub);font-size:12px;white-space:nowrap}
.zone b{display:block;font-size:16px;font-weight:585}
.zone i{display:block;height:5px;border-radius:2px;background:var(--hue);margin:6px 0}
@media(max-width:550px){
header b{display:none} .pickers{justify-content:space-between} .pickers select{flex:1}
.deltas{--label:107px;--value:51px}.deltas .numrow{height:32px}.zone{gap:6px}.zone small{font-size:10px}.zone b{font-size:14px}
.highlight{font-size:11px}.note,.long,.change,.kicker{font-size:11px}.gname{font-size:10px}.label{font-size:11.5px}}
@media(max-width:330px){.label{font-size:10px}.zone{grid-template-columns:repeat(2,1fr)}.deltas{--label:92px;--value:44px} .axis{font-size:9px}}
</style></head>
<body><main>
<nav id="tabs" aria-label="View"></nav>
<header><b id="eyebrow"></b><div class="pickers"><select id="task" aria-label="Task or source"></select><select id="metric" aria-label="Metric"></select></div></header>
<div class="sub" id="sub"></div><div id="plot" class="plot"></div>
<div id="details" aria-live="polite"></div>
<p id="note" class="note"></p>
</main><script>
const data=%%DATA%%;
const $=i=>document.getElementById(i);
const cats=['All tasks','Birds','Amphibians','Insects','Mammals'];
const panels=['Astra scores','What timing adds','Bird shortcut'];
const names={perch:'Perch',song:'SongMAE',mel:'Log-mel'};
const keys=Object.keys(names),neural=keys.slice(0,2);
const sources={all:'All recordings',unseen_species:'Different species',inaturalist:'iNaturalist','xeno-canto':'Xeno-canto'};
const options={accuracy:'Accuracy',auc:'AUROC',matched_auc:'Matched AUROC',sensitivity:'Sensitivity',specificity:'Specificity'};
const hues={perch:'teal',song:'blue',mel:'gray'};
const scores=neural.map(k=>[names[k],hues[k],[[k+'_f','Bands'],[k+'_t','Timing'],[k+'_ft','Bands + timing'],[k+'_all','All eight*']]]);
scores.push(['Controls','gray',[['mel_f','Log-mel bands'],['mel_t','Log-mel timing'],['direct','Direct measures*']]]);
const delta=neural.map(k=>[names[k],hues[k],[[k+'_ft-vs-'+k+'_f','Add timing'],[k+'_f-vs-'+k+'_t','Bands − timing']]]);
const trGroups=[['Reversal + shuffle','gray',keys.map(k=>[k,names[k]])]];
let page=0,metric='accuracy',task='0',choice='perch_ft';
const isRank=()=>metric.includes('auc');
const pct=v=>(v*100).toFixed(1)+'%';
const points=v=>(v>0?'+':'')+(100*v).toFixed(1);
function label(v){
 if(page===1)return isRank()?(v>0?'+':'')+v.toFixed(3):points(v);
 return isRank()?v.toFixed(3):pct(v);
}
function lines(k){
 if(page===2){
  const q=data.transfer.recordings[task];
  const v=q.methods[k];
  return {v:v[metric],ci:q.ci95?.[k]?.[metric],r:v};
 }
 const j=Number(task),sub=data.tasks[j-1];
 if(page===0){
  const all=data.rows[k],r=j?all.by_task[sub]:all;
  return {v:r[metric],ci:j?null:all.ci95[metric],r};
 }
 const d=data.differences[k][metric],c=j?d.by_task[sub]:d;
 return {v:c.change,ci:c.ci9875||c.ci95,r:c};
}
function setMenu(id,items){
 const s=$(id);
 s.innerHTML='';
 for(const [k,v] of Object.entries(items)){
  const o=document.createElement('option');
  o.textContent=v;o.value=k;s.appendChild(o);
 }
}
function changePage(n){
 page=n;
 const metrics=n===2?{balanced:'Balanced accuracy',auc:'AUROC',sensitivity:'Sensitivity',specificity:'Specificity'}:n===1?{accuracy:'Accuracy (points)',auc:'AUROC change',matched_auc:'Matched change'}:options;
 setMenu('task',n===2?sources:cats);
 setMenu('metric',metrics);
 metric=$('metric').value;task=$('task').value;
 choice=['perch_ft','perch_ft-vs-perch_f','perch'][n];
 Array.from($('tabs').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===n));
 draw();
}
function facts(){
 const {v,ci,r}=lines(choice);
 const enc=choice.split('_')[0];
 let title='',summary='',bands='';
 const ciText=ci?' · '+(page===1&&metric==='accuracy'&&task==='0'?'98.75':'95')+'% CI '+label(ci[0])+' to '+label(ci[1]):'';
 if(page===0){
  let grp=scores.find(g=>g[2].some(a=>a[0]===choice)),s=grp[2].find(a=>a[0]===choice)[1];
  title=(grp[0]==='Controls'?'':grp[0]+' · ')+s;
  summary=metric==='accuracy'?r.hits+' / '+r.n+' correct':metric==='sensitivity'?r.tp+' / '+r.n/2+' positives found':metric==='specificity'?r.tn+' / '+r.n/2+' negatives correct':label(v)+' rank score';
  bands='<div class="bands" style="--hue:var(--'+grp[1]+')">'+data.tasks.map((t,j)=>{
   const x=data.rows[choice].by_task[t][metric];
   return '<div class="band"><p>'+cats[j+1]+' <b>'+label(x)+'</b></p><div class="rail"><i style="width:'+100*x+'%"></i></div></div>';
  }).join('')+'</div>';
 }else if(page===1){
  let d=data.differences[choice],plus=choice.includes('_ft-');
  title=names[enc]+' · '+(plus?'Both minus bands':'Bands minus timing');
  summary=label(v)+(isRank()?'':' points');
  const [a,b]=choice.split('-vs-');
  bands='<div class="kicker">Change in correct answers per task'+(task==='0'?' · '+d.gain+' gained, '+d.loss+' lost in all':'')+'</div>';
  bands+='<div class="zone">'+data.tasks.map((t,j)=>{
    let change=data.rows[a].by_task[t].hits-data.rows[b].by_task[t].hits;
    return '<div><small>'+cats[j+1]+'</small><b>'+(change>0?'+':'')+change+'</b></div>';
  }).join('')+'</div>';
 }else{
  title=names[enc]+' · Bird versus other';
  summary=label(v)+ciText;
  const pairs=[['Birds found',r.tp,r.positives],['Others correct',r.tn,r.negatives]];
  bands='<div class="bands" style="--hue:var(--'+hues[enc]+')">'+pairs.map(([s,a,b])=>'<div class="band"><p>'+s+' <b>'+a+' / '+b+'</b></p><div class="rail"><i style="width:'+100*a/b+'%"></i></div></div>').join('')+'</div>';
 }
 $('details').innerHTML='<div class="focus"><strong>'+title+'</strong><span>'+summary+(page===2?'':ciText)+'</span></div>'+bands;
 document.querySelectorAll('.numrow').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===choice));
}
function draw(){
 $('plot').className='plot'+(page===1?' deltas':'');
 if(page===2&&!data.transfer){$('sub').textContent='Checking additional recordings';$('plot').innerHTML='';$('details').innerHTML='';$('note').innerHTML='';return}
 const groups=[scores,delta,trGroups][page];
 const items=groups.flatMap(g=>g[2]);
 const range=items.flatMap(([k])=>{let x=lines(k);return x.ci?[x.v,...x.ci]:[x.v]});
 const min=Math.min(...range),max=Math.max(...range);
 let ticks;
 if(page===1){
  const lim=Math.max(.2,Math.ceil(10*Math.max(Math.abs(min),Math.abs(max)))/10);
  ticks=[-lim,-lim/2,0,lim/2,lim];
 }else if(min>=.245&&max<=.94){ticks=[.20,.35,.50,.65,.80,.95]}
 else{ticks=[0,.25,.50,.75,1]}
 if(page!==1&&min>=.39&&max<=.91)ticks=[.35,.50,.65,.80,.95];
 if(page!==1&&min>=.42&&max<=.795)ticks=[.40,.50,.60,.70,.80];
 const lo=ticks[0],hi=ticks.at(-1),ref=page===1?0:.5;
 const at=x=>(x-lo)*100/(hi-lo)+'%';
 const tickText=x=>isRank()?x.toFixed(2):Math.round(100*x)+(page===1?'':'%');
 const axis=ticks.map(x=>'<span class="'+(x===ref?'mid':'')+'" style="left:'+at(x)+'">'+tickText(x)+'</span>').join('');
 const guide=[...new Set([...ticks,ref])].map(x=>'<i class="'+(x===ref?'mid':'')+'" style="left:'+at(x)+'"></i>').join('');
 let body='<div class="axis">'+axis+'</div><div class="guide">'+guide+'</div>';
 const high=Math.max(...items.map(([k])=>lines(k).v));
 for(const [g,c,rows] of groups){
  body+='<section class="group"><div class="gname">'+g+'</div>';
  for(const [k,s] of rows){
   const {v,ci}=lines(k);
   const [l,h]=ci||[Math.min(v,ref),Math.max(v,ref)],mark=ci?'b':'i';
   const desc=g+' · '+s+' · '+label(v)+(ci?' ('+label(l)+' to '+label(h)+')':'');
   body+='<button class="numrow" data-k="'+k+'" style="--hue:var(--'+(page===2?hues[k]:c)+')" title="'+desc+'" aria-label="'+desc+'"><span class="label">'+s+'</span><span class="track"><'+mark+' style="left:'+at(l)+';width:'+(h-l)*100/(hi-lo)+'%"></'+mark+'><em class="'+(v===high&&page!==1?'lead':'')+'" style="left:'+at(v)+'"></em></span><span class="val">'+label(v)+'</span></button>';
  }
  body+='</section>';
 }
 $('plot').innerHTML=body;
 document.querySelectorAll('.numrow').forEach(b=>b.onclick=()=>{choice=b.dataset.k;facts()});
 const pairs=task==='0'?533:data.pairs[data.tasks[Number(task)-1]]?.pairs;
 const sample=page===2?data.transfer.recordings[task].n.toLocaleString('en-US')+' separate recordings':metric==='matched_auc'?pairs+' frequency-matched pairs':task==='0'?'480 clips · 4 balanced tasks':'120 clips · 60 per class';
 const adj=page===1&&metric==='accuracy'&&task==='0';
 $('eyebrow').textContent=page===2?'No LLM':'GPT-6.3 Astra Low';
 $('sub').innerHTML='<span>'+sample+'</span><span>'+(lines(choice).ci?(adj?'Adjusted 98.75% intervals':'95% species intervals'):page===2?'Fixed threshold':isRank()?'Ties count as half':'Cutoff of 5')+'</span>';
 const matched=metric==='matched_auc'?'Pairs share a task and have dominant frequencies within one semitone. ':'';
 $('note').innerHTML=page===0?matched+'Timing uses reversal, 50 ms shuffling and envelope leveling. Bands remove four frequency ranges. The eighth edit raises pitch 20%. * Earlier calls on the same clips.':page===1?matched+'Adding timing compares seven edits with band removals alone. The dashed line marks no change. '+(adj?'Intervals account for the four primary comparisons and resample species.':'These intervals are descriptive.'):'The exploratory rule calls a clip a bird when the reversal and shuffle deciles add to at least 9. This tests the labeled focal animal. Different species excludes those in the original 608 recordings. No extra clips went to Astra.';
 facts();
}
panels.forEach((t,i)=>{let b=document.createElement('button');b.textContent=t;b.onclick=()=>changePage(i);$('tabs').appendChild(b)});
$('metric').onchange=e=>{metric=e.target.value;draw()};
$('task').onchange=e=>{task=e.target.value;draw()};
changePage(0);
</script></body></html>
