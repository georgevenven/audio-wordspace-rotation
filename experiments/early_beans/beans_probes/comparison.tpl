<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frozen audio embeddings with GPT-6.3 Astra Low</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#1c2831);font:13px/1.4 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{--ink:var(--foreground,#1c2831);--sub:var(--muted-foreground,#55616d);--edge:var(--border,#d2dbe2);--teal:var(--chart-2,#117468);--blue:var(--chart-1,#3568bf);--gray:var(--muted-foreground,#687887);--label:145px;--value:58px}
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
.numrow{height:31px;position:relative;width:100%;border-radius:5px}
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
main{--label:108px;--value:45px}
nav{gap:0;justify-content:space-between}
header strong{font-size:12px}
nav button,.sub,select,.note,.focus span{font-size:11px}
.sub{align-items:flex-start}
.label{padding-left:3px;font-size:11.5px}.val{font-size:12px;padding-right:1px}
.bands{gap:8px}.band p{display:block;font-size:10.5px}.band p b{display:block;font-size:12px;margin-top:1px}
.axis{font-size:10px}.focus{gap:3px}.focus span{flex-basis:100%}.numrow{height:30px}
}
@media(max-width:330px){main{--label:95px;--value:42px}nav button{font-size:10px}.label{font-size:10.5px}.sub{display:block}.sub span{display:block}.bands{display:grid;grid-template-columns:1fr 1fr}}
</style></head>
<body><main>
<header><strong>BEANS-Next · Astra Low</strong><select id="metric" aria-label="Metric"><option value="accuracy">Accuracy</option><option value="auc">AUROC</option><option value="matched">Frequency-matched AUROC</option><option value="sensitivity">Sensitivity</option><option value="specificity">Specificity</option></select></header>
<nav aria-label="Recording task" id="nav"></nav><div class="sub" id="sub"></div>
<div class="plot" id="plot"></div>
<div id="details" aria-live="polite"></div><p class="note" id="note"></p>
</main><script>
const data=%%DATA%%;
const $=id=>document.getElementById(id), cats=['Mean','Birds','Amphibians','Insects','Mammals'];
const sets=[['Perch','teal',[['perch_d','Directions'],['perch_c','Edits'],['perch_both','Both']]],['SongMAE','blue',[['song_d','Directions'],['song_c','Edits'],['song_both','Both']]],['Controls','gray',[['mel_both','Log-mel · Both'],['direct','Direct measures']]]];
const lookup=Object.fromEntries(sets.flatMap(([g,c,r])=>r.map(([k,s])=>[k,{label:(g==='Controls'?'':g+' · ')+s,color:c}])));
let task=0,metric='accuracy',chosen='perch_c';
function val(k,j){
 const r=data.rows[k],name=data.tasks[j-1];
 if(metric==='matched')return j?data.matched.by_task[name].auc[k]:data.matched.mean_auc[k];
 if(j)return r.by_task[name][metric];
 return r[metric==='auc'?'mean_auc':metric];
}
function display(x){return ['auc','matched'].includes(metric)?x.toFixed(3):(x*100).toFixed(1)+'%'}
function ci(k){if(task)return null;return metric==='accuracy'?data.rows[k].ci:metric==='matched'?data.matched.intervals[k]:null}
function renderDetails(){
 const k=chosen,q=data.rows[k],r=task?q.by_task[data.tasks[task-1]]:q;
 const c=ci(k),spec=lookup[k];
 let detail=metric==='accuracy'?r.hits+' / '+r.n+' correct':metric==='sensitivity'?r.tp+' / '+r.p+' positives found':metric==='specificity'?r.tn+' / '+(r.n-r.p)+' negatives correct':metric==='matched'?'Matched rank '+display(val(k,task)):'Rank '+display(val(k,task));
 if(c)detail+=' · 95% CI '+display(c[0])+'–'+display(c[1]);
 $('details').innerHTML='<div class="focus"><strong>'+spec.label+'</strong><span>'+detail+'</span></div><div class="bands" style="--hue:var(--'+spec.color+')">'+cats.slice(1).map((name,i)=>'<div class="band"><p>'+name+' <b>'+display(val(k,i+1))+'</b></p><div class="rail"><i style="width:'+100*val(k,i+1)+'%"></i></div></div>').join('')+'</div>';
 document.querySelectorAll('.numrow').forEach(e=>e.setAttribute('aria-pressed',e.dataset.key===k?'true':'false'));
}
function draw(){
 [...$('nav').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===task?'true':'false'));
 const rank=['auc','matched'].includes(metric),operating=['sensitivity','specificity'].includes(metric),interval=!!ci(chosen);
 const pop=metric==='matched'?(task?data.matched.by_task[data.tasks[task-1]].n_pairs:data.matched.n_pairs)+' matched pairs':task?'120 recordings · 60 per class':'480 recordings · 4 balanced tasks';
 $('sub').innerHTML='<span>'+pop+'</span><span>'+(interval?'95% intervals by species':operating?'Fixed cutoff of 5':'Ties count as half')+'</span>';
 const all=Object.keys(lookup).map(k=>val(k,task)),top=Math.max(...all);
 const ticks=operating?[0,.25,.50,.75,1]:rank?[.30,.40,.50,.60,.70,.80,.90]:[.40,.50,.60,.70,.80];
 const lo=ticks[0],hi=ticks[ticks.length-1],at=x=>(x-lo)*100/(hi-lo)+'%';
 const axis=ticks.map(x=>'<span class="'+(x===.5?'mid':'')+'" style="left:'+at(x)+'">'+(rank?x.toFixed(2):Math.round(x*100)+'%')+'</span>').join('');
 const guide=ticks.map(x=>'<i class="'+(x===.5?'mid':'')+'" style="left:'+at(x)+'"></i>').join('');
 let body='<div class="axis">'+axis+'</div><div class="guide">'+guide+'</div>';
 for(const [g,color,items] of sets){
 body+='<section class="group" style="--hue:var(--'+color+')"><div class="gname">'+g+'</div>';
 for(const [k,label] of items){
 const x=val(k,task),c=ci(k),l=c?c[0]:Math.min(.5,x),r=c?c[1]:Math.max(.5,x),el=c?'b':'i';
 const caption=lookup[k].label+' · '+display(x)+(c?' · 95% CI '+display(l)+'–'+display(r):'');
 body+='<button class="numrow" data-key="'+k+'" title="'+caption+'" aria-label="'+caption+'"><span class="label">'+label+'</span><span class="track"><'+el+' style="left:'+at(l)+';width:'+(r-l)*100/(hi-lo)+'%"></'+el+'><em class="'+(x===top?'lead':'')+'" style="left:'+at(x)+'"></em></span><span class="val">'+display(x)+'</span></button>';
 }
 body+='</section>'}
 $('plot').innerHTML=body;
 document.querySelectorAll('.numrow').forEach(b=>b.onclick=()=>{chosen=b.dataset.key;renderDetails()});
 $('note').textContent=(metric==='matched'?'Exploratory. Positive and negative clips from the same task have median dominant frequencies within one semitone. A clip can appear in several pairs. ':metric==='auc'?'AUROC compares positive and negative ratings within each task. ':operating?'The dashed line marks 50%. ': 'The dashed line marks chance. ')+(interval?'Intervals cover resampling of species only. ':'')+'One Astra call per row. Select a row for its task breakdown.';
 renderDetails();
}
cats.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s;b.onclick=()=>{task=i;draw()};$('nav').appendChild(b)});
$('metric').onchange=e=>{metric=e.target.value;draw()};draw();
</script></body></html>
