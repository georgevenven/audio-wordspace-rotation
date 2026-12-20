<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Astra and the language of audio embeddings</title>
<style>
*{box-sizing:border-box}
body{font:13px/1.45 var(--font-sans,system-ui,sans-serif);margin:0;color:var(--foreground,#182633);font-variant-numeric:tabular-nums}
main{--ink:var(--foreground,#182633);--soft:var(--muted-foreground,#5d6974);--edge:var(--border,#d7dfe4);--blue:var(--chart-1,#345ac9);--green:var(--chart-2,#10766b);--warm:var(--chart-3,#b0741b);--muted:color-mix(in srgb,var(--soft) 10%,transparent);--txt:170px;--fig:59px}
main.local{max-width:860px;margin:18px auto;padding:0 15px}
button,select{cursor:pointer;background:none;border:0;color:inherit;font:inherit;font-weight:570;padding:0}
a{color:inherit;text-underline-offset:2px}strong,b{font-weight:635}
button:focus-visible,select:focus-visible{outline:2px solid var(--ring,#4c80cb);outline-offset:1px}
nav,.row,.line,.foot,.heading,.flex,.bar,.wrap,.tops,.num{display:flex;align-items:center}
nav{gap:clamp(14px,4vw,34px);border-bottom:1px solid var(--edge)}
nav button{color:var(--soft);border-bottom:2px solid transparent;padding:4px 0 9px}
nav button[aria-pressed=true]{color:var(--ink);border-color:var(--ink);font-weight:680}
.row,.heading,.foot,.tops{justify-content:space-between;gap:10px}
.heading{margin:13px 0 7px;line-height:1.35}
.heading strong{font-size:14px;letter-spacing:-.01em}
.small,.heading span,.note,.foot,.axis,.caption,.legend{color:var(--soft);font-size:12px}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0}
.note{margin:9px 0 1px;line-height:1.45}
.note strong,.foot strong{color:var(--ink)}
.axis{height:25px;position:relative;margin-left:var(--txt);margin-right:var(--fig);font-size:11px}
.axis span{position:absolute;top:4px;transform:translateX(-50%)}
.axis .ref{color:var(--ink);font-weight:650}
.chart{position:relative}
.guides{position:absolute;top:25px;bottom:0;left:var(--txt);right:var(--fig);pointer-events:none}
.guides i{position:absolute;top:0;bottom:0;border-left:1px solid color-mix(in srgb,var(--edge) 75%,transparent)}
.guides .ref{border-left:1px dashed color-mix(in srgb,var(--ink) 65%,transparent)}
.group{position:relative}
.kicker{color:var(--soft);letter-spacing:.075em;font-size:10.5px;text-transform:uppercase;font-weight:680;line-height:1.3;margin:9px 0 3px}
.bar{position:relative;text-align:left;width:100%;height:30px;font-weight:470;border-radius:5px}
.bar:hover,.bar[aria-pressed=true]{background:color-mix(in srgb,var(--c) 9%,transparent)}
.bar[aria-pressed=true] .label{font-weight:660}
.label{width:var(--txt);padding-left:5px;line-height:1.15}
.track{position:relative;flex:1;display:block;height:22px}
.track i,.track b{position:absolute;top:50%;height:5px;background:var(--c);transform:translateY(-50%);border-radius:4px;opacity:.56}
.track b{height:10px;width:10px;opacity:1;transform:translate(-50%,-50%);border-radius:50%}
.bar[aria-pressed=true] b{outline:1.5px solid var(--c);outline-offset:2px}
.num{width:var(--fig);justify-content:flex-end;padding-right:4px;font-weight:660}
.foot{padding-top:10px;margin-top:12px;border-top:1px solid var(--edge);flex-wrap:wrap;gap:3px}
.line{gap:7px;margin:5px 0}.line i{height:9px;background:var(--c);border-radius:2px;display:block}.line .rail{height:9px;flex:1;background:var(--muted);border-radius:2px}
.line .name{width:var(--txt);padding-left:4px}.line b{min-width:42px;text-align:right}
.flex{gap:8px}.wrap{gap:8px;flex-wrap:wrap}
select,.action{border:1px solid var(--edge);border-radius:6px;font-size:12px;padding:5px 8px;max-width:100%;min-width:0}
.action:hover,.play:hover,select:hover{background:var(--muted)}
.action:disabled{color:var(--soft);opacity:.45;cursor:default}
.action.tight{padding:3px 8px;min-width:28px;font-size:15px;line-height:1.4}
option{color:var(--foreground,#182633);background:var(--background,#fff)}
.split{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:14px 0 10px;gap:13px}
.split div{padding-top:7px;border-top:2px solid var(--edge);color:var(--soft);font-size:12px}
.split b{color:var(--ink);font-size:21px;letter-spacing:-.035em;display:block;line-height:1.3}
.matrix{width:100%;border-collapse:separate;border-spacing:4px;table-layout:fixed;margin:4px -4px;width:calc(100% + 8px);text-align:center}
.matrix td{padding:8px 2px;line-height:1.25;border-radius:4px;overflow-wrap:anywhere}
.matrix td strong{font-weight:650}
.matrix th{font-size:11px;line-height:1.2;color:var(--soft);font-weight:520;padding:4px 0}
.matrix tr:nth-child(even) td.plain{background:var(--muted)}
.matrix .click{font:inherit;cursor:pointer;text-decoration:underline;text-underline-offset:3px}
.sep{margin:13px 0 9px;border-top:1px solid var(--edge)}
.desc{display:grid;grid-template-columns:20px 1fr;gap:8px;align-items:start;margin-top:4px}
.desc b{font-size:11px;border-radius:4px;background:var(--muted);text-align:center;padding:2px 0}
.desc span{font-size:12.5px;line-height:1.4;padding-top:1px}
.tools{display:flex;align-items:center;gap:8px;justify-content:space-between;margin:12px 0 8px;flex-wrap:wrap}
.tops{margin:8px 0;flex-wrap:wrap}
.mono{font-family:var(--font-mono,monospace);font-size:12px;letter-spacing:.08em}
.letters{display:grid;grid-template-columns:repeat(32,minmax(1px,1fr));gap:1px}
.letters span{display:block;border-radius:2px;padding:6px 0;font:560 12px/1 var(--font-mono,monospace)}
.letters span.now{box-shadow:inset 0 -3px var(--ink)}
.matrix .lettercell{padding:1px}
.play{max-width:100%;padding:3px 5px;border-radius:5px;font-weight:640;white-space:nowrap}
.play.on{background:var(--muted);color:var(--blue)}
.active{box-shadow:0 0 0 1px color-mix(in srgb,var(--blue) 75%,transparent) inset}
.hi{font-weight:650;color:var(--ink)}
details{border-top:1px solid var(--edge);margin-top:12px;padding-top:7px}
summary{cursor:pointer;font-weight:610}.goto,.play{white-space:nowrap}.goto{flex-shrink:0}.play{flex-shrink:0}
#err{font-size:12px;color:var(--destructive,#a53022)}
.sndbar{height:3px;background:var(--muted);border-radius:2px}
.sndbar i{display:block;height:3px;background:var(--blue);border-radius:2px}
@media(max-width:540px){
main{--txt:126px;--fig:45px}body{font-size:12px}nav{gap:0;justify-content:space-between}
nav button,.note,.foot,.small,.heading span,.caption,.legend,.action,select{font-size:11px}
select,.action{padding:5px 6px}.flex,.wrap,.row,.heading,.tops{gap:5px}
.heading strong{font-size:12.5px}.heading span{text-align:right}.label{padding-left:3px;font-size:11.5px}
.num{padding-right:2px}.axis{font-size:10px}.kicker{font-size:10px}.foot strong{width:100%}
.split{gap:6px}.split div{font-size:11px}.split b{font-size:18px}
.line .name{font-size:11.5px}.line b{font-size:11.5px;min-width:34px}
.matrix{font-size:11.5px;border-spacing:2px;margin:5px -2px;width:calc(100% + 4px)}
.matrix th{font-size:10px}.matrix td{padding:7px 0}.matrix.dense th{font-size:9px}.matrix.dense{font-size:10px}
.desc{gap:5px;grid-template-columns:16px 1fr}.desc span{font-size:11.5px}.desc b{font-size:10px}
.tools{gap:4px}.letters{gap:0}.letters span{font-size:9px;padding:7px 0}.play{padding:4px 1px}
.mono{font-size:10px;letter-spacing:0}.action.tight{min-width:24px;padding:3px 6px}
}
@media(max-width:340px){main{--txt:104px;--fig:42px}nav button,.note,.foot,.small,.caption{font-size:10px}.bar .label{font-size:10.5px}.axis{font-size:9px}.letters span{font-size:8px}.matrix.dense{font-size:9px}.header{flex-wrap:wrap}.tools{flex-wrap:wrap}.split div{font-size:10px}}
</style></head>
<body><main id="app"><nav id="nav" aria-label="Analysis views"></nav><section id="view"></section><div id="err" role="status"></div></main>
<script>
const S=%%DATA%%, audioData=%%AUDIO%%;
const $=id=>document.getElementById(id),pct=v=>(v*100).toFixed(1)+'%',num=v=>Number(v.toFixed(1)),esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const sample=audioData?.src==='examples';
const cases=S.cases.map((r,i)=>i).filter(i=>!audioData||Boolean(audioData.clips[i*4]));
const L=S.language, labels={song_links:'SongMAE · original',song_relabel:'SongMAE · reordered',average:'Both orders',mel_links:'Log-mel',song_letters:'SongMAE',mixed_time:'Shuffled SongMAE',mel_letters:'Log-mel',direct:'Named measures',perch:'Perch changes',energy:'Raw energy loss',perch_rule:'Perch changes',energy_rule:'Raw energy loss'};
let tab=0,selected='average',subset='new',band='perch',caseIdx=cases[0],method='song_letters',revealed=true;
const el=(cls,txt)=>'<div class="'+cls+'">'+txt+'</div>';
const heading=(title,sub)=>'<div class="heading"><strong>'+title+'</strong><span>'+sub+'</span></div>';
const opts=(map,active)=>Object.entries(map).map(([k,v])=>'<option value="'+k+'"'+(String(k)===String(active)?' selected':'')+'>'+v+'</option>').join('');
const button=(id,label)=>'<button class="action" id="'+id+'">'+label+'</button>';
const desc=(key,t)=>'<div class="desc"><b>'+key+'</b><span>'+esc(t)+'</span></div>';
const notes={song_links:'Only the six similarities between four recordings were supplied. Recordings and descriptions were independently ordered.',song_relabel:'A second batch gave every recording a different number. The underlying six similarities were unchanged. The batch also switched to SongMAE alone.',average:'The same 288 clips appear twice. The interval keeps both presentations of each group together.',mel_links:'The six similarities come from an untrained log-mel spectrogram summary.',song_letters:'Each 32-letter sequence shows when short sound patterns recur. A new alphabet was used for every group of four recordings.',mixed_time:'Each recording kept its exact SongMAE symbol counts. Only their order changed. The low control score makes the difference hard to interpret.',mel_letters:'The same 32-symbol procedure was applied to untrained log-mel features.',direct:'Eight named measurements gave Astra frequency, tonality, movement and timing cues.'};
function chart(groups,methods,active,lo,hi,ticks,ref){
 const at=v=>(v-lo)*100/(hi-lo)+'%';
 let axis=ticks.map(v=>'<span class="'+(v===ref?'ref':'')+'" style="left:'+at(v)+'">'+Math.round(v*100)+'%</span>').join('');
 let guides=ticks.map(v=>'<i class="'+(v===ref?'ref':'')+'" style="left:'+at(v)+'"></i>').join('');
 let html=el('axis',axis)+el('guides',guides);
 for(const [name,keys] of groups){
  let content=el('kicker',name);
  for(const [key,hue] of keys){
   const m=methods[key],a=m.accuracy,ci=m.ci95;
   const txt=labels[key]+' · '+pct(a)+' · 95% CI '+ci.map(pct).join(' to ');
   content+='<button class="bar" style="--c:var(--'+hue+')" aria-pressed="'+(key===active)+'" title="'+txt+'" aria-label="'+txt+'" data-k="'+key+'"><span class="label">'+labels[key]+'</span><span class="track"><i style="left:'+at(ci[0])+';width:'+((ci[1]-ci[0])*100/(hi-lo))+'%"></i><b style="left:'+at(a)+'"></b></span><span class="num">'+pct(a)+'</span></button>';
  }
  html+=el('group',content)
 }
 return el('chart',html)
}
function info(k,m,tail){
 return el('foot','<strong>'+num(m.correct)+' / '+m.n+' correct · '+pct(m.accuracy)+'</strong><span>95% CI '+m.ci95.map(pct).join(' to ')+'</span>')+el('note',tail)
}
function mark(k){
 document.querySelectorAll('.bar').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===k))
}
function results(){
 const groups=[['Six pairwise similarities',[['song_links','blue'],['song_relabel','blue'],['average','blue'],['mel_links','soft']]],['Anonymous letters',[['song_letters','green'],['mixed_time','soft'],['mel_letters','soft']]],['Acoustic reference',[['direct','warm']]]];
 const data={...L.methods,average:L.reorder};
 $('view').innerHTML=heading('Matching audio to descriptions','72 groups of four · 288 clips')+el('caption','Astra 6.3 Low · dashed line at 25% chance · 95% intervals by group')+chart(groups,data,selected,.08,.58,[.15,.25,.35,.45,.55],.25)+'<div id="detail" aria-live="polite"></div>';
 function show(k){
  selected=k;mark(k);
  $('detail').innerHTML=info(k,data[k],notes[k])+el('tops','<span class="small">'+(k==='average'?'Select a row for details.':data[k].fully_correct+' of 72 groups entirely correct')+'</span>'+button('open','Inspect a case →'));
  $('open').onclick=()=>{method=k==='average'?'song_links':k;choose(3)}
 }
 document.querySelectorAll('.bar').forEach(b=>b.onclick=()=>show(b.dataset.k));show(selected)
}
function line(name,c,y,t){return '<div class="line"><span class="name">'+name+'</span><div class="rail"><i style="--c:var(--'+c+');width:'+y+'%"></i></div><b>'+t+'</b></div>'}
let focusRow='song_letters_model';
let level='equal',displayCode='song_dynamic';
function blocks(){
 stopSound();
 const natural=level==='natural', i=cases[0], trial=S.excerpts[i], data={};
 const names={pooled:'Block averages',letters:'32 letters',aligned:'Aligned bins',dynamic:'Within-block change'};
 const explanation={
  letters:'Count identical letters in corresponding positions of two blocks.',
  pooled:'Compare averages over each block of eight time bins.',
  aligned:'Compare each time bin with its counterpart, then average the eight similarities.',
  dynamic:'Subtract each block’s own average, compare corresponding time bins, then average the eight similarities.'
 };
 const groups=['song','mel'].map((enc)=>{
  const list=Object.entries(names).map(([name,desc])=>{
   const k=enc+'_'+name,d=natural?S.transfer[enc][name]:S.blocks[level].scores[k];
   data[k]={accuracy:natural?d.fraction:d.estimate,ci95:d.ci};
   labels[k]=desc;
   return [k,enc==='song'?'blue':'green']
  });
  return [enc==='song'?'SongMAE':'Untrained log-mel',list]
 });
 const options={clean:'No added background',equal:'Equal power',louder:'Background +6 dB',natural:'Natural captions'};
 const menu='<div class="tools"><strong>'+(natural?'Does it predict the words?':'What survives in the code?')+'</strong><select id="level" aria-label="Test setting">'+opts(options,level)+'</select></div>';
 const sub=natural?'199 comparisons on the unmodified excerpts. How often did the higher repetition score belong to the recording described with repetition words? Ties count half.':'Two seconds from one recording repeat in one of three orders, AABB, ABAB or ABBA. A fixed rule selects the most similar pairs from four one-second blocks. Scores split ties.';
 $('view').innerHTML=menu+el('note',sub)+el('note','Local calculation without Astra · '+(natural?'50% neutral · 59 groups':'33.3% chance · 72 clips')+' · 95% intervals')+
  (natural?chart(groups,data,displayCode,.20,.8,[.3,.4,.5,.6,.7],.5):chart(groups,data,displayCode,.15,1.05,[1/3,.5,.65,.8,.95],1/3))+'<div id="codeinfo" aria-live="polite"></div>';
 $('level').onchange=e=>{level=e.target.value;blocks()};
 function show(k){
  stopSound();displayCode=k;mark(k);
  const d=data[k], [enc,key]=k.split('_');
  const n=natural?S.transfer[enc][key]:S.blocks[level].scores[k];
  let h=el('foot','<strong>'+num(n.credit)+' / '+(natural?199:72)+' · '+pct(d.accuracy)+'</strong><span>95% CI '+d.ci95.map(pct).join(' to ')+'</span>')+el('note',explanation[key]);
  if(natural){
   h+=el('note','The captions refer to natural sounds with unknown timing. Their wording can also refer to a call outside the excerpt. The controlled mixtures have exact repeats and known boundaries.')
  }else{
   const v=trial.views[level][enc][key],w=S.examplePicks[level][k][i];
   const str=key==='letters'?v.match(/.{8}/g).join(' '):v.join(' &nbsp; ');
   h+=el('tops','<strong>Example '+number(i+1)+' · '+trial.order+'</strong><span class="small">Rule chose '+w.winners.join(' or ')+'</span>'+(audioData?playButton(288,'Play 4 s'):''));
   h+=el('caption',key==='letters'?'Eight letters per second':'Similarities × 100 for blocks 12, 13, 14, 23, 24, 34')+el('mono',str);
   if(audioData){
    h+='<div class="sndbar"><i id="progress" style="width:0%"></i></div>';
    h+='<details><summary>Recording credits</summary>'+[trial.foreground[0],...(level==='clean'?[]:[trial.background])].map((idx,num)=>{
     const [url,lic,file]=audioData.labels[4*i+idx];
     return el('note',(num===0?'Repeated excerpts':'Added background')+' · <a target="_blank" rel="noreferrer" href="'+esc(url)+'">'+esc(file)+'</a> · '+esc(lic))
    }).join('')+'</details>'
   }
  }
  $('codeinfo').innerHTML=h;
  if(audioData&&!natural)document.querySelector('#codeinfo .play').onclick=()=>playClip(288)
 }
 document.querySelectorAll('.bar').forEach(b=>b.onclick=()=>show(b.dataset.k));show(displayCode)
}
function repeats(){
 const d=S.patterns.recurrence, config={}, groups=[];
 for(const [m,name] of [['song_letters','SongMAE letters'],['mixed_time','SongMAE · time shuffled'],['mel_letters','Log-mel letters']]){
  const v=d[m],a=m+'_model',b=m+'_data';
  labels[a]='Astra’s pairing';labels[b]='Dataset pairing';
  config[a]={accuracy:v.fraction,ci95:v.ci,method:m};
  config[b]={accuracy:v.gold_fraction,ci95:v.gold_ci,method:m};
  groups.push([name,[[a,'blue'],[b,'green']]])
 }
 const j=cases[0],q=S.cases[j];
 $('view').innerHTML=heading('Does Astra read recurrence as repetition?','Astra 6.3 Low · exploratory')+
 el('note','A return is a letter reappearing after a different one. <strong>ababa</strong> has three returns and <strong>aaabb</strong> has none. How often did wording like “repeated” or “a series” go to the string with more returns?')+
 el('note','199 pairs in 59 groups · ties count half · 50% neutral · 95% intervals by group')+
 chart(groups,config,focusRow,.30,.86,[.4,.5,.6,.7,.8],.5)+
 '<div id="detail" aria-live="polite"></div>'+
 el('tops','<span class="small">Highlighted letters mark returns in clip 1 of case '+number(j+1)+'.</span>'+button('hear',(audioData?'Listen to':'Inspect')+' case '+number(j+1)+' →'))+
 '<div id="returns"></div><div id="exampleNote" class="note"></div>';
 function show(k){
  focusRow=k;mark(k);
  const a=config[k],m=a.method,v=d[m];
  $('detail').innerHTML=el('foot','<strong>'+labels[k]+' · '+pct(a.accuracy)+'</strong><span>95% CI '+a.ci95.map(pct).join(' to ')+'</span>')+
   el('note','Astra made that association '+(100*v.diff).toFixed(1)+' percentage points more often than the dataset did. The prompt asked Astra to consider repetition. See Matching for accuracy.');
  const word=q[m][0],seen=new Set();let n=0;
  $('returns').innerHTML='<div class="letters">'+[...word].map((ch,t)=>{
   const back=seen.has(ch)&&word[t-1]!==ch;seen.add(ch);n+=Number(back);
   return '<span style="text-align:center;background:'+(back?'color-mix(in srgb,var(--blue) 24%,transparent)':'var(--muted)')+';font-weight:'+(back?750:450)+'">'+ch+'</span>'
  }).join('')+'</div>';
  const name=who=>esc(q.d['ABCD'.indexOf(q.p[who][0])]);
  $('exampleNote').innerHTML='<strong>'+n+' return'+(n===1?'':'s')+'</strong> · Astra picked “'+name(m)+'”. '+(q.p[m][0]===q.p.gold[0]?'The dataset agrees.':'The dataset says “'+name('gold')+'”.');
  $('hear').onclick=()=>{caseIdx=j;method=m;revealed=true;choose(3)}
 }
 document.querySelectorAll('.bar').forEach(b=>b.onclick=()=>show(b.dataset.k));show(focusRow)
}
function consistency(){
 const ag=S.agreement.items;
 const exampleIndex=cases.includes(5)?5:67;
 const caseLabel=number(exampleIndex+1);
 $('view').innerHTML=heading('Do answers follow the recording?','Same clips · new numbers')+el('note','All four recordings changed position. The descriptions stayed in place. On the repeat, all cases used SongMAE.')+
 el('split','<div><b>'+ag.observed+'</b>choices followed the same recording</div><div><b>'+Math.round(ag.expected)+'</b>expected if renumbering had no effect</div><div><b>'+ag.right+'</b>of the repeated choices were correct</div>')+
 el('note','Astra repeated all four assignments in '+S.agreement.all_four.observed+' groups after undoing the renumbering. None of those groups was fully correct.')+
 el('sep','')+heading('Which matches sound plausible?','Correlation · scale 0 to 1')+
 el('caption','In a separate call, Astra predicted how similar each pair of descriptions would sound. The bars compare those judgments with the six SongMAE similarities, averaged over 72 groups.')+
 [['song_links','Astra · first order','blue'],['song_relabel','Astra · reordered','blue'],['gold','Dataset pairing','green']].map(([k,t,c])=>line(t,c,100*S.corr[k],S.corr[k].toFixed(3))).join('')+
 el('note','An assignment can reproduce Astra’s own expectations about sound and still pair a recording with the wrong description. These are exploratory comparisons.')+
 el('tops','<span class="small">Case '+caseLabel+' had the same assignments in both orders.</span>'+button('example','Inspect case '+caseLabel+' →'));
 $('example').onclick=()=>{caseIdx=exampleIndex;method='song_links';revealed=true;choose(3)}
}
function frequency(){
 const t=S.band[subset], methods=t.methods, delta=t.contrast;
 const groups=[['Astra · four digits',[['perch','blue'],['energy','green']]],['Fixed rule alone',[['perch_rule','blue'],['energy_rule','green']]]];
 const head='<div class="tools"><strong>Animal classification</strong><select id="subset" aria-label="Recordings">'+opts({new:'Additional 180',previous:'Previous 270',all:'Combined 450'},subset)+'</select></div>';
 const c=t.sensitivity;
 $('view').innerHTML=head+el('caption',t.per_class[0]+' clips per class · '+t.species+' species · 33.3% chance')+chart(groups,methods,band,.125,.775,[.2,1/3,.5,.65],1/3)+
 '<div id="detail" aria-live="polite"></div>'+el('note','<strong>Perch minus energy with Astra</strong> &nbsp; +'+(100*delta.difference).toFixed(1)+' percentage points. The paired 95% interval runs from '+delta.ci95.map(v=>(100*v).toFixed(1)).join(' to ')+'.')+
 el('note','One invalid letter marked a ten-answer block wrong under the original rule. Keeping the readable letters gives '+c.one_slot[0]+' correct for Perch and '+c.one_slot[1]+' for energy. The corresponding interval ranges from '+t.slot_ci.map(x=>(100*x).toFixed(1)).join(' to ')+' points. The fixed rule splits ties.');
 $('subset').onchange=e=>{subset=e.target.value;frequency()};
 function show(k){
  band=k;mark(k);const m=methods[k];
  $('detail').innerHTML=info(k,{...m,n:t.n},'Recall by class')+['Amphibians','Insects','Mammals'].map((name,i)=>line(name,k.startsWith('perch')?'blue':'green',m.recall[i]*100,pct(m.recall[i]))).join('')
 }
 document.querySelectorAll('.bar').forEach(b=>b.onclick=()=>show(b.dataset.k));show(band)
}
const choices={song_letters:'SongMAE letters',mixed_time:'Shuffled letters',mel_letters:'Log-mel letters',song_links:'SongMAE similarities',song_relabel:'New recording numbers',mel_links:'Log-mel similarities',direct:'Named measurements'};
const PAIRS=[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]];
const palette=['#457cca','#c39438','#a05991','#19a58e','#ca6553','#628932','#8d71cc','#b15d76','#37a5b8','#a79547','#457869','#a07a65'];
const number=i=>String(i).padStart(2,'0');
let playing=-1, sound=null;
function stopSound(){
 if(sound){sound.pause();sound.onended=null;sound.ontimeupdate=null;sound=null}
 playing=-1;
 document.querySelectorAll('.play').forEach(b=>{b.classList.remove('on');b.textContent=b.dataset.title});
 document.querySelectorAll('.now').forEach(e=>e.classList.remove('now'));
 if($('progress'))$('progress').style.width='0%';
 $('err').textContent=''
}
function playButton(j,title){
 return '<button class="play" data-clip="'+j+'" data-title="▶ '+title+'" aria-label="Play recording '+title+'">▶ '+title+'</button>'
}
function playClip(j){
 if(playing===j){stopSound();return}
 stopSound();playing=j;
 const snd=sound=new Audio(j===288?audioData.blocks[level]:audioData.clips[j]);
 document.querySelectorAll('.play[data-clip="'+j+'"]').forEach(b=>{b.classList.add('on');b.textContent='■ '+b.dataset.title.slice(2)});
 function position(){
  if(sound!==snd||!snd.duration)return;
  const value=snd.currentTime/snd.duration;
  if($('progress'))$('progress').style.width=value*100+'%';
  document.querySelectorAll('.now').forEach(e=>e.classList.remove('now'));
  const cell=document.querySelector('.letters[data-clip="'+j+'"]');
  if(cell&&method!=='mixed_time')cell.children[Math.min(31,Math.floor(value*32))].classList.add('now')
 }
 snd.onended=stopSound;
 const animate=()=>{if(sound===snd){position();requestAnimationFrame(animate)}};
 snd.play().then(animate).catch(()=>{if(sound===snd){stopSound();$('err').textContent='Playback failed. Open this file locally in a browser that supports FLAC audio.'}})
}
function colors(code,j){
 return '<div class="letters" data-clip="'+j+'">'+code.split('').map(s=>'<span style="background:color-mix(in srgb,'+palette['abcdefghjkmn'.indexOf(s)]+' 32%,transparent)">'+s+'</span>').join('')+'</div>'
}
function casePanel(){
 stopSound();
 const r=S.cases[caseIdx],syms=method==='mixed_time'||method.endsWith('letters'),dir=method==='direct',reordered=method==='song_relabel';
 const order=reordered?r.order:[0,1,2,3],p=r.p[method],key=order.map(i=>r.p.gold[i]).join(''),hits=[...p].filter((c,i)=>c===key[i]).length;
 const menu=Object.fromEntries(cases.map(i=>[i,'Case '+number(i+1)]));
 let h=(sample?heading('Selected examples','4 cases · 16 excerpts'):audioData?heading(audioData.src==='inaturalist'?'iNaturalist':'Xeno-canto','36 cases · 144 excerpts'):'')+el('tools',el('flex','<button id="prev" aria-label="Previous group" class="action tight">‹</button><select id="case" aria-label="Group">'+opts(menu,caseIdx)+'</select><button id="next" aria-label="Next group" class="action tight">›</button>')+
 '<select id="method" aria-label="Representation">'+opts(choices,method)+'</select>');
 h+=el('caption',syms?'Each row is one clip in 32 time bins. Colors distinguish arbitrary letters. '+(method==='mixed_time'?'These bins are shuffled.':'The alphabet changes in every group.'):dir?'Dominant frequencies in Hz, tonal concentration, pitch change, activity, burst count and median burst duration.':'Larger numbers mean closer sounds. '+(reordered?'Small labels identify each original clip. ':'')+'The strongest pair is outlined.');
 let table='<table class="matrix'+(dir?' dense':'')+'"><thead><tr><th style="width:'+(syms?9:12)+'%">Clip</th>';
 if(syms)table+='<th>Acoustic symbols</th>';
 else if(dir)table+=['Low','Mid','High','Tone','Bend','Act.','Bursts','ms'].map(t=>'<th>'+t+'</th>').join('');
 else table+=order.map((x,i)=>'<th>'+(i+1)+'</th>').join('');
 table+='<th style="width:10%">Astra</th><th style="width:9%">Key</th></tr></thead><tbody>';
 for(let i=0;i<4;i++){
   const original=order[i],clip=caseIdx*4+original;
   table+='<tr><td class="plain">'+(audioData?playButton(clip,i+1):'<strong>'+(i+1)+'</strong>')+(reordered?'<br><small>was '+(original+1)+'</small>':'')+'</td>';
   if(syms)table+='<td class="lettercell">'+colors(r[method][original],clip)+'</td>';
   else if(dir)table+=r.direct[i].map(v=>'<td class="plain">'+v+'</td>').join('');
   else{
    const values=r[method==='mel_links'?'mel_links':'song_links'];
    for(let j=0;j<4;j++){
     if(j===i){table+='<td class="small">·</td>';continue}
     const pair=[original,order[j]].sort(),v=values[PAIRS.findIndex(a=>a[0]===pair[0]&&a[1]===pair[1])];
     const ratio=(v-Math.min(...values))/Math.max(1,Math.max(...values)-Math.min(...values));
     table+='<td class="'+(v===Math.max(...values)?'active hi':'')+'" style="background:color-mix(in srgb,var(--blue) '+(4+ratio*25)+'%,transparent)">'+v+'</td>';
    }
   }
   table+='<td class="plain"><b>'+p[i]+'</b></td><td style="background:'+(revealed&&p[i]===key[i]?'color-mix(in srgb,var(--green) 15%,transparent)':'transparent')+'">'+(revealed?key[i]:'?')+'</td></tr>'
 }
 h+=table+'</tbody></table>';
 if(audioData)h+='<div class="sndbar"><i id="progress" style="width:0%"></i></div>';
 h+=el('tops','<strong>'+(revealed?hits+' of 4 correct':'Answers hidden')+'</strong>'+button('reveal',revealed?'Hide key':'Show key'));
 h+=r.d.map((x,i)=>desc('ABCD'[i],x)).join('');
 h+=el('sep','')+el('caption','Independent judgments of similarity from descriptions alone, on a 0–9 scale');
 h+=el('wrap',PAIRS.map(([a,b],i)=>'<span class="mono">'+'ABCD'[a]+'ABCD'[b]+' <b>'+r.ls[i]+'</b></span>').join(''));
 if(!audioData)h+=el('note','Astra received one representation and the four descriptions. The answer key and the separate similarity judgments were withheld.');
 if(audioData){
  h+=el('note','Play a clip with ▶. The audio comes from the same windows used for encoding. Astra received the descriptions and the representation in text.');
  if(sample){
   h+=el('note','Case 01 is the first group. Cases 02 and 27 are the first perfect matches with similarities and letters respectively. Case 06 is the first group where Astra repeated its assignment after renumbering. These examples illustrate the methods. Scores use all 72 groups.')
  }else{
  h+='<details><summary>Listen to the closest recording in the same source</summary>'+el('note','This local comparison looks across 144 recordings per source. The matching prompt supplied four recordings per case.');
  for(let i=0;i<4;i++){
   const which=method.startsWith('mel')?'mel':'song', j=audioData.neighbors[which][4*caseIdx+order[i]], a=S.cases[Math.floor(j/4)],text=a.d['ABCD'.indexOf(a.p.gold[j%4])];
   h+=el('row',playButton(j,'Near '+(i+1))+'<span class="small">'+(revealed?esc(text):'Description hidden')+'</span><button class="action goto" data-j="'+j+'">Case '+number(1+Math.floor(j/4))+' →</button>')
  }
  h+='</details>';
  }
  h+='<details><summary>Recording sources and licenses</summary>';
  h+=order.map((i,k)=>{const [url,lic,file,dur,off]=audioData.labels[caseIdx*4+i];return el('note',(k+1)+' · <a target="_blank" rel="noreferrer" href="'+esc(url)+'">'+esc(file)+'</a> · '+lic+' · '+dur+' s from '+off+' s')}).join('');
  h+=el('note','BEANS-Next recording excerpts, resampled to 16 kHz mono and peak normalized for this experiment. Follow the source links for the original contributors. The individual recording licenses apply.')+'</details>'
 }
 $('view').innerHTML=h;
 $('prev').onclick=()=>{caseIdx=cases[(cases.indexOf(caseIdx)+cases.length-1)%cases.length];casePanel()};$('next').onclick=()=>{caseIdx=cases[(cases.indexOf(caseIdx)+1)%cases.length];casePanel()};
 $('method').onchange=e=>{method=e.target.value;casePanel()};$('case').onchange=e=>{caseIdx=Number(e.target.value);casePanel()};$('reveal').onclick=()=>{revealed=!revealed;casePanel()};
 document.querySelectorAll('.play').forEach(b=>b.onclick=()=>playClip(+b.dataset.clip));
 document.querySelectorAll('.goto').forEach(b=>b.onclick=()=>{caseIdx=Math.floor(+b.dataset.j/4);casePanel()});
}
function choose(i){
 stopSound();tab=i;
 [...$('nav').children].forEach(b=>b.setAttribute('aria-pressed',i===Number(b.dataset.tab)));
 [results,consistency,frequency,casePanel,repeats,blocks][i]()
}
[[0,'Matching'],[4,'Repeats'],[5,'Blocks'],[1,'Order'],[2,'Bands'],[3,audioData?'Listen':'Cases']].forEach(([i,name])=>{
 const b=document.createElement('button');b.textContent=name;b.dataset.tab=i;b.onclick=()=>choose(i);$('nav').appendChild(b)
});
if(audioData&&!sample)$('app').classList.add('local');
choose(sample?4:audioData?3:0);
</script></body></html>
