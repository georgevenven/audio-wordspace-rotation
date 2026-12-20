<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dax and Mip · Reading an acoustic vocabulary</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#1c2836);font:13px/1.48 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{--ink:var(--foreground,#1c2836);--mut:var(--muted-foreground,#626e79);--rule:var(--border,#d2dbe2);--quiet:color-mix(in srgb,var(--mut) 9%,transparent);--a:var(--chart-1,#2765cf);--b:var(--chart-2,#00846f);--c:var(--chart-3,#b26d20);--d:var(--chart-4,#945bab);--rose:var(--destructive,#b44436);--good:var(--success,#0a8064);--rad:var(--radius,8px);--title:167px;--fig:119px}
main.local{max-width:880px;margin:14px auto;padding:0 16px}
a{color:inherit;text-underline-offset:2px}button,select{font:inherit;font-weight:560;color:inherit;border:none;cursor:pointer;background:none;padding:0}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid var(--ring,#548be2);outline-offset:2px}
select,.btn{border:1px solid var(--rule);border-radius:6px;padding:5px 9px;font-size:12px;min-width:0}
option{background:var(--background,#fff);color:var(--foreground,#1c2836)}
.btn:hover,select:hover,button:hover{background:var(--quiet)}
.btn.selected{background:var(--ink);color:var(--background,#fff);border-color:var(--ink)}
nav,.flex,.spread,.legend,.key,.values,.row,.stamp,.navset,.action,.ref,.control,.links{display:flex;align-items:center}
nav{gap:28px;border-bottom:1px solid var(--rule);margin:0 0 13px}
nav button{padding:6px 0 10px;color:var(--mut);border-bottom:2px solid transparent;font-weight:580}
nav button[aria-pressed=true]{color:var(--ink);border-color:var(--ink);font-weight:680}
.spread{justify-content:space-between;gap:8px}.flex,.key,.navset,.action,.links{gap:7px}.action,.links,.spread{flex-wrap:wrap}
b,strong{font-weight:650}
h2{font-size:15px;line-height:1.35;letter-spacing:-.015em;margin:0}
.cap,.note,.mini,.legend,.hint,.axis,.colhead{color:var(--mut);font-size:12px}
.note{margin:8px 0}.note b,.cap b,.hint b{color:var(--ink)}
.mini{font-size:11px}.legend{gap:19px;margin:11px 0 5px;flex-wrap:wrap}
.shape{display:inline-block;background:var(--t);width:10px;height:10px;border-radius:50%;flex-shrink:0}
.shape.second{border-radius:2px;background:none;border:2px solid var(--t)}
.separator{border-top:1px solid var(--rule);margin:12px 0}
.plot{position:relative;--left:var(--title);--right:var(--fig)}
.plot.comp{--right:56px}
.axis{height:25px;position:relative;font-size:11px;margin-right:var(--right);margin-left:var(--left)}
.axis span{position:absolute;transform:translateX(-50%);top:3px}
.grid{position:absolute;left:var(--left);right:var(--right);bottom:0;top:25px;pointer-events:none}
.grid i{position:absolute;top:0;bottom:0;border-left:1px solid color-mix(in srgb,var(--mut) 18%,transparent)}
.grid i.chance{border-left:1px dashed var(--mut)}
.row{position:relative;height:42px;width:100%;border-radius:5px;line-height:1.15;text-align:left;font-weight:480}
.row b{font-weight:600}
.row:hover,.row[aria-pressed=true]{background:color-mix(in srgb,var(--a) 8%,transparent)}
.row[aria-pressed=true] .rl{font-weight:660}
.rl{width:var(--left);padding:0 4px}
.track{position:relative;height:22px;flex:1}.track i{position:absolute;top:50%;transform:translateY(-50%);background:var(--mut);height:2.5px;opacity:.47;border-radius:3px}
.track .shape{position:absolute;transform:translate(-50%,-50%);top:50%}
.track .shape.second{background:var(--background,#fff)}
.values{width:var(--right);justify-content:flex-end;gap:4px;padding-right:3px}
.values b{text-align:right;width:54px;font-size:12px}
.comp .row{height:31px}.comp .track i{background:var(--t);opacity:.48;height:5px}
.comp .row[aria-pressed=true] .shape{outline:1px solid var(--t);outline-offset:2px}
.row .b{color:var(--b)}.row .a{color:var(--a)}
.kicker{font-size:10.5px;color:var(--mut);font-weight:690;letter-spacing:.065em;text-transform:uppercase;margin:10px 0 3px;position:relative}
.stamp{gap:6px;flex-wrap:wrap;margin:8px 0}
.chip{font-size:11px;padding:2px 6px;border-radius:4px;background:var(--quiet);font-weight:550}
.summary{margin:12px 0 8px;border-top:1px solid var(--rule);padding-top:10px}
.pair{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:10px 0}
.pair>div{padding-top:6px;border-top:2px solid var(--t);font-size:12px;color:var(--mut)}
.pair b{display:block;color:var(--ink);font-size:21px;line-height:1.3;letter-spacing:-.025em}
.matrix{width:100%;border-collapse:separate;table-layout:fixed;border-spacing:4px;text-align:center}
.matrix th{font-size:11.5px;font-weight:580;color:var(--mut);padding:2px}
.matrix td{padding:8px 2px;border-radius:4px;line-height:1.25}
.matrix th:first-child,.matrix td:first-child{text-align:left}
.views{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:10px}
.views select{max-width:100%}
.navset{gap:4px}
.smallbtn{min-width:25px;padding:4px 6px;line-height:1.3;font-size:15px}
.refrow{display:grid;grid-template-columns:1fr 1fr;gap:22px;margin:10px 0}
.ref{gap:8px}.ref .strip{flex:1}
.strip{display:grid;gap:1.5px;grid-template-columns:repeat(var(--n),minmax(0,1fr));min-width:0}
.strip span{font:600 13px/1.1 var(--font-mono,monospace);text-align:center;padding:8px 0;border-radius:3px;background:color-mix(in srgb,var(--t) 21%,transparent)}
.strip .lit{outline:2px solid var(--ink);outline-offset:-1px;background:color-mix(in srgb,var(--t) 55%,transparent)}
.player{white-space:nowrap;padding:5px 8px;border-radius:5px;font-size:12px;font-weight:620;min-width:62px;flex-shrink:0;background:var(--quiet);text-align:center}
.player.playing{background:var(--ink);color:var(--background,#fff)}
.control{gap:12px;justify-content:space-between;margin-top:11px}
.control .cap{flex:1}
.timeline{display:flex;align-items:flex-start;gap:8px;margin:5px 0}
.event{min-width:0;text-align:center}.event .mini{display:block;margin-bottom:3px}
.event+.event:nth-child(3){border-left:1px dashed var(--mut);padding-left:8px}
.event .strip span{font-size:12px}
.signal{position:relative;height:3px;margin-top:7px;border-radius:3px;background:var(--quiet)}
.signal i{height:3px;border-radius:3px;width:0;display:block;background:var(--a)}
.playbox{margin-top:3px}
h3{font-size:13px;margin:8px 0}
.smallrow{display:flex;justify-content:space-between;gap:10px;align-items:center;margin:4px 0}
.smallrow .hint{min-width:0}
.inputspace{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:12px}
.inputspace .btn{min-width:57px}
.good{background:color-mix(in srgb,var(--b) 12%,transparent)}
.bad{background:color-mix(in srgb,var(--rose) 10%,transparent)}
.qa{border-spacing:4px 2px}
.qa td{font-size:12px;padding:5px 1px}.qa td:first-child,.qa th:first-child{width:41%}
details{margin:9px 0 4px;border-top:1px solid var(--rule);padding-top:7px}
summary{cursor:pointer;font-size:12px;font-weight:590}
.detail{font-size:11.5px;overflow-wrap:anywhere;color:var(--mut);margin:4px 0}
#err{color:var(--rose);font-size:12px}
@media(max-width:560px){
body{font-size:12px}main{--title:123px;--fig:89px}
nav{justify-content:space-between;gap:2px}nav button{font-size:11.5px}
h2{font-size:13px}.cap,.note,.legend,.hint,.mini,.pair>div{font-size:11px}
.legend{gap:5px 11px}.legend .key{gap:4px}
.values b{width:41px;font-size:10.8px}.values{gap:2px;padding:0 2px 0 4px}.rl{padding:0 3px;font-size:11.5px}
.axis{font-size:10px}.comp .row{height:34px}.plot.comp{--right:46px}
.kicker{font-size:10px}.row{height:44px}
.pair{gap:8px}.pair b{font-size:18px}
select,.btn{padding:5px 6px;font-size:11px}.smallbtn{min-width:20px;font-size:13px}
.views,.spread,.navset,.action{gap:4px}.views select{max-width:157px}
.matrix td,.matrix th,.qa td{font-size:11px}
.refrow{gap:5px;grid-template-columns:1fr}.ref .strip{max-width:255px}.ref{justify-content:space-between}
.strip{gap:1px}.strip span{font-size:12px;padding:6px 0}.player{font-size:11px;min-width:55px;padding:5px}
.timeline{gap:3px}.event+.event:nth-child(3){padding-left:3px}.event .strip span{font-size:9px;padding:8px 0}.event .mini{font-size:10px}
.inputspace,.control{gap:7px}.inputspace .btn{min-width:40px}h3{font-size:12px}
}
@media(max-width:350px){main{--title:104px;--fig:80px}.values b,.axis,nav button{font-size:10px}.rl{font-size:10.5px}.event .strip span{font-size:8px}.event .strip{gap:0}.views select{max-width:125px}}
</style></head><body>
<main id="app"><nav aria-label="Evidence" id="tabs"></nav><section id="view"></section><div id="err" role="status"></div></main>
<script>
const S=%%DATA%%;
const clips=%%SOUNDS%%;
const $=id=>document.getElementById(id),el=(c,t)=>'<div class="'+c+'">'+t+'</div>',pct=x=>(x*100+1e-8).toFixed(1)+'%',esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const note=t=>el('note',t),cap=t=>el('cap',t),title=t=>'<h2>'+t+'</h2>',sep=()=>el('separator',''),spread=(a,b)=>el('spread',a+b),btn=(id,label,more='')=>'<button type="button" class="btn '+more+'" id="'+id+'">'+label+'</button>';
const opts=(map,val)=>Object.entries(map).map(([k,v])=>'<option value="'+k+'"'+(String(k)===String(val)?' selected':'')+'>'+esc(v)+'</option>').join('');
const select=(id,label,map,val)=>'<select id="'+id+'" aria-label="'+label+'">'+opts(map,val)+'</select>';
const names={D:'Dax',M:'Mip',B:'Both',N:'Neither',X:'New',Y:'Yes','?':'Invalid'};
const questions={first:'Which came first?',return:'Which returned?',length:'Which lasted longer?',novel:'Any unfamiliar call?',all:'All four correct'};
const words={paired:'SongMAE',song:'Original names',swap:'Names swapped',shuffle:'Time shuffled',mel:'Log-mel',song_bag:'Letter counts',song_lcs:'Letter subsequence',song_dense:'SongMAE vectors',mel_dense:'Log-mel vectors'};
const panels={new:'New recordings',replay:'Replays'};
const limit=clips.length||S.cases.length;
let tab=0,focusQ='first',comparison='paired',subset='new',idx=0,variant='song',guess=null,reveal=false,sound=null,playing=-1,rate=1;
const hue=c=>'var(--'+c+')';
const key=(c,label,second=false)=>'<span class="key"><i class="shape '+(second?'second':'')+'" style="--t:'+hue(c)+'"></i>'+label+'</span>';
const dot=(c,pos,second=false)=>'<b class="shape '+(second?'second':'')+'" style="--t:'+hue(c)+';left:'+pos+'%"></b>';
const band=(lo,hi)=>'<i style="left:'+lo+'%;width:'+Math.max(0,hi-lo)+'%"></i>';
const small=t=>'<span class="mini">'+t+'</span>';
function grid(ticks,at,ref){
 return el('axis',ticks.map(t=>'<span style="left:'+at(t)+'%">'+Math.round(t*100)+'%</span>').join(''))+
 el('grid',ticks.map(t=>'<i class="'+(t===ref?'chance':'')+'" style="left:'+at(t)+'%"></i>').join(''))
}
function row(k,label,track,values,c='a'){
 return '<button class="row" style="--t:'+hue(c)+'" data-key="'+k+'"><span class="rl">'+label+'</span><span class="track">'+track+'</span><span class="values">'+values+'</span></button>'
}
function mark(k){document.querySelectorAll('.row').forEach(x=>x.setAttribute('aria-pressed',x.dataset.key===k))}
function stat(c,n,t){return '<div style="--t:'+hue(c)+'"><b>'+n+'</b>'+t+'</div>'}
function counts(d){return Math.round(2*d.sum)+' / '+2*d.n}
function nameOf(x,i){return i===3?(x==='Y'?'Yes':x==='N'?'No':'Invalid'):names[x]}
function goScene(i,show=true){idx=i;variant='song';guess=null;reveal=show;choose(3)}
function results(){
 const at=x=>100*(x+.04)/1.08;
 let h=grid([0,.25,.5,.75,1],at,-1);
 for(const [k,label] of Object.entries(questions)){
  const a=S.new.primary[k].mean,b=S.replay.primary[k].mean;
  h+=row(k,label,band(at(a),at(b))+dot('b',at(b),true)+dot('a',at(a)),'<b class="a">'+pct(a)+'</b><b class="b">'+pct(b)+'</b>')
 }
 $('view').innerHTML=spread(title('Can Astra use two new names for calls?'),small('GPT-6.3 Astra · Low'))+
 note('Astra saw <b>Dax</b> and <b>Mip</b> as letter strings, then four events with a pause in the middle. Replays reused the named sounds. New recordings used other examples of the same call types.')+
 el('legend',key('a','New recordings · 64 scenes')+key('b','Replays · 32 scenes',true))+el('plot',h)+
 cap('Each scene ran twice with the names swapped. Both groups include added background audio. Astra received letters only.')+
 '<div id="focus" aria-live="polite"></div>';
 function show(k){
  focusQ=k;mark(k);const d=S.new.primary[k],b=S.replay.primary[k];
  const notes={
   first:'The opening pair contained one of each named call. Guessing gives 50%. The interval resamples scenes, keeping each pair of replies together.',
   return:'After the pause the answer could be Dax, Mip, both or neither. Each was correct equally often across both name assignments. Guessing gives 25%.',
   length:'One event could be 600 ms instead of 400 ms. Each letter spans 50 ms. Only 52 of 78 presentations with a longer named event got its name right.',
   novel:'In half the scenes, a new call type appeared after the pause. On new recordings, Astra noticed one in 27 of 64 presentations that contained one.',
   all:'Only 11 of 64 new-recording scenes received four correct answers under both naming orders. Replays reached 22 of 32.'
  };
  $('focus').innerHTML=el('summary',spread('<strong>'+questions[k]+'</strong>',small('95% interval for new recordings · '+d.ci.map(pct).join(' to ')))+
    el('stamp','<span class="chip">'+counts(d)+' new</span><span class="chip">'+counts(b)+' replay</span>')+note(notes[k])+
    spread(small('Select a question for details.'),btn('trial',clips.length?'Try a scene →':'Inspect a scene →')));
  $('trial').onclick=()=>goScene(0,false)
 }
 document.querySelectorAll('.row').forEach(b=>b.onclick=()=>show(b.dataset.key));show(focusQ)
}
function comparisonPanel(){
 const d=S[subset],m=d.matches;
 const at=x=>100*(x-.34)/.69;
 const groups=[['Astra · anonymous symbols',[['paired','a'],['shuffle','d'],['mel','b']]],['Fixed rules · SongMAE letters',[['song_bag','a'],['song_lcs','a']]],['Fixed rules · continuous features',[['song_dense','a'],['mel_dense','b']]]];
 let h=grid([.4,.5,.6,.7,.8,.9,1],at,.5);
 for(const [heading,list] of groups){
  h+=el('kicker',heading);
  for(const [k,c] of list){
   const v=m[k];
   h+=row(k,words[k],band(at(v.ci[0]),at(v.ci[1]))+dot(c,at(v.mean)),'<b>'+pct(v.mean)+'</b>',c)
  }
 }
 $('view').innerHTML=spread(title('Which call came first?'),select('subset','Test group',panels,subset))+
 note('One Dax and one Mip · 50% chance · 95% intervals by scene')+el('plot comp',h)+'<div id="focus" aria-live="polite"></div>';
 $('subset').onchange=e=>{subset=e.target.value;comparisonPanel()};
 function show(k){
  comparison=k;mark(k);const t=m[k];
  const notes={
   paired:'Ordered SongMAE symbols, averaged over both name assignments. Original names scored '+pct(m.song.mean)+' and reversed names '+pct(m.swap.mean)+'.',
   shuffle:'Independently shuffled each reference and event string. Counts and durations stayed the same. Astra saw one version per scene.',
   mel:'The same encoding procedure used an untrained log-mel spectrogram. Astra saw one version per scene.',
   song_bag:'Match the two opening events by letter counts and split ties. The first event alone gave '+(subset==='new'?'62.5%':'93.8%')+'. Matching both allows elimination. No language model.',
   song_lcs:'Maximize the total length of shared subsequences, normalized by string lengths. Split ties. No language model.',
   song_dense:'Compare the continuous SongMAE features before assigning letters. Match nearest frames in both directions. No language model.',
   mel_dense:'Repeat continuous nearest-frame matching using log-mel features. No language model.'
  };
  const ci=t.ci[0]===t.ci[1]?'All sampled scenes correct. The bootstrap interval collapses.':'95% interval · '+t.ci.map(pct).join(' to ');
  $('focus').innerHTML=el('summary',spread('<strong>'+words[k]+' · '+pct(t.mean)+'</strong>',small(ci))+note(notes[k])+
     el('pair',stat('a',d.swap.both_right,'right both ways')+stat('c',d.swap.both_wrong,'wrong both ways')+stat('d',d.swap.first_only+d.swap.second_only,'right once'))+
     cap('SongMAE name swap · '+d.n+' scenes. The physical reference order stayed fixed.'))
 }
 document.querySelectorAll('.row').forEach(b=>b.onclick=()=>show(b.dataset.key));show(comparison)
}
function after(){
 const d=S[subset],m=d.conf.returns_matrix, choices=['Dax','Mip','Both','Neither'];
 let h=spread(title('Who returned after the pause?'),select('subset','Test group',panels,subset))+
 note('Rows show which names came back. Columns show Astra’s answers. Both presentations count, with swapped names restored to their original assignment.')+
 '<table class="matrix"><thead><tr><th>Key ↓</th>'+choices.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>';
 for(let i=0;i<4;i++){
  h+='<tr><th>'+choices[i]+'</th>';
  const total=m[i].reduce((a,b)=>a+b);
  for(let j=0;j<4;j++){
   const t=m[i][j];
   h+='<td style="background:color-mix(in srgb,'+hue(i===j?'b':'c')+' '+(4+56*t/total)+'%,transparent)">'+2*t+'</td>'
  }
  h+='</tr>'
 }
 const conf=d.conf,den=2*m[3].reduce((a,b)=>a+b);
 $('view').innerHTML=h+'</tbody></table>'+el('legend',key('b','Correct')+key('c','Other answer'))+
 el('pair',stat('b',(2*m[3][3])+' / '+den,'correct “neither”')+stat('a',pct(conf.unknown_recall),'new events detected')+stat('c',pct(conf.unknown_false_alarm),'familiar events called new'))+
 note('The last two rates use individual event labels. Each scene has two events after the pause. The model can report a new event while also naming a familiar one.')+
 sep()+spread('<strong>Can similarity flag an unfamiliar call?</strong>',small('Exploratory · 50% neutral'))+
 note('Compare a new event with a familiar one. How often does the new one look less familiar? Ties count half.')+
 ['paired','song_bag','song_dense'].map(k=>spread('<span>'+({paired:'Astra’s two X votes',song_bag:'Letter counts',song_dense:'SongMAE vectors'})[k]+'</span>','<b>'+pct(d.scores[k].auc)+'</b>')).join('')+
 el('summary',spread(small('Both calls after the pause are unfamiliar.'),btn('see',clips.length?'Hear an example →':'See an example →')));
 $('subset').onchange=e=>{subset=e.target.value;after()};
 $('see').onclick=()=>goScene(subset==='new'?0:5)
}
function stop(){
 if(sound){sound.pause();sound.onended=null;sound=null}
 playing=-1;
 document.querySelectorAll('.playing').forEach(b=>{b.classList.remove('playing');b.textContent='▶ '+b.dataset.text});
 document.querySelectorAll('.lit').forEach(x=>x.classList.remove('lit'));
 if($('meter'))$('meter').style.width='0%';
 $('err').textContent=''
}
function play(n){
 if(playing===n){stop();return}
 stop();playing=n;
 const b=document.querySelector('[data-audio="'+n+'"]'),rec=S.cases[idx];
 b.classList.add('playing');b.textContent='■ '+b.dataset.text;
 const a=sound=new Audio(clips[idx][n]);a.playbackRate=rate;
 function frame(){
  if(a!==sound)return;
  const k=Math.floor(a.currentTime*16000);
  document.querySelectorAll('.lit').forEach(v=>v.classList.remove('lit'));
  if(n===2)$('meter').style.width=Math.min(100,100*a.currentTime/(a.duration||2.4))+'%';
  if(variant!=='shuffle'){
   const which=n<2?n:2+rec.intervals.findIndex(([s,e])=>s<=k&&k<e);
   if(n<2||which>=2){
    const start=which<2?0:rec.intervals[which-2][0];
    const cell=$('strip'+which)?.children[Math.floor((k-start)/800)];
    if(cell)cell.classList.add('lit')
   }
  }
  requestAnimationFrame(frame)
 }
 a.onended=()=>{if(sound===a)stop()};
 a.play().then(frame).catch(()=>{if(sound===a){stop();$('err').textContent='Playback failed. Try opening the local listening file in a browser that supports FLAC.'}})
}
function player(n,label){return clips.length?'<button type="button" class="player" data-audio="'+n+'" data-text="'+label+'" aria-label="Play '+label+'">▶ '+label+'</button>':'<b>'+label+'</b>'}
function scene(){
 stop();
 const r=S.cases[idx],mode=variant==='swap'?'song':variant,codes=r[mode];
 const flip=word=>variant==='swap'?word.replace(/[DM]/g,w=>w==='D'?'M':'D'):word;
 const refs=flip(r.names),ans=flip(r.gold),events=flip(r.truth),p=flip(r.pred[variant][0]),resp=flip(r.pred[variant][1]);
 const keys=[...new Set(codes.join(''))].sort(),cls=c=>['a','b','c','d'][keys.indexOf(c)];
 function strip(s,j){
  return '<div class="strip" id="strip'+j+'" style="--n:'+s.length+'" aria-label="'+s+'">'+[...s].map(v=>'<span style="--t:'+hue(cls(v))+'">'+v+'</span>').join('')+'</div>'
 }
 const all=Object.fromEntries(S.cases.slice(0,limit).map((q,j)=>[j,'Scene '+q.id]));
 let h=el('views',el('navset',btn('prev','‹','smallbtn')+select('index','Scene',all,idx)+btn('next','›','smallbtn'))+
    select('variant','Representation',{song:'SongMAE',swap:'Swap names',shuffle:'Shuffle time',mel:'Log-mel'},variant));
 h+=spread('<strong>'+(r.src==='crow'?'Carrion crow':'Giant otter')+' · '+panels[r.panel]+'</strong>',small(clips.length===16?'First 16 of 96 scenes':'96 scenes'));
 h+=note('The named examples are above the four events. Each letter spans 50 ms. '+(variant==='shuffle'?'Letter order is shuffled. The audio retains the original timing.':'Colors identify the letters in this scene only.'));
 h+=el('refrow',[0,1].map(j=>el('ref',player(j,names[refs[j]])+strip(codes[j],j))).join(''));
 h+=el('control',player(2,'Scene')+cap('Each named type occurs once before the pause. Any call can follow.')+(clips.length?btn('rate',rate===1?'1×':'0.65×'):''));
 const labels=['1','2','3','4'];
 h+=el('timeline',codes.slice(2).map((s,j)=>'<div class="event" style="flex:'+s.length+'">'+small(labels[j])+strip(s,j+2)+'</div>').join(''));
 if(clips.length)h+='<div class="signal"><i id="meter"></i></div>';
 if(!reveal){
  h+=el('inputspace','<strong>Which came first?</strong>'+btn('dax','Dax')+btn('mip','Mip')+btn('show','Reveal'));
  h+=note('Try the letters first. Astra received no audio. Switching the names keeps the same two reference sounds in place.')
 }else{
  const txt=guess?(guess===ans[0]?'Correct. ':'Your pick was '+names[guess]+'. '):'';
  h+=el('summary',spread('<strong>'+txt+names[ans[0]]+' came first.</strong>',btn('hide','Hide answers')));
  let tab='<table class="matrix qa"><thead><tr><th>Question</th><th>Astra</th><th>Key</th></tr></thead><tbody>';
  for(let i=0;i<4;i++){
   tab+='<tr><td>'+Object.values(questions)[i]+'</td><td class="'+(ans[i]===resp[i]?'good':'bad')+'">'+nameOf(resp[i],i)+'</td><td>'+nameOf(ans[i],i)+'</td></tr>'
  }
  const seq=v=>v.slice(0,2)+' | '+v.slice(2);
  tab+='<tr><td>Event labels</td><td class="'+(events===p?'good':'bad')+'">'+seq(p)+'</td><td>'+seq(events)+'</td></tr></tbody></table>';
  h+=tab+note('D = Dax, M = Mip, X = unfamiliar. The vertical bar marks the pause.');
  h+=cap(names[refs[0]]+' is '+esc(r.ref[0])+'. '+names[refs[1]]+' is '+esc(r.ref[1])+'.');
  h+=cap('Event types in order · '+r.actual.map(esc).join(' / '));
 }
 if(clips.length===16)h+=note('These are the first 16 scenes in randomized prompt order. Scores use all 96.');
 h+='<details><summary>Source recordings and processing</summary>'+el('detail','BEANS-Next test excerpts · '+(r.src==='crow'?'carrion-crow':'giant-otters')+' · '+esc(r.license))+
    r.files.map((name,j)=>el('detail',esc(j<2?names[refs[j]]:'Event '+(j-1))+' · '+esc(name))).join('')+
    el('detail','Background · <a href="'+esc(r.bg[1])+'" target="_blank" rel="noreferrer">'+esc(r.bg[0])+'</a> · '+esc(r.bg[2]))+
    el('detail','Clips were cropped, level matched and mixed locally. An event may be stretched to 600 ms. The first pause lasts 100 ms, the middle one 400 ms and the last 100 ms.')+'</details>';
 $('view').innerHTML=h;
 function move(i){idx=(i+limit)%limit;guess=null;reveal=false;scene()}
 $('prev').setAttribute('aria-label','Previous scene');$('next').setAttribute('aria-label','Next scene');
 $('prev').onclick=()=>move(idx-1);$('next').onclick=()=>move(idx+1);
 $('index').onchange=e=>move(Number(e.target.value));
 $('variant').onchange=e=>{variant=e.target.value;guess=null;scene()};
 if($('rate'))$('rate').onclick=()=>{rate=rate===1?.65:1;if(sound)sound.playbackRate=rate;$('rate').textContent=rate===1?'1×':'0.65×'};
 document.querySelectorAll('.player').forEach(b=>b.onclick=()=>play(+b.dataset.audio));
 if(!reveal){
  for(const [id,value] of [['dax','D'],['mip','M'],['show',null]])$(id).onclick=()=>{guess=value;reveal=true;scene()}
 }else $('hide').onclick=()=>{guess=null;reveal=false;scene()}
}
function choose(i){
 stop();tab=i;
 [...$('tabs').children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 [results,comparisonPanel,after,scene][i]()
}
['Results','First sound','After the pause',clips.length?'Listen':'Scenes'].forEach((name,i)=>{
 const b=document.createElement('button');b.textContent=name;b.onclick=()=>choose(i);b.dataset.tab=i;$('tabs').appendChild(b)
});
if(clips.length===96)$('app').classList.add('local');
choose(clips.length===96?3:0);
</script></body></html>
