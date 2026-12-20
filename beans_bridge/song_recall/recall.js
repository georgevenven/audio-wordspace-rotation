(()=>{
'use strict'
const get = id=>document.getElementById(id)
const {songs,modes}=JSON.parse(get('dataset').textContent)
const list=Object.keys(songs)
const names=['Glimmer · corresponding thirds','SongMAE · corresponding thirds','Glimmer · whole syllables',
 'Glimmer · other heads','Glimmer · random orientation','Glimmer · shuffled frames']
const palette=['#0e2332','#122c40','#153649','#184453','#1a535e','#22666b','#2d7876','#3e8b80','#619e8a','#92b78c','#c0cc86','#e2d677','#f7ce61','#ffb454','#ffcf81','#fff3b9']
const colors=['#077f75','#ae5c20','#7556b6','#2769ac','#bb4468','#648335','#1a829b','#b77406','#b13f29','#6459ae','#017452','#b24994','#717f2c','#38628a','#ac6d35','#734084']
const sec=ms=>(ms/1000).toFixed(3)+' s'
const dec=x=>x.toFixed(3)
const word=n=>n<26?String.fromCharCode(65+n):word(Math.floor(n/26)-1)+word(n%26)
const inks=new Map()
function color(name){
  if(!inks.has(name)){
    const swatch=document.createElement('span')
    swatch.style.color='var(--'+name+')'
    swatch.hidden=true
    document.body.append(swatch)
    inks.set(name,getComputedStyle(swatch).color)
    swatch.remove()
  }
  return inks.get(name)
}
const text=(name,value)=>get(name).textContent=value
const put=(name,options,value)=>{
  const node=get(name)
  node.replaceChildren(...options.map(([v,s])=>new Option(s,v)))
  if(options.some(([v])=>String(v)===String(value)))node.value=value
}
const change=(id,step)=>{
  const node=get(id)
  if(node.options.length){node.selectedIndex=(node.selectedIndex+step+node.options.length)%node.options.length; node.onchange()}
}
const bytes=value=>Uint8Array.from(atob(value),x=>x.charCodeAt(0))
const buf=document.createElement('canvas')
buf.width=1000;buf.height=64
const bg=buf.getContext('2d')
let active='look', song, selected, picked, matching, track, audio, playing=[], gesture=0, frameId=0, readyPromise
let from=0,activeAudio=false,loaded=false,mode=0
const here=()=>get('clip').value
const delay=200
function time(ms,visible=true){
  const x=Math.min(5000,Math.max(0,ms))
  text('elapsed',sec(x))
  get('scrub').value=x
  get('timebar').style.left='calc('+x/50+'% - 1px)'
  get('timebar').style.display=visible?'block':'none'
}
function stop(){
  ++gesture
  for(const node of playing){
    node.onended=null
    try{node.stop();node.disconnect()}catch{}
  }
  playing=[];activeAudio=false
  cancelAnimationFrame(frameId)
  text('play','▶ Full song')
}
async function play(intervals,whole=false){
  stop()
  const id=gesture
  text('playState','')
  if(whole&&from>=4995)from=0
  try{
    if(!audio)audio=new AudioContext()
    if(audio.state!=='running')await audio.resume()
    if(id!==gesture)return
    if(!readyPromise)readyPromise=audio.decodeAudioData(bytes(song.sound).buffer)
    const decoded=await readyPromise
    if(id!==gesture)return
    const rate=Number(get('speed').value)
    let start=audio.currentTime+.025
    const stages=[]
    for(const part of intervals){
      const a=Math.max(0,part[0]-(whole?0:14)),b=Math.min(5000,part[1]+(whole?0:14))
      if(b-a<=0)continue
      const dur=(b-a)/1000/rate
      const src=audio.createBufferSource(),gain=audio.createGain()
      src.buffer=decoded
      src.playbackRate.value=rate
      const fade=Math.min(dur/3,.004)
      gain.gain.setValueAtTime(0,start)
      gain.gain.linearRampToValueAtTime(1,start+fade)
      gain.gain.setValueAtTime(1,start+dur-fade)
      gain.gain.linearRampToValueAtTime(0,start+dur)
      src.connect(gain).connect(audio.destination)
      src.start(start,a/1000,(b-a)/1000)
      playing.push(src)
      stages.push({start,a,b,end:start+dur})
      start+=dur+delay/1000
    }
    if(!playing.length)return
    activeAudio=true
    text('play','■ Stop')
    playing.at(-1).onended=()=>{
      if(id!==gesture)return
      from=0
      stop();time(0,false)
    }
    const update=()=>{
      if(id!==gesture)return
      const now=audio.currentTime
      const s=stages.find(z=>now>=z.start&&now<z.end)
      if(s)time(s.a+(now-s.start)*1000*rate)
      frameId=requestAnimationFrame(update)
    }
    update()
  }catch(e){if(id===gesture){stop();readyPromise=null;text('playState','Audio could not be decoded. Open in a browser with Opus support. '+e.message)}}
}
function prepareImage(){
  const data=bytes(song.display)
  const pixels=bg.createImageData(1000,64)
  const rgb=palette.map(s=>[1,3,5].map(k=>parseInt(s.slice(k,k+2),16)))
  for(let j=0;j<64000;j++){
    const v=j%2?data[j>>1]&15:data[j>>1]>>4
    pixels.data.set([...rgb[v],255],j*4)
  }
  bg.putImageData(pixels,0,0)
}
function canvas(name){
  const node=get(name)
  const r=node.getBoundingClientRect()
  const w=r.width,h=r.height
  const d=Math.max(1,window.devicePixelRatio||1)
  node.width=Math.round(w*d);node.height=Math.round(h*d)
  const ctx=node.getContext('2d')
  ctx.scale(d,d);ctx.textBaseline='middle';ctx.font='600 12px system-ui'
  return {ctx,w,h}
}
function spec(name,left,right,marks){
  const {ctx,w,h}=canvas(name)
  if(!w)return
  const sx=ms=>w*(ms-left)/(right-left)
  ctx.drawImage(buf,left/5,0,(right-left)/5,64,0,0,w,h)
  for(const [t,role] of marks){
    if(!t)continue
    let a=sx(t[0]),b=sx(t[1])
    const shade=role==='earlier'?'#87f4c5':'#c0d9ff'
    ctx.fillStyle=shade+'20';ctx.fillRect(a,0,b-a,h)
    ctx.fillStyle=shade
    ctx.fillRect(a,0,1.4,h);ctx.fillRect(b-1.4,0,1.4,h)
    ctx.fillRect(a,0,b-a,4)
    if(name==='trace'){
      const title=role==='earlier'?'Earlier':'Later',bw=ctx.measureText(title).width+14
      const x=Math.max(2,Math.min(w-bw-2,(a+b-bw)/2))
      const y=role==='earlier'?6:h-28
      ctx.fillRect(x,y,bw,22)
      ctx.textAlign='center';ctx.fillStyle='#0f232b';ctx.fillText(title,x+bw/2,y+11)
    }
  }
}
function detail(id,s,role,width){
  const origin=Math.max(0,Math.min(5000-width,(s[0]+s[1]-width)/2))
  spec(id,origin,origin+width,[[s,role]])
}
function marks(id,rows,isRef){
  const {ctx,w,h}=canvas(id)
  ctx.fillStyle=color('surface');ctx.fillRect(0,0,w,h-6)
  ctx.textAlign='center'
  for(const r of rows){
    const [a,b,t]=r
    const x=w*a/5000,d=Math.max(.6,w*(b-a)/5000-.8)
    const type=isRef?t:r[3]
    ctx.fillStyle=type>=0?colors[type%colors.length]:color('quiet')
    ctx.fillRect(x,0,d,h-6)
    if(!isRef&&r[4]){ctx.fillStyle=color('green');ctx.fillRect(x,h-4,d,3)}
    const label=isRef?word(type):t
    if(ctx.measureText(label).width+4<d){
      ctx.fillStyle='#fff';ctx.fillText(label,x+d/2,(h-6)/2)
    }
  }
}
function drawScores(){
  const {ctx,w,h}=canvas('rank')
  const scores=selected.scores[mode],width=w/scores.length
  const min=Math.min(0,...scores),max=Math.max(...scores)
  const isBest=(j)=>j===picked
  const same=(j)=>song.times[j][2]===song.times[selected.i][2]
  const baseline=h-24
  ctx.fillStyle=color('line');ctx.fillRect(0,baseline,w,1)
  ctx.textAlign='center'
  scores.forEach((v,j)=>{
    const x=(j+.5)*width
    const height=4+(baseline-20)*(v-min)/Math.max(1e-18,max-min)
    const bw=Math.max(1.8,Math.min(44,width*.78))
    ctx.fillStyle=color(isBest(j)?(same(j)?'green':'rust'):'quiet')
    ctx.fillRect(x-bw/2,baseline-height,bw,height)
    if(same(j)){
      ctx.fillStyle=color('green')
      ctx.beginPath();ctx.arc(x,baseline-height-6,Math.min(3.5,width*.38),0,2*Math.PI);ctx.fill()
    }
    if(width>=29 || isBest(j)){
      ctx.fillStyle=color('ink')
      ctx.fillText(String(j+1),Math.max(9,Math.min(w-9,x)),baseline+13)
    }
  })
  get('rank').setAttribute('aria-label','Scores for '+scores.length+' earlier syllables. Highest score at number '+(picked+1)+'. Correct type at '+scores.map((_,i)=>i).filter(same).map(v=>v+1).join(', ')+'.')
}
function paint(){
  if(!loaded||!song)return
  if(active==='look'&&selected){
    const t=song.times[selected.i],u=song.times[picked]
    spec('trace',0,5000,[[u,'earlier'],[t,'later']])
    const width=Math.min(5000,Math.max(170,t[1]-t[0]+70,u[1]-u[0]+70))
    detail('early',u,'earlier',width);detail('late',t,'later',width);drawScores()
  }else{
    spec('trace',0,5000,[])
    if(active==='read'){
      marks('human',song.truth,true);marks('estimate',track.bars,false)
    }
  }
  get('trace').setAttribute('aria-label','Mel spectrogram of '+song.species+' '+here()+(active==='look'&&selected?' showing earlier sound '+(picked+1)+' and target '+(selected.i+1):''))
}
function reset(){
  stop();from=0;time(0,false);text('playState','')
}
function totals(){
  const use=Object.values(songs).filter(x=>x.phase===song.phase&&x.species===song.species)
  const eligible=use.flatMap(x=>x.ranks.filter(r=>get('subset').value==='all'||!r.adjacent).map(r=>Number(x.times[r.choices[mode]][2]===x.times[r.i][2])))
  const right=eligible.reduce((t,j)=>t+j,0)
  const tag=get('subset').value==='hard'?' with a different preceding type':''
  text('summary',eligible.length?`${song.species} · ${right} of ${eligible.length} eligible queries${tag} found the correct type across ${use.length} recordings.`:'No examples in this subset. Select all eligible syllables.')
}
function showMatch(){
  reset()
  mode=Number(get('score').value)
  selected=song.ranks.find(r=>r.i===parseInt(get('note').value))
  get('empty').hidden=!!selected;get('withMatches').hidden=!selected
  totals()
  if(!selected){paint();return}
  picked=selected.choices[mode]
  const i=selected.i
  const left=song.times[picked],right=song.times[i]
  const same=left[2]===right[2]
  matching=song.times.slice(0,i).map((r,k)=>[r,k]).filter(([r])=>r[2]===right[2]).at(-1)[1]
  const v=selected.scores[mode][picked]
  text('validity',(same?'Same type. ':'Different types. ')+'Sound '+(i+1)+' is type '+word(right[2])+'. The top earlier match is sound '+(picked+1)+', type '+word(left[2])+'.')
  get('validity').dataset.right=String(same)
  for(const [id,t] of [['firstInfo',left],['secondInfo',right]])text(id,sec(t[0])+' · '+Math.round(t[1]-t[0])+' ms')
  text('earlierId','Type '+word(left[2])+' · no. '+(picked+1))
  text('laterId','Type '+word(right[2])+' · no. '+(i+1))
  get('truthPair').hidden=same
  text('compareNote','Same time scale · Each sound includes a 14 ms margin')
  const label=mode===1?'Mean cosine '+v.toFixed(3):'Mean attention '+(v*100).toPrecision(3)+'%'
  text('numbers','Candidates 1–'+i+' · Dots mark true matches · '+label)
  paint()
}
function targetOptions(automatic=false){
  const hard=song.ranks.filter(r=>!r.adjacent)
  const panel=get('subset')
  if(automatic)panel.value=hard.length?'hard':'all'
  panel.options[0].disabled=!hard.length
  const choices=panel.value==='hard'?hard:song.ranks
  const old=automatic?null:get('note').value
  put('note',choices.map(r=>[r.i,'No. '+(r.i+1)+' · '+sec(song.times[r.i][0])+' · '+word(song.times[r.i][2])]),old)
  get('prevNote').disabled=get('nextNote').disabled=choices.length<=1
  showMatch()
}
function annotation(){
  reset()
  const key=get('algorithm').value
  track=song.tracks[key]
  text('humanCount',song.truth.length+' syllables')
  text('systemName',modes[key])
  text('proposals',track.bars.length===track.n?track.n+' events':track.bars.length+' of '+track.n+' assigned')
  text('scoreline','Joint F1 '+dec(track.f1)+' · '+track.timed+' time matches · '+track.correct+' with matching type')
  const shuffled=['primary','printed'].includes(key)
  get('orderSwitch').hidden=false
  text('orderSwitch',key==='primary'?'Show in list order':key==='printed'?'Put letters back with the sounds':'Trace shuffled letters')
  text('orderNote',shuffled?'Same Glimmer answer · '+(key==='primary'?'restored to recording order':'printed order'):'')
  get('raw').hidden=track.answer===undefined
  if(track.answer!==undefined){
    text('transcript',track.answer)
    text('rawTitle','Complete answer · '+track.bad+' format issues'+(track.stopped?'':' · truncated'))
  }
  paint()
}
function chooseView(tab){
  active=tab
  for(const id of ['read','look'])get(id).setAttribute('aria-pressed',String(id===tab))
  get('annotation').hidden=tab==='look';get('recall').hidden=tab==='read'
  if(tab==='look')showMatch()
  else annotation()
}
function chooseClip(){
  reset()
  readyPromise=null
  song=songs[here()]
  text('recordInfo',here()+' · '+song.bird+' · '+song.phase+' recording')
  text('referenceInfo',song.truth.length+' human syllables · '+song.ranks.length+' eligible queries'+(song.excluded?' · '+song.excluded+' overlapping units excluded from retrieval':''))
  prepareImage()
  put('score',names.slice(0,song.phase==='development'?4:6).map((v,i)=>[i,v]),get('score').value)
  put('algorithm',Object.keys(modes).filter(k=>k in song.tracks).map(k=>[k,modes[k]]),get('algorithm').value)
  loaded=true
  targetOptions(true)
  if(active==='read')annotation()
}
function selectList(){
  const options=list.filter(c=>songs[c].phase===get('phase').value&&songs[c].species===get('species').value)
  const first=options.find(c=>songs[c].ranks.some(r=>!r.adjacent))||options.find(c=>songs[c].ranks.length)||options[0]
  put('clip',options.map(c=>[c,c+' · '+songs[c].bird]),first)
  chooseClip()
}
put('phase',[...new Set(list.map(k=>songs[k].phase))].map(m=>[m,m==='development'?'12 original songs':'90 new songs']))
put('species',['Zebra finch','Bengalese finch','Canary'].map(t=>[t,t]))
for(const id of ['look','read'])get(id).onclick=()=>chooseView(id)
get('phase').onchange=selectList
get('species').onchange=selectList
get('clip').onchange=chooseClip
get('subset').onchange=()=>targetOptions(false)
get('score').onchange=get('note').onchange=showMatch
get('algorithm').onchange=annotation
get('orderSwitch').onclick=()=>{
 get('algorithm').value=get('algorithm').value==='primary'?'printed':'primary'
 annotation()
}
for(const [f,id] of [['Clip','clip'],['Note','note']]){
  get('next'+f).onclick=()=>change(id,1)
  get('prev'+f).onclick=()=>change(id,-1)
}
get('hearFirst').onclick=()=>play([song.times[picked]])
get('hearLast').onclick=()=>play([song.times[selected.i]])
get('hearBoth').onclick=()=>play([song.times[picked],song.times[selected.i]])
get('truthPair').onclick=()=>play([song.times[matching],song.times[selected.i]])
get('play').onclick=()=>{
  if(activeAudio){stop();from=0;time(0,false)}
  else{if(from>=4995)from=0;play([[from,5000]],true)}
}
get('scrub').oninput=e=>{stop();from=Number(e.target.value);time(from);text('play',from?'▶ Play here':'▶ Full song')}
get('speed').onchange=()=>{stop();time(from,!!from)}
for(const id of ['human','estimate','trace','rank'])get(id).onclick=e=>{
  const r=e.currentTarget.getBoundingClientRect()
  const f=(e.clientX-r.left)/r.width
  if(id==='trace'){
    from=Math.round(Math.min(4995,5000*f)/5)*5;stop();time(from);text('play','▶ Play here')
  }else if(id==='rank'&&selected){
    const j=Math.min(selected.i-1,Math.max(0,Math.floor(f*selected.i)))
    play([song.times[j],song.times[selected.i]])
  }else{
    const a=(id==='human'?song.truth:track.bars).find(t=>t[0]<=5000*f&&t[1]>5000*f)
    if(a)play([a])
  }
}
const delayed=()=>requestAnimationFrame(paint)
window.addEventListener('resize',delayed)
matchMedia('(prefers-color-scheme:dark)').addEventListener('change',()=>{inks.clear();delayed()})
selectList()
})()
