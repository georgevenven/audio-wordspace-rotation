(()=>{
'use strict'
const $=id=>document.getElementById(id)
const {clips,modes}=JSON.parse($('records').textContent)
const songs=Object.keys(clips), audio=$('audio')
const presets={
 compareFree:['full','bare'],
 compareOrder:['song_groups/swapped','song_groups/restored'],
 compareGrouping:['song_groups/mean','energy_astra']
}
for(const [name,options] of Object.entries(presets)){
 $(name).hidden=!options.every(k=>modes[k])
 $(name).onclick=()=>{
    $('first').value=options[0]
    $('second').value=options[1]
    refresh()
 }
}
const option=(text,value)=>new Option(text,value)
const number=x=>x.toFixed(3)
const label=i=>i>=26 ? label(Math.floor(i/26)-1)+label(i%26) : String.fromCharCode(65+i)
const dark=matchMedia('(prefers-color-scheme:dark)')
let clip,image,attn,zoom=false,start=0,span=5000,current=0,frameId,active=false
const mono=['#102232','#142d40','#173b50','#1a4b60','#205b6e','#256d79','#348087','#499394','#68a5a1','#89b7a9','#adccb0','#d3d9a1','#f0e18f','#ffda6d','#ffc75f','#ffeaba']
const colors=['#00786e','#8b4eae','#ad5610','#165fa5','#b73665','#617127','#554db9','#9a472c','#2b6a7d','#7a3969','#635428','#3d575d']
const decode=s=>Uint8Array.from(atob(s),t=>t.charCodeAt(0))
const time=t=>(t/1000).toFixed(3)+' s'
for(const id of songs)$('song').add(option(id+' · '+clips[id].species+' · '+clips[id].bird,id))
for(const name of ['first','second']){
 const groups={}
 for(const [value,[section,title]] of Object.entries(modes)){
   if(!groups[section]){
      const g=document.createElement('optgroup')
      g.label=section
      $(name).append(g)
      groups[section]=g
   }
   groups[section].append(option(title,value))
 }
 $(name).onchange=refresh
}
$('first').value='full'
$('second').value='bare'
function pixels(data){
 const canvas=document.createElement('canvas')
 canvas.width=1000
 canvas.height=64
 const ctx=canvas.getContext('2d')
 const ink=mono.map(v=>[1,3,5].map(i=>parseInt(v.slice(i,i+2),16)).concat(255))
 const buffer=ctx.createImageData(1000,64)
 data.forEach((n,i)=>{
    buffer.data.set(ink[n>>4],i*8)
    buffer.data.set(ink[n&15],i*8+4)
 })
 ctx.putImageData(buffer,0,0)
 return canvas
}
function surface(id){
 const el=$(id), w=el.clientWidth, h=el.clientHeight
 const r=window.devicePixelRatio||1
 if(el.width!==Math.round(w*r)||el.height!==Math.round(h*r)){
    el.width=Math.round(w*r)
    el.height=Math.round(h*r)
 }
 const g=el.getContext('2d')
 g.setTransform(r,0,0,r,0,0)
 g.clearRect(0,0,w,h)
 return {w,h,g,x:t=>w*(t-start)/span}
}
function cursor(plot,spec=false){
 const {g,x,h}=plot
 const p=x(current)
 if(spec){
   g.fillStyle='rgba(11,14,22,.84)'
   g.fillRect(p-2,0,4,h)
 }
 g.fillStyle=spec?'#fff5d1':dark.matches?'#ffcb86':'#0e2030'
 g.fillRect(p-.85,0,1.7,h)
}
function axis(){
 const plot=surface('axis'), {w,g,x}=plot
 const step=zoom ? (w<560?500:250):(w<560?1000:500)
 g.fillStyle=dark.matches?'#bdd4da':'#536971'
 g.font='12px system-ui'
 for(let t=Math.ceil(start/step)*step;t<=start+span+.0001;t+=step){
   g.textAlign=x(t)<20?'left':x(t)>w-20?'right':'center'
   g.fillText((t/1000)+'s',x(t),13)
 }
 g.fillStyle=dark.matches?'#78e0ca':'#006e64'
 for(const anchor of clip.anchors){
   const p=x(anchor*5+2.5)
   g.beginPath()
   g.moveTo(p-3.5,21)
   g.lineTo(p+3.5,21)
   g.lineTo(p,28)
   g.fill()
 }
}
function spectrum(){
 const plot=surface('spectrum')
 const {g,w,h}=plot
 g.imageSmoothingEnabled=false
 g.drawImage(image,start/5,0,span/5,64,0,0,w,h)
 cursor(plot,true)
}
function readRow(blocks,t){
 const row=blocks.find(([a,b])=>t>=a&&t<b)
 return row?label(row[2])+' · '+time(row[0])+' – '+time(row[1])+' · '+Math.round(row[1]-row[0])+' ms':
 'No mark at '+time(t)
}
function paint(id,record,description){
 const plot=surface(id)
 const {g,h,w,x}=plot
 g.fillStyle=dark.matches?'#23323b':'#e9eff1'
 g.fillRect(0,1,w,h-6)
 g.font='500 12px system-ui'
 g.textAlign='center'
 g.textBaseline='middle'
 for(const [a,b,group,type,hit] of record.rows){
   if(a>=start+span||b<=start)continue
   const left=Math.max(0,x(a)),right=Math.min(w,x(b))
   const width=right-left
   g.fillStyle=type<0?'#646e7a':colors[type%colors.length]
   g.fillRect(left,1,Math.max(1,width-1),h-6)
   const l=label(group)
   if(width>g.measureText(l).width+5){
     g.fillStyle='#ffffff'
     g.fillText(l,(left+right)/2,h/2-1)
   }
   if(!hit){
     g.fillStyle=dark.matches?'#efb48d':'#b73c12'
     g.fillRect(left,h-3,Math.max(1,width-1),3)
   }
 }
 cursor(plot)
 const t=current===5000?4999:current
 const index=record.rows.findIndex(v=>t>=v[0]&&t<v[1])
 let extra=''
 if(record.permutation&&index>=0){
    const reordered=description==='secondRead'?$('second').value:$('first').value
    const position=reordered.endsWith('restored')?record.permutation.indexOf(index):index
    extra=' · reply row '+(position+1)+' → sound '+(record.permutation[position]+1)
 }
 $(description).textContent=readRow(record.rows,t)+extra
}
function attention(){
 if(!attn)return
 const plot=surface('focus')
 const {g,x,w,h}=plot
 const bin=Math.min(249,Math.floor(current/20))
 const peak=clip.attention.best[bin]
 $('edge').textContent=peak<0?'Waiting for earlier sound':'Peak at '+time(peak*20)+' – '+time((peak+1)*20)
 const step=w*20/span
 g.fillStyle=dark.matches?'#24383b':'#f0eff6'
 g.fillRect(0,1,w,h-3)
 for(let i=0;i<=bin-10;i++){
   const height=attn[bin*250+i]*(h-6)/255
   const pos=x(i*20)
   if(pos+step<0||pos>w)continue
   g.fillStyle=i===peak?(dark.matches?'#ffb083':'#ac3c08'):(dark.matches?'#9b95e5':'#7465bf')
   g.fillRect(pos,h-3-height,Math.max(1,step-.5),height)
 }
 cursor(plot)
}
function view(t){
 if(!clip)return
 current=Math.min(5000,Math.max(t,0))
 span=zoom?1250:5000
 if(!zoom||current<start||current>start+span||current>=start+span*.97&&active)
   start=zoom?Math.max(0,Math.min(5000-span,current-200)):0
 $('cursor').textContent=time(current)+' · frame '+Math.min(999,Math.floor(current/5))
 axis()
 spectrum()
 paint('truth',clip.ref,'truthRead')
 paint('one',clip.tracks[$('first').value],'firstRead')
 paint('two',clip.tracks[$('second').value],'secondRead')
 attention()
}
function summary(side){
 const code=$(side).value
 const track=clip.tracks[code]
 $(side+'Stats').textContent=track.hits+' joint hits · '+track.rows.length+' marks · '+track.types+' types · F1 '+number(track.joint)
 const host=$(side+'Reply')
 host.replaceChildren()
 if(track.answer===undefined)return
 const block=document.createElement('details'),s=document.createElement('summary')
 s.textContent='Read reply · '+modes[code][1]
 const errors=document.createElement('p'), raw=document.createElement('pre')
 errors.className='fine'
 errors.textContent=track.bad+' format issues'+(code.endsWith('/restored')?' · letter order restored for display':code==='other'?' · response from another clip':code==='unroll'?' · original delayed time stamps':'')
 raw.textContent=track.answer
 block.append(s,errors,raw)
 host.append(block)
}
function comparisons(){
 const a=$('first').value,b=$('second').value
 $('groupStats').textContent='Mean over twelve clips, first '+number(modes[a][2])+' and second '+number(modes[b][2])+'.'
 const table=$('table')
 table.replaceChildren()
 for(const c of songs){
   const line=table.insertRow()
   if(c===$('song').value)line.className='current'
   const button=document.createElement('button')
   button.textContent=c+' · '+clips[c].bird
   button.setAttribute('aria-label','Choose '+button.textContent)
   button.onclick=()=>{
     change(c)
     $('song').focus()
     $('song').scrollIntoView({block:'start'})
   }
   line.insertCell().append(button)
   for(const v of [a,b])line.insertCell().textContent=number(clips[c].tracks[v].joint)
 }
}
function refresh(){
 for(const [name,[x,y]] of Object.entries(presets)){
   const use=$('first').value===x && $('second').value===y
   $(name).setAttribute('aria-pressed',String(use))
   if(name==='compareOrder')$('orderNote').hidden=!use
 }
 $('reference').textContent=clip.ref.count+' notes · '+clip.ref.types+' types'
 summary('first')
 summary('second')
 comparisons()
 view(current)
}
function change(id){
 audio.pause()
 $('song').value=id
 clip=clips[id]
 image=pixels(decode(clip.spec))
 attn=clip.attention?decode(clip.attention.map):null
 $('attention').hidden=!attn
 audio.src='data:audio/ogg;base64,'+clip.audio
 audio.playbackRate=Number($('rate').value)
 current=start=0
 refresh()
}
$('song').onchange=()=>change($('song').value)
$('prev').onclick=()=>change(songs[($('song').selectedIndex+songs.length-1)%songs.length])
$('next').onclick=()=>change(songs[($('song').selectedIndex+1)%songs.length])
$('zoom').onclick=()=>{
 zoom=!zoom
 $('zoom').setAttribute('aria-pressed',String(zoom))
 $('zoom').textContent=zoom?'View all':'Zoom 4×'
 start=zoom?Math.max(0,Math.min(current-480,3750)):0
 view(current)
}
$('rate').onchange=()=>{audio.playbackRate=Number($('rate').value)}
for(const el of document.querySelectorAll('canvas')){
 el.onclick=e=>{
   const rect=el.getBoundingClientRect()
   const t=start+span*(e.clientX-rect.left)/rect.width
   audio.currentTime=t/1000
   view(t)
 }
}
function follow(){
 if(!active)return
 view(audio.currentTime*1000)
 frameId=requestAnimationFrame(follow)
}
audio.onplay=()=>{
 active=true
 cancelAnimationFrame(frameId)
 follow()
}
audio.onpause=()=>{
 active=false
 cancelAnimationFrame(frameId)
 view(1000*audio.currentTime)
}
audio.onseeked=()=>view(audio.currentTime*1000)
window.addEventListener('resize',()=>view(current))
dark.addEventListener('change',()=>view(current))
change(songs[0])
})()
