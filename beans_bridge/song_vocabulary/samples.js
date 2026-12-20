'use strict';
const byId = id => document.getElementById(id);
const data = JSON.parse(byId('dataset').textContent);
const species = {Z:'Zebra finch',B:'Bengalese finch',C:'Canary'};
const mode = matchMedia('(prefers-color-scheme: dark)');
const chart = byId('trace'), ribbon = byId('ribbon');
const rgbProbe = document.createElement('span');
rgbProbe.hidden = true;
document.body.appendChild(rgbProbe);
const canvas = document.createElement('canvas');
const mel = document.createElement('canvas');
const measure = document.createElement('canvas');
measure.width=1; measure.height=1;
const pixel = measure.getContext('2d',{willReadFrequently:true});
const visual = {index:6, left:30, tick:0, px:1, span:1, partner:-1};
let song, stamp, codes, spectrum, raster, palette, playing=null, clock=null, decoded=null, serial=0;
let animation=0, sources=[];

function color(name) {
  rgbProbe.style.color='var(--'+name+')';
  return getComputedStyle(rgbProbe).color;
}
function rgb(name) {
  pixel.fillStyle=color(name);
  pixel.fillRect(0,0,1,1);
  return pixel.getImageData(0,0,1,1).data;
}
function bytes(source) {
  const s=atob(source), b=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++) b[i]=s.charCodeAt(i);
  return b;
}
function markTime(i) {return (i*.005).toFixed(3)+' s'}
function nameAt(id) {return data.bank[id] || '#'+id}
function value(number) {return (number/10000).toFixed(3)}
function bounded(i) {return Math.max(0,Math.min(999,i))}
function text(id, str) {byId(id).textContent=str}
function chooseFirst() {
  for(const part of [false,true]) {
    const rows=Object.values(data.songs).filter(s=>s.pilot===part);
    if(!rows.length) continue;
    const g=document.createElement('optgroup');
    g.label=part?'Development · 12 recordings':'Validation · 90 recordings';
    for(const v of rows) {
      g.append(new Option(v.c+' · '+species[v.c[0]],v.c));
    }
    byId('clips').append(g);
  }
  byId('clips').value='Z1';
}
function loadSong(key) {
  stop();
  decoded=null;
  song=data.songs[key];
  stamp=song.c;
  codes={};
  for(const field of ['chosen','other','cosine','baseline','residual','partner','similarity']) {
    const Type=(field==='chosen'||field==='other')?Uint32Array:Int16Array;
    codes[field]=new Type(bytes(song[field]).buffer);
    if(codes[field].length!==1000) throw Error('Invalid number of frames');
  }
  spectrum=bytes(song.mel);
  const menu=byId('anchors');
  menu.replaceChildren(new Option('Select one of 24 words',''));
  song.anchors.forEach((pos,j)=>menu.append(new Option(data.names[j]+' · '+markTime(pos),String(pos))));
  text('bank',song.names.toLocaleString('en-US')+' / 1,000');
  text('randombank',song.random_names.toLocaleString('en-US')+' / 1,000 in random orientation');
  text('foot',(song.pilot?'Development':'Validation')+' recording '+song.c+' · '+species[key[0]]+
    ' · Coordinates and display audio stored locally.'+(song.padded?' The short final audio gap is zero-padded.':''));
  text('fulltext',Array.from(codes.chosen,nameAt).join(' '));
  text('error','');
  buildFigure();
  selectFrame(key==='Z1'?6:song.anchors[0]);
}
function drawSpectrum() {
  const low=rgb('surface'), high=rgb('ink');
  const colors=Array.from({length:16},(_,i)=> {
    const p=(i/15)**1.65;
    return [0,1,2].map(t=>Math.round((1-p)*low[t]+p*high[t]));
  });
  mel.width=1000; mel.height=64;
  const ctx=mel.getContext('2d'), img=ctx.createImageData(1000,64);
  for(let p=0;p<64000;p++) {
    const code=spectrum[p>>1];
    const col=colors[p%2===0?code>>4:code&15];
    img.data[p*4]=col[0]; img.data[p*4+1]=col[1]; img.data[p*4+2]=col[2]; img.data[p*4+3]=255;
  }
  ctx.putImageData(img,0,0);
}
function buildFigure() {
  if(!song)return;
  palette={};
  for(const k of ['ink','surface','main','alt','note','edge','secondary'])palette[k]=color(k);
  drawSpectrum();
  const box=chart.getBoundingClientRect();
  const scale=Math.min(3,window.devicePixelRatio||1);
  const w=box.width,h=box.height;
  chart.width=canvas.width=Math.round(scale*w);
  chart.height=canvas.height=Math.round(scale*h);
  const ctx=canvas.getContext('2d');
  ctx.scale(scale,scale);
  const left=29,right=w-12,span=right-left;
  const top=6, height=h-154, base=h-24, lift=63;
  Object.assign(visual,{left,px:scale,span,w,h,top,base,lift});
  const x=i=>left+span*(i+.5)/1000;
  ctx.font='12px system-ui,sans-serif';
  ctx.textAlign='right'; ctx.fillStyle=palette.secondary;
  ctx.drawImage(mel,left,top,span,height);
  ctx.save();ctx.textAlign='center';ctx.translate(13,top+height/2);ctx.rotate(-Math.PI/2);
  ctx.fillText('Mel bins',0,1);ctx.restore();
  ctx.fillStyle=palette.note;
  for(const anchor of song.anchors){
    ctx.beginPath();ctx.moveTo(x(anchor),top+height);ctx.lineTo(x(anchor)+2.7,top+height+6);
    ctx.lineTo(x(anchor)-2.7,top+height+6);ctx.closePath();ctx.fill();
  }
  ctx.textAlign='left';ctx.fillStyle=palette.secondary;
  ctx.fillText(w<440?'Nearest cosine':'Cosine to closest token',left,base-lift-12);
  ctx.textAlign='right';ctx.fillStyle=palette.note;
  ctx.fillText('▲ Anchor',right,base-lift-12);
  for(const y of [0,.5,1]){
    const cy=base-lift*y;
    ctx.strokeStyle=palette.edge;ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(left,cy);ctx.lineTo(right,cy);ctx.stroke();
    ctx.fillStyle=palette.secondary;ctx.fillText(y.toFixed(1),left-5,cy+4);
  }
  ctx.textAlign='center';ctx.fillStyle=palette.secondary;
  for(const i of (w<380?[0,1,2,3,4,5]:[0,.5,1,1.5,2,2.5,3,3.5,4,4.5,5])){
    ctx.fillText(i+(i===5?' s':''),left+span*i/5,base+18);
  }
  for(const [series,tone] of [['cosine','main'],['baseline','alt']]){
    ctx.strokeStyle=palette[tone]; ctx.lineWidth=series==='cosine'?1.25:1.55;
    ctx.setLineDash(series==='cosine'?[]:[4,2.5]);ctx.beginPath();
    codes[series].forEach((v,i)=>ctx.lineTo(x(i),base-lift*v/10000));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  raster=true;
  paint();
}
function paint(head=null) {
  if(!raster)return;
  const ctx=chart.getContext('2d');
  const {left,top,px,span,base,lift,index,partner}=visual;
  const x=i=>left+span*(i+.5)/1000;
  ctx.clearRect(0,0,chart.width,chart.height);
  ctx.drawImage(canvas,0,0);
  ctx.save();ctx.scale(px,px);
  function marker(i,tone,dash,weight,high){
    const cx=x(i);
    ctx.lineWidth=weight;ctx.strokeStyle=palette[tone];ctx.setLineDash(dash);
    ctx.beginPath();ctx.moveTo(cx,top);ctx.lineTo(cx,base-93);
    ctx.moveTo(cx,base-lift);ctx.lineTo(cx,base);ctx.stroke();
    if(high){
      for(const [key,col] of [['cosine','main'],['baseline','alt']]){
        const cy=base-lift*codes[key][i]/10000;
        ctx.fillStyle=palette[col];ctx.beginPath();ctx.arc(cx,cy,3.4,0,2*Math.PI);ctx.fill();
      }
    }
  }
  if(partner>=0)marker(partner,'note',[3.5,2.5],1.7,false);
  marker(index,'main',[],1.7,true);
  if(head!==null)marker(head,'alt',[],2.4,false);
  ctx.restore();
}
function stepCount(){
  const w=ribbon.clientWidth;
  return w<324?3:w<467?5:w<645?7:w<875?9:13;
}
function frameButtons(){
  const count=stepCount(),s=visual.index;
  const first=Math.min(1000-count,Math.max(0,s-Math.floor(count/2)));
  ribbon.style.setProperty('--n',count);
  while(ribbon.childElementCount>count)ribbon.lastElementChild.remove();
  for(let j=0;j<count;j++){
    const i=first+j, name=nameAt(codes.chosen[i]);
    let b=ribbon.children[j];
    if(!b){
      b=document.createElement('button');b.type='button';
      b.append(document.createElement('span'),document.createElement('strong'),document.createElement('span'));
      b.addEventListener('click',()=>{
        stop();selectFrame(Number(b.dataset.index));
        ribbon.querySelector('[aria-pressed=true]').focus({preventScroll:true});
      });
      ribbon.append(b);
    }
    b.setAttribute('aria-pressed',i===s?'true':'false');
    b.dataset.index=i;
    b.children[0].textContent=(song.anchors.includes(i)?'▲ ':'')+i;
    b.children[1].textContent=name;
    b.children[1].className=name.startsWith('#')?'id':'';
    b.children[2].textContent=value(codes.cosine[i]);
    b.setAttribute('aria-label','Frame '+i+', '+name+', cosine '+value(codes.cosine[i]));
  }
}
function selectFrame(frame) {
  const i=bounded(frame), id=codes.chosen[i], name=nameAt(id), other=codes.other[i];
  const p=codes.partner[i];
  visual.index=i;visual.partner=p;
  byId('position').value=String(i);
  byId('position').setAttribute('aria-valuetext',markTime(i)+', nearest token '+name);
  byId('back').disabled=i===0;byId('next').disabled=i===999;
  byId('anchors').value=song.anchors.includes(i)?String(i):'';
  text('time',markTime(i)+' · frame '+i);
  text('word',name+' · '+value(codes.cosine[i]));
  text('control',nameAt(other)+' · '+value(codes.baseline[i]));
  text('win','Token '+id.toLocaleString('en-US'));
  text('loss',data.bank[other]?'Token '+other.toLocaleString('en-US'):'Outside the 24 words');
  text('outside',(codes.residual[i]/100).toFixed(1)+'%');
  byId('both').disabled=byId('meet').disabled=p<0;
  const contrast=byId('contrast');
  contrast.replaceChildren();
  if(p<0) contrast.textContent='No other frame in this recording has this nearest token.';
  else{
    const selected=document.createElement('strong'), pair=document.createElement('strong');
    selected.textContent=name;pair.textContent=value(codes.similarity[i]);
    contrast.append('Frames '+i+' and '+p+' both point closest to ',selected,
     '. Their mutual cosine is ',pair,' in both orientations. The dashed marker at '+markTime(p)+
     ' shows the least similar frame with this same nearest token.');
  }
  frameButtons();paint();
}
function stop() {
  serial++;
  cancelAnimationFrame(animation);
  for(const node of sources){try{node.stop()}catch(_){}}
  sources=[]; playing=null;
  byId('stop').disabled=true;
  paint();
}
async function play(which) {
  stop();
  const request=serial,key=stamp;
  text('error','');
  try{
    clock=clock||new AudioContext();
    await clock.resume();
    if(request!==serial)return;
    const buffer=decoded||await clock.decodeAudioData(bytes(song.audio).buffer);
    if(request!==serial||stamp!==key)return;
    decoded=buffer;
    const start=clock.currentTime+.04, chosen=visual.index;
    const clip=i=>Math.max(0,Math.min(4.75,(i+.5)/200-.125));
    const plan=which==='all'?[[start,0,5]]:[[start,clip(chosen),.25]];
    if(which==='pair'&&visual.partner>=0)plan.push([start+.47,clip(visual.partner),.25]);
    for(const [when,offset,length] of plan){
      const node=clock.createBufferSource();
      node.buffer=buffer;
      const pad=clock.createGain(), ramp=which==='all'?.005:.008;
      pad.gain.setValueAtTime(0,when);pad.gain.linearRampToValueAtTime(1,when+ramp);
      pad.gain.setValueAtTime(1,when+length-ramp);pad.gain.linearRampToValueAtTime(0,when+length);
      node.connect(pad);pad.connect(clock.destination);
      node.start(when,offset,length);sources.push(node);
    }
    playing=which;byId('stop').disabled=false;
    const tick=()=>{
      if(serial!==request)return;
      const now=clock.currentTime, tail=plan.at(-1);
      if(now>=tail[0]+tail[2]){stop();return}
      const segment=plan.find(([a,_,l])=>a<=now&&now<a+l);
      paint(segment?bounded(Math.floor((now-segment[0]+segment[1])*200)):null);
      animation=requestAnimationFrame(tick);
    };
    tick();
  }catch(e){
    if(request===serial){stop();text('error','Audio playback failed. Open this page in a browser with Opus audio support.')}
  }
}
byId('clips').onchange=e=>loadSong(e.target.value);
byId('anchors').onchange=e=>{if(e.target.value!==''){stop();selectFrame(Number(e.target.value))}};
byId('position').oninput=e=>{stop();selectFrame(e.target.valueAsNumber)};
byId('back').onclick=()=>{stop();selectFrame(visual.index-1)};
byId('next').onclick=()=>{stop();selectFrame(visual.index+1)};
byId('play').onclick=()=>play('all');
byId('sample').onclick=()=>play('sample');
byId('both').onclick=()=>play('pair');
byId('meet').onclick=()=>{stop();if(visual.partner>=0)selectFrame(visual.partner)};
byId('stop').onclick=stop;
chart.addEventListener('click',e=>{
  const i=Math.floor(1000*(e.clientX-chart.getBoundingClientRect().left-visual.left)/visual.span);
  stop();selectFrame(i);
});
mode.addEventListener('change',buildFigure);
new ResizeObserver(()=>{buildFigure();frameButtons()}).observe(chart);
chooseFirst();
loadSong('Z1');
