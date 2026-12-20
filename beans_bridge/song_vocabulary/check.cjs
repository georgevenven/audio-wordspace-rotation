// Test the generated HTML over file URLs with a fresh muted Chromium profile and private pipes.
const {spawn}=require('node:child_process'), fs=require('node:fs'), path=require('node:path');
const {pathToFileURL}=require('node:url'), os=require('node:os'), assert=require('node:assert/strict');
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'audio-page-check-'));
const proc=spawn(process.env.CHROME||'/opt/google/chrome/chrome',
 ['--headless=new','--disable-gpu','--autoplay-policy=no-user-gesture-required','--remote-debugging-pipe','--user-data-dir='+dir,'--no-first-run','--no-default-browser-check',
 '--disable-background-networking','--mute-audio','--disable-sync','about:blank'],
 {stdio:['ignore','ignore','pipe','pipe','pipe']});
let partial='',seq=0,opened=false,sessionId,failed=[],pending=new Map();
const wait=ms=>new Promise(res=>setTimeout(res,ms));
const exit=new Promise(res=>proc.on('close',res));
proc.stderr.on('data',d=>{if(String(d).includes('FATAL'))console.error(String(d))});
proc.stdio[4].setEncoding('utf8');
proc.stdio[4].on('data',d=>{
 partial+=d;let line;
 while((line=partial.indexOf('\0'))!==-1){
  const r=JSON.parse(partial.slice(0,line));partial=partial.slice(line+1);
  if(r.id&&pending.has(r.id)){
   const f=pending.get(r.id);pending.delete(r.id);
   if(r.error)f.reject(new Error(JSON.stringify(r.error)));else f.resolve(r.result)
  }
  if(r.method==='Page.loadEventFired')opened=true;
  if(r.method==='Runtime.exceptionThrown')failed.push(r.params.exceptionDetails.text)
 }
});
function call(method,params={},sid=sessionId){
 const id=++seq;
 return new Promise((resolve,reject)=>{
  pending.set(id,{resolve,reject});
  proc.stdio[3].write(JSON.stringify({id,method,params,sessionId:sid})+'\0');
 });
}
async function js(expression){
 const v=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
 assert.equal(v.exceptionDetails,undefined,JSON.stringify(v.exceptionDetails));return v.result.value;
}
async function click(selector){
 const pos=await js("(()=>{const r=document.querySelector("+JSON.stringify(selector)+");r.scrollIntoView({block:'center'});const b=r.getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2}})()");
 for(const type of ['mousePressed','mouseReleased'])await call('Input.dispatchMouseEvent',{type,...pos,button:'left',clickCount:1});
}
async function loop(check,label){
 for(let j=0;j<150;j++){if(await check())return;await wait(45)}
 throw Error('Timed out '+label)
}

async function tests(){
 const t=await call('Target.createTarget',{url:'about:blank'})
 sessionId=(await call('Target.attachToTarget',{targetId:t.targetId,flatten:true})).sessionId
 await call('Page.enable');await call('Runtime.enable');await call('Network.enable')
 await call('Network.setBlockedURLs',{urls:['http://*','https://*']})
 const file=path.resolve(__dirname,'words.html'), out=path.resolve(__dirname,'../cache/song_vocabulary')
 fs.mkdirSync(out,{recursive:true})
 for(const [w,theme] of [[1150,'light'],[390,'dark'],[320,'light'],[768,'dark']]){
  await call('Emulation.setDeviceMetricsOverride',{width:w,height:1280,deviceScaleFactor:1,mobile:false})
  await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme}]})
  opened=false
  await call('Page.navigate',{url:pathToFileURL(file).href})
  await loop(()=>opened,'load')
  await loop(()=>js("document.getElementById('ribbon').children.length>=3"),'ribbon')
  await wait(120)
  const screen=await call('Page.captureScreenshot',{format:'png',fromSurface:true})
  fs.writeFileSync(path.join(out,w+'.png'),Buffer.from(screen.data,'base64'))
  await click('#both')
  await loop(()=>js("playing==='pair' && sources.length===2"),'pair audio')
  await loop(()=>js("!playing && byId('stop').disabled"),'pair stopped')
  await click('#play')
  await loop(()=>js("playing==='all' && sources.length===1"),'full audio')
  await click('#stop')
  assert.equal(await js("byId('error').textContent"),'')
  await click('#next')
  assert.equal(await js("byId('position').value"),'7')
  await click('#back')
  assert.equal(await js("byId('position').value"),'6')
  const match=await js('visual.partner')
  await click('#meet')
  assert.equal(await js("visual.index"),match)
  const state=await js('('+exercise.toString()+')()')
  console.log(w,theme,state)
  assert.deepEqual(state.errors,[])
  assert.ok([12,102].includes(state.size))
  assert.deepEqual(failed,[])
 }
}
function exercise(){
 const errors=[]
 const check=tag=>{
   if(document.documentElement.scrollWidth>window.innerWidth+1)errors.push([tag,'layout'])
   for(const el of document.querySelectorAll('button,dd,small,#word,#control,h1,h2,#time')){
     if(el.clientWidth+2<el.scrollWidth)errors.push([tag,'overflow',el.id,el.textContent.slice(0,32)])
   }
 }
 for(const key of Object.keys(data.songs)){
   byId('clips').value=key
   byId('clips').dispatchEvent(new Event('change'))
   if(byId('fulltext').textContent.split(' ').length!==1000)errors.push([key,'count'])
   if(byId('anchors').options.length!==25)errors.push([key,'anchor count'])
   if(!byId('foot').textContent.includes(key))errors.push([key,'foot'])
   let times=song.anchors
   for(const t of [times[0],times[15],times[23]]){
     byId('anchors').value=String(t)
     byId('anchors').dispatchEvent(new Event('change'))
     if(visual.index!==t)errors.push([key,'anchor',t])
   }
   for(const frame of [0,26,57,500,999]){
     byId('position').value=String(frame)
     byId('position').dispatchEvent(new Event('input'))
     if(visual.index!==frame || !byId('word').textContent.includes(nameAt(codes.chosen[frame])))errors.push([key,'frame',frame])
     if(visual.partner!==-1 && codes.chosen[frame]!==codes.chosen[visual.partner])errors.push([key,'pair',frame])
     if(byId('next').disabled!==(frame===999)||byId('back').disabled!==(frame===0))errors.push([key,'endpoint'])
     if(ribbon.querySelectorAll('button[aria-pressed=true]').length!==1)errors.push([key,'cursor'])
   }
   check(key)
 }
 return {size:Object.keys(data.songs).length,errors:errors.slice(0,7)}
}
const deadline=setTimeout(()=>{console.error('test timeout');proc.kill();process.exitCode=1},420000);
tests().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{
 clearTimeout(deadline);
 proc.stdio[3].write(JSON.stringify({id:++seq,method:'Browser.close'})+'\0');
 await exit;fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:150})
});


