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
 const file=path.resolve(__dirname,'recurrence.html'), out=path.resolve(__dirname,'../cache/song_recall')
 fs.mkdirSync(out,{recursive:true})
 for(const [w,theme] of [[1150,'light'],[390,'dark'],[320,'light'],[768,'dark']]){
  await call('Emulation.setDeviceMetricsOverride',{width:w,height:1280,deviceScaleFactor:1,mobile:false})
  await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme}]})
  opened=false
  await call('Page.navigate',{url:pathToFileURL(file).href})
  await loop(()=>opened,'load')
  await loop(()=>js("document.getElementById('validity').textContent.length>5"),'initial selection')
  const screen=await call('Page.captureScreenshot',{format:'png',fromSurface:true})
  fs.writeFileSync(path.join(out,w+'.png'),Buffer.from(screen.data,'base64'))
  await click('#hearBoth')
  await loop(()=>js("document.getElementById('timebar').style.display==='block'"),'pair audio')
  await loop(()=>js("document.getElementById('play').textContent.includes('Full song')"),'pair end')
  assert.equal(await js("document.getElementById('playState').textContent"),'')
  await click('#read')
  await click('#orderSwitch')
  const txt=await js("document.getElementById('transcript').textContent")
  assert.ok(txt.length>1)
  await click('#orderSwitch')
  assert.equal(await js("document.getElementById('transcript').textContent"),txt)
  const check=await js('('+inspect.toString()+')()')
  console.log(w,theme,check)
  assert.deepEqual(check.errors,[])
  assert.ok(check.clips===12||check.clips===102)
  assert.deepEqual(failed,[])
 }
 await call('Target.closeTarget',{targetId:t.targetId},undefined)
}
function inspect(){
 const get=id=>document.getElementById(id)
 const data=JSON.parse(get('dataset').textContent)
 const errors=[]
 let clips=0,tracks=0,cases=0
 const picks=id=>Array.from(get(id).options,v=>v.value)
 const use=(id,v)=>{get(id).value=v;get(id).dispatchEvent(new Event('change'))}
 const overflow=tag=>{
   if(document.documentElement.scrollWidth>innerWidth+1)errors.push([tag,'wide',document.documentElement.scrollWidth])
 }
 for(const phase of picks('phase')){
   use('phase',phase)
   for(const sp of picks('species')){
     use('species',sp)
     for(const c of picks('clip')){
       use('clip',c)
       const v=data.songs[c]
       clips++
       if(get('clip').value!==c)errors.push([c,'select'])
       if(get('score').options.length!==(phase==='development'?4:6))errors.push([c,'channels'])
       get('look').click()
       use('subset','all')
       if(get('note').options.length!==v.ranks.length)errors.push([c,'count'])
       for(const channel of picks('score')){
         use('score',channel)
         for(const r of v.ranks.slice(0,1).concat(v.ranks.slice(-1))){
           use('note',r.i)
           const same=v.times[r.i][2]===v.times[r.choices[channel]][2]
           if(String(same)!==get('validity').dataset.right||get('truthPair').hidden!==same)errors.push([c,'grade'])
           if(get('withMatches').hidden)errors.push([c,'hidden'])
           cases++
         }
       }
       overflow(c+'-listen')
       get('read').click()
       for(const a of picks('algorithm')){
         use('algorithm',a)
         const t=v.tracks[a]
         if(!get('scoreline').textContent.includes(t.f1.toFixed(3)))errors.push([c,a,'f1'])
         if(t.answer!==undefined&&get('transcript').textContent!==t.answer)errors.push([c,a,'reply'])
         tracks++
       }
       overflow(c+'-annotation')
     }
   }
 }
 return {clips,tracks,cases,errors:errors.slice(0,5)}
}
const deadline=setTimeout(()=>{console.error('test timeout');proc.kill();process.exitCode=1},420000);
tests().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{
 clearTimeout(deadline);
 proc.stdio[3].write(JSON.stringify({id:++seq,method:'Browser.close'})+'\0');
 await exit;fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:150})
});


