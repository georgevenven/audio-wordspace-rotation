// Test the generated HTML over file URLs with a fresh muted Chromium profile and private pipes.
const {spawn}=require('node:child_process'), fs=require('node:fs'), path=require('node:path');
const {pathToFileURL}=require('node:url'), os=require('node:os'), assert=require('node:assert/strict');
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'audio-page-check-'));
const proc=spawn(process.env.CHROME||'/opt/google/chrome/chrome',
 ['--headless=new','--remote-debugging-pipe','--user-data-dir='+dir,'--no-first-run','--no-default-browser-check',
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
 const t=await call('Target.createTarget',{url:'about:blank'});
 sessionId=(await call('Target.attachToTarget',{targetId:t.targetId,flatten:true})).sessionId;
 await call('Page.enable');await call('Runtime.enable');
 for(const [file,w] of [['examples',728],['listen_inaturalist',390],['listen_xeno_canto',728]]){
  await call('Emulation.setDeviceMetricsOverride',{width:w,height:930,deviceScaleFactor:1,mobile:false});
  opened=false;
  await call('Page.navigate',{url:pathToFileURL(path.join(__dirname,file+'.html')).href});
  await loop(()=>opened,'open file');
  await click('#nav button[data-tab="4"]');
  assert.equal(await js('document.querySelectorAll("#returns span").length'),32);
  await click('#hear');
  assert.equal(await js('tab'),3);
  await click('#nav button[data-tab="5"]');
  for(const k of ['clean','equal','louder']){
   await js("document.getElementById('level').value='"+k+"';document.getElementById('level').dispatchEvent(new Event('change'))");
   await click('#codeinfo .play');
   await loop(()=>js('playing===288 && sound && sound.currentTime>0.05'),'listen to blocks');
   assert.equal(await js('sound.duration'),4);
   await click('#codeinfo .play');
   assert.equal(await js('playing'),-1);
  }
  await click('#nav button:last-child');
  assert.equal(await js('tab'),3);
  assert.equal(await js('document.querySelectorAll(".letters span").length'),128);
  await click('.play');
  await loop(()=>js('sound && sound.currentTime>0.15 && document.querySelectorAll(".now").length===1'),'start audio');
  const result=await js('[playing,sound.duration,sound.currentTime,$("err").textContent]');
  assert.equal(result[3],'');assert.ok(result[2]>0);assert.ok(result[1]>0);
  await click('.play');assert.equal(await js('playing'),-1);
  await click('#next');await click('#reveal');
  assert.equal(await js('revealed'),false);
  await js("document.getElementById('method').value='song_relabel';document.getElementById('method').dispatchEvent(new Event('change'))");
  await click('.play');
  await loop(()=>js('playing===4*caseIdx+S.cases[caseIdx].order[0] && sound.currentTime>0.05'),'reordered audio');
  await click('#prev');assert.equal(await js('playing'),-1);
  if(file!=='examples'){
   await click('details summary');await click('details .play');
   await loop(()=>js('playing===audioData.neighbors.song[4*caseIdx+S.cases[caseIdx].order[0]] && sound.currentTime>0.05'),'neighbor audio');
   await click('.goto');assert.equal(await js('playing'),-1)
  }
  console.log(file,'all three mixes, start, highlight, stop, navigation, reindex and available neighbor playback passed.',result.slice(0,2));
 }
 assert.deepEqual(failed,[])
}
const deadline=setTimeout(()=>{console.error('test timeout');proc.kill();process.exitCode=1},35000);
tests().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{
 clearTimeout(deadline);
 proc.stdio[3].write(JSON.stringify({id:++seq,method:'Browser.close'})+'\0');
 await exit;fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:150})
});
