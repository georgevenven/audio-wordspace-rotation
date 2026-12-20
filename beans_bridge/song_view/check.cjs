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
 const t=await call('Target.createTarget',{url:'about:blank'});
 sessionId=(await call('Target.attachToTarget',{targetId:t.targetId,flatten:true})).sessionId;
 await call('Page.enable');await call('Runtime.enable');
 const file=path.resolve(__dirname,'songs.html')
 const out=path.resolve(__dirname,'../cache/song_view')
 fs.mkdirSync(out,{recursive:true})
 await call('Network.enable')
 await call('Network.setBlockedURLs',{urls:['http://*','https://*']})
 for(const [w,theme] of [[1140,'light'],[390,'dark'],[320,'light'],[760,'dark']]){
  await call('Emulation.setDeviceMetricsOverride',{width:w,height:1270,deviceScaleFactor:1,mobile:false})
  await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme}]})
  opened=false
  await call('Page.navigate',{url:pathToFileURL(file).href})
  await loop(()=>opened,'page')
  await loop(()=>js('document.querySelector("#table").rows.length===12&&document.querySelector("#audio").readyState>0'),'audio')
  await js("document.querySelector('#audio').currentTime=2.88")
  await loop(()=>js('document.querySelector("#cursor").textContent.includes("2.88")'),'seek')
  await js("document.querySelector('#compareOrder').click();true")
  assert.equal(await js("document.querySelector('#orderNote').hidden"),false)
  assert.equal(await js("document.querySelector('#firstReply pre').textContent===document.querySelector('#secondReply pre').textContent"),true)
  assert.equal(await js("document.querySelector('#attention').hidden"),false)
  const screen=await call('Page.captureScreenshot',{format:'png',fromSurface:true})
  fs.writeFileSync(path.join(out,w+'.png'),Buffer.from(screen.data,'base64'))
  const result=await js('('+inspect.toString()+')()')
  console.log(w,theme,result.count,result.tests,'views',result.errors)
  assert.deepEqual(result.errors,[])
  assert.equal(result.tests,result.count*12)
  assert.deepEqual(failed,[])
  await click('#zoom')
  assert.equal(await js("document.querySelector('#zoom').getAttribute('aria-pressed')"),'true')
  await click('#next')
  assert.equal(await js("document.querySelector('#song').value"),'Z2')
  await loop(()=>js('document.querySelector("#audio").readyState>0'),'second clip')
  await js("document.querySelector('audio').play().then(()=>true)")
  await loop(()=>js("document.querySelector('audio').currentTime>0.08"),'play')
  await js("document.querySelector('audio').pause()")
  await click('#spectrum')
  await loop(()=>js("document.querySelector('audio').currentTime>0.55"),'zoomed seek')
  assert.deepEqual(failed,[])
 }
}
async function inspect(){
 const q=id=>document.getElementById(id),a=q('audio')
 const count=q('first').options.length
 const result={count,tests:0,errors:[]}
 for(let song=0;song<12;song++){
   q('song').selectedIndex=song
   q('song').dispatchEvent(new Event('change'))
   await new Promise((resolve,reject)=>{
     if(a.readyState>0)return resolve()
     a.onloadedmetadata=resolve
     a.onerror=()=>reject(new Error(q('song').value+' audio error'))
   })
   if(Math.abs(a.duration-5)>.02)result.errors.push([song,'length',a.duration])
   q('compareOrder').click()
   if(q('orderNote').hidden||q('firstReply').querySelector('pre').textContent!==q('secondReply').querySelector('pre').textContent)result.errors.push([song,'assignment'])
   if(!q('edge').textContent.length)result.errors.push([song,'attention'])
   if(q('focus').width===0)result.errors.push([song,'timeline'])
   for(let i=0;i<count;i++){
     q('first').selectedIndex=i
     q('second').selectedIndex=(i+2)%count
     q('first').dispatchEvent(new Event('change'))
     if(document.documentElement.scrollWidth>innerWidth+1)result.errors.push([song,i,'overflow'])
     if(!q('firstStats').textContent.includes('F1 0.')&&!q('firstStats').textContent.includes('F1 1.'))result.errors.push([song,i,'score'])
     if(q('table').rows.length!==12)result.errors.push([song,i,'rows'])
     if(i===0&&!q('firstReply').textContent.length)result.errors.push([song,i,'transcript'])
     result.tests++
   }
 }
 q('song').selectedIndex=0
 q('song').dispatchEvent(new Event('change'))
 return result
}
const deadline=setTimeout(()=>{console.error('test timeout');proc.kill();process.exitCode=1},125000);
tests().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{
 clearTimeout(deadline);
 proc.stdio[3].write(JSON.stringify({id:++seq,method:'Browser.close'})+'\0');
 await exit;fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:150})
});

