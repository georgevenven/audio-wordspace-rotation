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
 for(const [file,w,size] of [['examples',728,16],['listen',390,96],['comparison',760,0]]){
  await call('Emulation.setDeviceMetricsOverride',{width:w,height:945,deviceScaleFactor:1,mobile:false});
  opened=false;
  await call('Page.navigate',{url:pathToFileURL(path.join(__dirname,file+'.html')).href});
  await loop(()=>opened,'open file');
  assert.equal(await js('clips.length'),size);
  const views=await js(`(()=>{
   let total=0;
   function check(){
    if(document.body.scrollWidth>innerWidth+2 || /undefined|NaN/.test($('view').innerText))throw Error('overflow or missing field '+[tab,idx,variant].join(' / '));
    total++
   }
   choose(0);
   for(const b of document.querySelectorAll('.row')){b.click();check()}
   for(const v of ['new','replay']){
    for(const t of [1,2]){
     choose(t);$('subset').value=v;$('subset').dispatchEvent(new Event('change'));check()
     if(t===1){for(const b of document.querySelectorAll('.row')){b.click();check()}}
     else{$('see').click();check();if(S.cases[idx].truth.slice(2)!=='XX')throw Error('not two unfamiliar calls')}
    }
   }
   for(let i=0;i<limit;i++){
    for(const arm of ['song','swap','mel','shuffle']){
     idx=i;variant=arm;reveal=false;scene();
     const r=S.cases[i];
     const view=[...document.querySelectorAll('.strip')].map(node=>node.textContent);
     if(view.join('|')!==r[arm==='swap'?'song':arm].join('|'))throw Error('wrong code');
     if(document.querySelectorAll('table').length!==0)throw Error('answer visible');
     check();
     $('dax').click();check();
     if(document.querySelectorAll('tbody tr').length!==5)throw Error('answer table');
     if(document.querySelectorAll('.good').length!==[...r.pred[arm][1]].filter((ch,k)=>ch===r.gold[k]).length+Number(r.pred[arm][0]===r.truth))throw Error('wrong score');
     if(document.querySelectorAll('.player').length!==(clips.length===0?0:3))throw Error('player count');
     $('hide').click()
    }
   }
   goScene(0,false);$('prev').click();if(idx!==limit-1)throw Error('wrap');
   $('next').click();if(idx!==0)throw Error('wrap end');return total
  })()`);
  if(size){
   await click('#rate');assert.equal(await js('rate'),.65);
   for(const j of [0,1,2]){
    const sel='.player[data-audio="'+j+'"]';
    await click(sel);
    await loop(()=>js('playing==='+j+'&& sound.currentTime>.03 && document.querySelectorAll(".lit").length===1'),'play with a highlight');
    assert.equal(await js('sound.playbackRate'),.65);
    if(j===2){
     await js('sound.currentTime=S.cases[idx].intervals[2][0]/16000+.02');
     await loop(()=>js('document.querySelectorAll("#strip4 .lit").length===1'),'track third event');
    }
    await click(sel);assert.equal(await js('playing'),-1);
   }
   await click('#show');
   await js("$('variant').value='swap';$('variant').dispatchEvent(new Event('change'))");
   assert.equal(await js('variant'),'swap');
   await click('.player[data-audio="0"]');
   await loop(()=>js('playing===0 && sound.currentTime>.03'),'swapped');
   await click('#next');assert.equal(await js('playing'),-1);
   await js("$('variant').value='shuffle';$('variant').dispatchEvent(new Event('change'))");
   await click('.player[data-audio="2"]');
   await loop(()=>js('sound.currentTime>.12'),'shuffle');
   assert.equal(await js('document.querySelectorAll(".lit").length'),0);
   await click('nav button[data-tab="0"]');assert.equal(await js('playing'),-1);
  }
  console.log(file,w,'px,',views,'views,',size,'audio scenes, controls and playback as applicable passed.')
 }
 assert.deepEqual(failed,[])
}
const deadline=setTimeout(()=>{console.error('test timeout');proc.kill();process.exitCode=1},65000);
tests().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{
 clearTimeout(deadline);
 proc.stdio[3].write(JSON.stringify({id:++seq,method:'Browser.close'})+'\0');
 await exit;fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:150})
});
