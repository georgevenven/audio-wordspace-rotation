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
 const draft=process.argv.includes('--draft');
 const file=path.resolve(__dirname,draft?'../cache/exhibit/preview.html':'study.html');
 const out=path.resolve(__dirname,'../cache/exhibit');
 fs.mkdirSync(out,{recursive:true});
 await call('Network.enable');
 await call('Network.setBlockedURLs',{urls:['http://*','https://*']});
 for(const [w,theme] of [[1140,'light'],[390,'dark'],[320,'light'],[760,'dark']]){
  await call('Emulation.setDeviceMetricsOverride',{width:w,height:1060,deviceScaleFactor:1,mobile:false});
  await call('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme}]});
  opened=false;await call('Page.navigate',{url:pathToFileURL(file).href});await loop(()=>opened,'load page');
  await loop(()=>js("document.querySelectorAll('[data-turn]').length>=4"),'rotation');
  if(!draft)assert.equal(await js("document.querySelectorAll('[data-page]').length"),5);
  await js("document.querySelector('[data-page=crow]').click();true");
  await loop(()=>js("document.querySelectorAll('main img').length===2&&Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)"),'spectrum');
  const result=await js('('+inspectAll.toString()+')()');
  console.log(w,theme,result);
  const pages=await js("Array.from(document.querySelectorAll('[data-page]'),e=>e.dataset.page)");
  for(const p of pages){
   await js("document.querySelector('[data-page="+p+"]').click();window.scrollTo(0,0);true");
   if(p!=='benchmark'){
    await loop(()=>js("document.querySelector('audio').readyState>0"),'audio metadata');
    assert.ok(await js("document.querySelector('audio').duration>0"));
    if(p==='crow')await js("document.querySelector('#reveal').click();true")
   }
   if(w!==760){
    const data=await call('Page.captureScreenshot',{format:'png',fromSurface:true});
    fs.writeFileSync(path.join(out,p+'-'+w+'.png'),Buffer.from(data.data,'base64'));
   }
  }
  if(w===1140){
    await js("document.querySelector('[data-page=crow]').click();true");
    await click('[data-choose=A]');
    await js("document.querySelector('audio').play().then(()=>true)");
    await loop(()=>js("document.querySelector('audio').currentTime>0.04"),'play');
    await click('#next');
  }
  assert.deepEqual(failed,[]);
 }
}
function inspectAll(){
 const one=s=>document.querySelector(s),all=s=>Array.from(document.querySelectorAll(s));
 const data=JSON.parse(one('#records').textContent);
 let n=0;
 function check(){
  n++;
  if(document.documentElement.scrollWidth>innerWidth+1 || document.body.scrollWidth>innerWidth+1)throw Error('Overflow at '+innerWidth+' on '+one('main h2').textContent);
  if(/\b(?:undefined|NaN)\b/.test(one('main').innerText))throw Error('Missing result');
 }
 for(const page of Object.keys(data)){
  one('[data-page='+page+']').click();check();
  if(page==='benchmark'){
   for(const ref of one('#reference').options)for(const c of one('#arm').options){
    one('#reference').value=ref.value;one('#reference').dispatchEvent(new Event('change'));
    one('#arm').value=c.value;one('#arm').dispatchEvent(new Event('change'));check();
    for(const T of one('#tier').options){
     one('#tier').value=T.value;one('#tier').dispatchEvent(new Event('change'));
     if(T.value==='all'&&c.value==='language'){
      const count={'specialist':14,'v1.1':30,'v1.0':26,'strongest':14}[ref.value];
      if(!one('#outcome').textContent.startsWith(count+' ahead'))throw Error('reference counts');
     }
     all('details.score').forEach(x=>x.open=true);check();
    }
   }
   continue;
  }
  for(const row of data[page].examples){
   if(page==='rotation'){
    one('#boost').closest('details').open=true;
    for(const test of [0,1.25,2.5]){
     one('#boost').value=test;one('#boost').dispatchEvent(new Event('input'));check();
     if(all('#constraint .failed').length!==(test===1.25?2:1))throw Error('incompatible choices');
    }
    for(const b of all('[data-turn]')){
     b.click();check();
     const s=row.turns[b.dataset.turn];
     if(all('#answers .track').length!==4||!one('#verdict').innerText.includes(s.word)||!one('#trial-prompt').textContent.includes(' [sound] '+s.order[0]))throw Error('chat answer');
    }
   }else if(page==='crow'){
    one('[data-choose=C]').click();
    if(one('#findings').hidden||!one('.is-gold'))throw Error('quiz');
    for(const b of all('[data-show]')){b.click();check()}
    if(row.generated.length&&all('[data-make]').length!==4)throw Error('sketches');
   }else if(page==='speech'){
    for(const b of all('[data-map]')){b.click();check();if(!one('.hit')||!one('.picked'))throw Error('board')}
   }else{
    for(const b of all('[data-change]')){b.click();check();if(all('.track').length!==8)throw Error('chart')}
   }
   one('#next').click();check()
  }
 }
 return n+' views checked';
}
const deadline=setTimeout(()=>{console.error('test timeout');proc.kill();process.exitCode=1},125000);
tests().catch(e=>{console.error(e);process.exitCode=1}).finally(async()=>{
 clearTimeout(deadline);
 proc.stdio[3].write(JSON.stringify({id:++seq,method:'Browser.close'})+'\0');
 await exit;fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:150})
});

