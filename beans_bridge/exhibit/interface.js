(()=>{
'use strict';
const dossier=JSON.parse(document.getElementById('records').textContent);
const one=(s)=>document.querySelector(s);
const all=(s)=>Array.from(document.querySelectorAll(s));
const safe=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const chars='ABCD';
const main=one('#main');
const panels=[['rotation','Rotation'],['animals','Projection'],['crow','Crow descriptions'],['speech','Spoken directions'],['benchmark','Benchmark results']].filter(([key])=>dossier[key]);
const names={crow:'Carrion crow',otter:'Giant otter',unseen:'Unseen species',zebra:'Zebra'};
const ids={rotation:0,crow:0,animals:0,speech:0};
let view=panels[0][0],now=null;
const pct=x=>(x*100).toFixed(1)+'%';
function stop(){all('audio').forEach(a=>a.pause());now=null}
function go(page){
    stop(); view=page;
    one('#menu').innerHTML=panels.map(([k,name])=>`<button type="button" data-page="${k}" aria-pressed="${page===k}">${name}</button>`).join('');
    all('[data-page]').forEach(b=>b.onclick=()=>go(b.dataset.page));
    loadPage();
}
function loadPage(){
    stop();
    if(view==='benchmark'){benchmark();return}
    const list=dossier[view].examples;
    const row=list[ids[view]];
    ({crow,animals,speech,rotation})[view](row);
    const label=row.task?names[row.task]+' · ':'';
    one('#casebar').innerHTML=`<span class="com" aria-live="polite">${label}Example ${ids[view]+1} of ${list.length}</span><div class="line entry-nav"><button id="prev">← Previous</button><button id="next">Next →</button></div>`;
    for(const [action,step] of [['prev',-1],['next',1]])one('#'+action).onclick=()=>{
        ids[view]=(ids[view]+step+list.length)%list.length;loadPage();
        one('#'+action).focus({preventScroll:true});
    };
}
function heading(title,intro){
    return `<div class="sectionhead"><h2>${title}</h2><p>${intro}</p></div><div class="line between casebar" id="casebar"></div>`;
}
function details(label,body){return `<details><summary>${label}</summary>${body}</details>`}
function audioElement(label='Play recording'){return `<audio controls preload="metadata" aria-label="${label}"></audio>`}
function audition(parts,current){
    const audio=one('#player audio');
    function pick(i,start){
        const [name,src,detail]=parts[i];
        all('[data-play]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.play)===i)));
        one('#playing').textContent=name;
        one('#playnotes').textContent=detail||'';
        if(now!==src){audio.pause();audio.src=src;now=src}
        if(start){audio.currentTime=0;audio.play().catch(()=>{one('#playnotes').textContent='Press play in the audio player.'})}
    }
    all('[data-play]').forEach(el=>el.onclick=()=>pick(Number(el.dataset.play),true));
    pick(current,false);
}
function playback(choices){
    return `<div id="player" class="stack"><div class="plays">${choices.map(([label],i)=>`<button data-play="${i}" aria-label="Play ${safe(label)}">▷ ${safe(label)}</button>`).join('')}</div>
        <div><h4 id="playing" aria-live="polite"></h4><p class="small" id="playnotes"></p></div>${audioElement()}</div>`;
}
function labelPair(a,b){return `<div class="reading"><span>${a}</span><b>${b}</b></div>`}
function result(value,truth){
    return `<span class="${value===truth?'chosen':'failed'}">${safe(value)} ${value===truth?'✓':'×'}</span>`;
}
/* ROTATION */
function crow(x){
    const images=x.images;
    const modes={inverse:'Recovered from SongMAE',decoder:'Built-in decoder',similarity:'Neural self-similarity'};
    function figure(label,src,second=false){
        return `<figure class="heat"><h4 ${second?'id="lowerlabel"':''}>${label}</h4>
        <div class="raster"><img src="${src}" alt="${label}, three seconds" ${second?'id="lowerpanel"':''}><i class="focus" hidden></i><i class="cursor"></i></div>
        <figcaption class="scale"><span>0 s</span><span>1 s</span><span>2 s</span><span>3 s</span></figcaption></figure>`;
    }
    const nums=dossier.crow.counts;
    const answerLabels={neural:'SongMAE measurements',text:'Text alone',swapped:'Different recording',mel:'Log-mel measurements',duration:'Duration alone',decoder:'Built-in decoder',spec:'Spectrogram image',joint:'Image + neural similarity',wrong:'Image + unrelated similarity',matrix:'Neural similarity alone'};
    main.innerHTML=heading('Which call did you hear?','Listen to the three-second recording and choose a description. The first chart uses the audio. The second shows what survived in the final hidden states of SongMAE.')+
    `<div class="twocol"><div class="stack"><div class="box stack">
       <div class="line between"><h3>Carrion crow</h3><span class="capsule">3 seconds</span></div>
       <div id="player">${audioElement('Play the crow recording')}</div>
       ${figure('Recorded sound · log-mel spectrum',images.source)}
       ${figure(modes.inverse,images.inverse,true)}
       <div class="segment" aria-label="Lower chart"><button data-show="inverse" aria-pressed="true">Recovered</button><button data-show="decoder" aria-pressed="false">Decoder</button><button data-show="similarity" aria-pressed="false">Similarity</button></div>
       <p class="small" id="plotnote"></p>
      </div>
      <div class="box stack"><h3>All 200 descriptions</h3><div>${labelPair('Correct with SongMAE',nums['01']+nums['11']+' / 200')}${labelPair('Correct from text alone',nums['10']+nums['11']+' / 200')}${labelPair('Corrected by the evidence','+'+nums['01'])}${labelPair('Lost with the evidence','−'+nums['10'])}</div>
      <p class="small">Two recordings from each possible outcome appear here, chosen by a fixed hash within each group. Their proportions differ from the full set.</p></div></div>
      <div class="stack"><div class="box stack"><h3>Choose a description</h3>
       <div class="choices">${x.choices.map((s,j)=>`<button class="choice" data-choose="${chars[j]}"><b class="letter">${chars[j]}</b><span>${safe(s)}<span class="tag"></span></span></button>`).join('')}</div>
       <div class="line between"><button class="primary" id="reveal">Reveal the answer</button><span id="decision" aria-live="polite"></span></div></div>
       <div class="box stack" id="findings" hidden><h3>Glimmer’s answers</h3><div>${Object.keys(answerLabels).filter(k=>k in x.votes).map(k=>labelPair(answerLabels[k],result(x.votes[k],x.gold))).join('')}</div>
        <p class="small">The highlighted interval is the event selected by the measurement code. The first method sent Glimmer the text below. The image experiments used a separate display.</p>
        ${details('Read the acoustic observations',`<div class="words">${safe(x.observation)}</div>`)}
        ${details('Recording ID',`<p class="mono">${safe(x.id)}</p><p class="mono">${safe(x.source)}</p>`)}
       </div>
       <div id="made"></div>
      </div></div>`;
    const audio=one('#player audio');audio.src=x.audio;
    const tick=()=>{const progress=Math.min(100,audio.currentTime/3*100);all('#main .cursor').forEach(c=>c.style.left=progress+'%');if(!audio.paused&&audio.isConnected)requestAnimationFrame(tick)};
    audio.onplay=()=>{if(one('#made audio'))one('#made audio').pause();tick()};
    audio.onseeked=()=>{if(audio.paused)tick()};
    audio.onended=tick;
    for(const el of all('.focus')){el.style.left=x.span[0]/30+'%';el.style.width=x.span[1]/30+'%'}
    function setMode(key){
        all('[data-show]').forEach(e=>e.setAttribute('aria-pressed',String(e.dataset.show===key)));
        one('#lowerlabel').textContent=modes[key];one('#lowerpanel').src=images[key];one('#lowerpanel').alt=modes[key];
        one('#plotnote').textContent={
            inverse:'Both spectra use the same brightness scale over the lower 96 mel bands. The lower panel starts from a blank spectrogram and fits it to the final states in 448 steps. No model weights change.',
            decoder:'The released decoder reconstructs the same 96 bands from the final states in a single forward pass. Both axes match the original spectrum.',
            similarity:'Each pixel compares two times. The horizontal axis runs left to right and the vertical axis runs bottom to top. Red, green and blue encode similarity in SongMAE layers 2, 4 and 6.'
        }[key];
    }
    all('[data-show]').forEach(b=>b.onclick=()=>setMode(b.dataset.show));setMode('inverse');
    function choose(pick){
        one('#findings').hidden=false;
        for(const panel of all('.focus'))panel.hidden=false;
        for(const el of all('[data-choose]')){
            const correct=el.dataset.choose===x.gold, selected=el.dataset.choose===pick;
            el.classList.toggle('is-gold',correct);el.classList.toggle('is-miss',selected&&!correct);
            el.querySelector('.tag').textContent=correct?(selected?'Correct · Your choice':'Reference answer'):(selected?'Your choice':'')
        }
        one('#reveal').hidden=true;
        one('#decision').innerHTML=`<b>Answer ${x.gold}</b>`+(pick?` · ${pick===x.gold?'Correct':'You chose '+pick}`:'');
        if(x.generated.length&&!one('#made audio')){
            one('#made').innerHTML=`<div class="box stack"><h3>What the descriptions sound like</h3>
             <p class="small">Glimmer chose synthesizer settings from the text of each option alone. These are sketches of the alternatives. The recording did not enter their creation.</p>
             <div class="plays">${x.generated.map((v,i)=>`<button data-make="${i}">▷ ${chars[i]}</button>`).join('')}</div>
             <p id="synthnotes" class="small"></p>${audioElement('Play an artificial example')}</div>`;
            const voice=one('#made audio');
            voice.onplay=()=>audio.pause();
            function load(j,play){
                all('[data-make]').forEach(e=>e.setAttribute('aria-pressed',String(Number(e.dataset.make)===j)));
                one('#synthnotes').textContent=chars[j]+' · '+x.generated[j].program.join(' · ');
                voice.src=x.generated[j].sound;if(play)voice.play().catch(()=>{});
            }
            all('[data-make]').forEach(e=>e.onclick=()=>load(Number(e.dataset.make),true));load(0,false);
        }
    }
    one('#reveal').onclick=()=>choose(null);
    all('[data-choose]').forEach(b=>b.onclick=()=>choose(b.dataset.choose));
}
function animals(x){
    const sounds=x.audio.map((a,j)=>[j===4?'Query':'Ref '+chars[j],a,j===4?'Choose which of the four references best matches this recording.':'This recording was supplied as reference '+chars[j]+'.']);
    const opts={original:'Full',quarter:'¼ residual',span:'Projected',residual:'Residual only'};
    const hints={
        original:'Every clip is centered on the mean of the four references and normalized. The original query includes both the shared directions and the part perpendicular to them.',
        quarter:'Only one quarter of the perpendicular component remains. The query is scaled back to unit length. The ranking by cosine is identical.',
        span:'The query is restricted to directions spanned by the four references, then rescaled. This increases the separation of the cosine values while keeping their order.',
        residual:'The projection is discarded. The rest of the query is perpendicular to the references. Those cosines are zero up to rounding, so there is no unique nearest reference.'
    };
    main.innerHTML=heading('Can a language model match raw vectors?','Each clip becomes one vector. The four references are paired with letters. Glimmer sees those vectors and a fifth one for the query. It gets no distance table, transcript or species name.')+
    `<div class="twocol"><div class="stack"><div class="box stack"><h3>Hear the five recordings</h3>${playback(sounds)}
      <div class="line between"><span>Correct reference</span><span class="letter selected-letter">${chars[x.truth]}</span></div></div>
      <div class="box stack"><h3>What changes?</h3><p class="small">The four reference vectors stay fixed. Only the part of the query perpendicular to those references changes. The first three settings have exactly the same best match by cosine. Glimmer can still choose a different letter.</p>
        ${details('How the vectors were made',`<p>SongMAE, AVES, BirdAVES, Dasheng and Perch each produce a unit-normalized mean vector. Their 5,632 combined features are transformed into 6,656 random orthonormal coordinates. Perch was trained with species supervision. Its label outputs are excluded here.</p><p>The projection depends on the reference clips. None of these settings fits any parameters to answers. All decisions in this panel use the same projection seed, 100.</p>`)}
        ${details('Recording IDs',`<p class="mono">${safe(x.id)}</p>`+x.source.map((s,j)=>`<p class="mono">${j===4?'Query':chars[j]} · ${safe(s)}</p>`).join(''))}</div></div>
     <div class="box stack"><h3>Adjust the query vector</h3>
       <div class="segment">${Object.entries(opts).map(([k,v])=>`<button data-change="${k}">${v}</button>`).join('')}</div>
       <div id="plot" class="cols"></div><div id="readout" aria-live="polite" class="inset"></div>
       <p class="small" id="hint"></p><p class="small">Cosine runs from −1 to 1. The language model shares sum to 100% over A–D. All are recorded model outputs.</p>
     </div></div><p class="small" style="margin-top:14px">The examples cover improvements, regressions and unchanged outcomes when available for each task. The two exact query overlaps are omitted.</p>`;
    audition(sounds,4);
    function show(k){
        const r=x.values[k],none=k==='residual';
        all('[data-change]').forEach(e=>e.setAttribute('aria-pressed',String(e.dataset.change===k)));
        one('#plot').innerHTML='<small>Ref</small><small>Cosine to query</small><small>Glimmer share</small>'+
         r.cosine.map((v,i)=>{
            const cos=Math.abs(v)<.0001?0:v;
            return `<b class="letter ${i===x.truth?'selected-letter':''}">${chars[i]}</b><div class="datum"><span>${cos.toFixed(2)}${!none&&i===x.nearest?'<em>closest</em>':''}</span><div class="track cos"><i class="${cos<0?'neg':''}" style="width:${50*Math.abs(cos)}%;left:${50+Math.min(0,50*cos)}%"></i></div></div>
            <div class="datum"><span>${pct(r.prob[i])}${i===r.answer?'<em>chosen</em>':''}</span><div class="track"><i style="width:${100*r.prob[i]}%"></i></div></div>`;
         }).join('');
        one('#readout').innerHTML=`<div class="big">Glimmer chose ${result(chars[r.answer],chars[x.truth])}</div><div class="small">Nearest by cosine ${none?'has no unique answer':chars[x.nearest]} · Correct answer ${chars[x.truth]}</div>`;
        one('#hint').textContent=hints[k];
    }
    all('[data-change]').forEach(b=>b.onclick=()=>show(b.dataset.change));show('original');
}
function speech(x){
    const obj=['Apple','Bell','Hat','Key'],directions=['Up','Right','Down','Left'];
    const v=dossier.speech;
    const choices=[['Human voice',x.audio,'The one-second command used in both maps.'],...v.references.map((a,i)=>[directions[i],a,'One of the 36 synthetic pronunciations used to describe this direction.'])];
    main.innerHTML=heading('Same command, different map','A person says one of four directions. Glimmer gets an audio vector and a small map. Starting at the center, it must name the object one move away.')+
    `<div class="twocol"><div class="box stack"><h3>Compare the voices</h3>${playback(choices)}
      <div class="inset"><h4>The spoken word</h4><div class="big">${directions[x.truth]}</div>
      <p class="small">In the separate letter lookup, Glimmer chose ${directions[x.direction].toLowerCase()}.</p></div>
      <p class="small">Each direction is represented by the mean of 36 synthetic pronunciations. HuBERT supplies the speech features. The projected human voice and the four synthetic keys use the same coordinates on both maps.</p>
      ${details('How the test was controlled','<p>The artificial pronunciations supply audio–word pairs. No human training examples enter the dictionary. Glimmer reads both geometry and the word grid in one call. The diagonal corners are empty. The two maps differ only in their assignment of objects.</p>')}
     </div><div class="box stack"><div class="segment"><button data-map="0">Original map</button><button data-map="1">Changed map</button></div>
     <div class="map" id="grid"></div><div id="where" aria-live="polite"></div>
     <p class="small">The colored outline marks the destination. The text identifies Glimmer’s actual response. Both use projected vectors and seed 100.</p></div></div>
     <p class="small" style="margin-top:14px">Examples cover the observed combinations of correct and wrong map answers before and after projection. Each uses a distinct recording.</p>`;
    audition(choices,0);
    function grid(change){
        const b=x.board.map(j=>(j+change)%4);
        const picked=change?x.moved:x.new;
        const target=b[x.truth];
        one('#grid').innerHTML=[null,0,null,3,-1,1,null,2,null].map(i=>{
            if(i===null)return '<div></div>';
            if(i<0)return '<div class="place center">Start</div>';
            const correct=b[i]===target,guess=b[i]===picked;
            return `<div class="place ${correct?'hit':''} ${guess?'picked':''} ${guess&&!correct?'bad':''}"><small>${directions[i]}</small>${obj[b[i]]}<em>${guess?'Glimmer':correct?'Target':'&nbsp;'}</em></div>`;
        }).join('');
        one('#where').innerHTML=`<div class="big">Glimmer chose ${result(obj[picked],obj[target])}</div><p class="small">Following “${directions[x.truth].toLowerCase()}” leads to the ${obj[target].toLowerCase()}.</p>`;
        all('[data-map]').forEach(e=>e.setAttribute('aria-pressed',String(Number(e.dataset.map)===change)));
    }
    all('[data-map]').forEach(e=>e.onclick=()=>grid(Number(e.dataset.map)));grid(0);
}
function benchmark(){
    const rows=dossier.benchmark.rows;
    const metrics={accuracy:'Accuracy',macro_f1:'Macro F1',cider_x100:'CIDEr × 100',f1:'F1',Hz:'MAE, Hz',dB:'MAE, dB',mae:'MAE',count_mae:'Count MAE',band_iou:'Band IoU'};
    const procedures={language:'Glimmer-led methods',initial:'Initial methods',control:'Fixed controls'};
    const tierNames=['','Acoustic properties','Identity and behavior','Sound scenes','Reference matching'];
    const format=(x,r)=>x==null?'—':['accuracy','f1','macro_f1','band_iou'].includes(r.metric)?pct(x):Number(x).toFixed(r.metric==='cider_x100'?3:2);
    const compare={ahead:'Ahead',behind:'Behind',tie:'Tie',unpublished:'—',pending:'Pending'};
    const details={
        language:'This set includes the calibrated physical estimate for SNR regression and a Glimmer-built species dictionary for animal presence. Every row names the component used.',
        initial:'These are the first primary methods by task family, including standalone instruments and species classifiers.',
        control:'Fixed controls use simpler signals or direct arithmetic. Some controls still use Glimmer with a different input. They were chosen per task family before the remaining results were opened.'
    };
    main.innerHTML=`<div class="sectionhead"><h2>All released tasks</h2>
     <p>Compare the fixed method sets with published NatureLM-audio scores. Expand a row for the exact method, uncertainty and sample count. The rotation study is separate. Each tier uses different procedures.</p></div>
     <div class="stack"><div class="line filterbar"><label>Method set<select id="arm">${Object.entries(procedures).map(([k,s])=>`<option value="${k}">${s}</option>`).join('')}</select></label>
     <label>NatureLM comparison<select id="reference"><option value="specialist">Tier specialists</option><option value="v1.1">General v1.1</option><option value="v1.0">General v1.0</option><option value="strongest">Best per task</option></select></label>
     <label>Task group<select id="tier"><option value="all">All tiers</option>${tierNames.slice(1).map((v,i)=>`<option value="${i+1}">T${i+1} · ${v}</option>`).join('')}</select></label></div>
     <div><h3 id="outcome" aria-live="polite"></h3><p class="small" id="definition"></p></div>
     <div class="data-panel"><div class="scoreline result-head"><span>Task</span><span class="metric">Metric</span><span>Local</span><span>Paper</span><span>Result</span></div><div id="body"></div></div>
     <p class="small">The comparison uses the precision printed in the paper. Lower mean absolute error (MAE) is better. Other metrics favor higher scores. A dash means the paper gives no score for that model. Task counts ignore the size of each difference. The best-per-task comparison takes the strongest reported value across these three columns.</p></div>`;
    function draw(){
        const arm=one('#arm').value,tier=one('#tier').value,reference=one('#reference').value;
        const matching=rows.filter(r=>tier==='all'||r.tier===Number(tier));
        const count=k=>matching.filter(r=>(r.refs[reference]?.[arm]||'unpublished')===k).length;
        const pending=matching.filter(r=>r[arm]==null).length;
        one('#definition').textContent=details[arm];
        one('#outcome').textContent=[count('ahead')+' ahead',count('behind')+' behind',count('tie')+' tied',count('unpublished')+' without a target',...(pending?[pending+' pending']:[])].join(' · ');
        let last=0;
        one('#body').innerHTML=matching.map(r=>{
            const m=r[arm],ref=r.refs[reference],status=ref?.[arm]||'unpublished';
            const style=status==='ahead'?'good':status==='behind'?'less':'quiet';
            const heading=last===r.tier?'':`<h4 class="grouplabel">Tier ${r.tier} · ${tierNames[r.tier]}</h4>`;
            last=r.tier;
            const interval=m?.ci95?`<p>Approximate 95% interval ${format(m.ci95[0],r)} to ${format(m.ci95[1],r)} for this method.</p>`:'';
            const units=`${metrics[r.metric]} · ${r.lower?'lower':'higher'} is better`;
            const count=`${m?.scored??r.n} scored of ${r.n} released${r.table_n!=null&&r.table_n!==r.n?' · '+r.table_n+' listed in the paper':''}`;
            return `${heading}<details class="score">
                <summary class="scoreline"><span class="name">${safe(r.name)}</span><small class="metric" style="text-align:right">${metrics[r.metric]} ${r.lower?'↓':'↑'}</small>
                <b>${format(m?.value,r)}</b><b class="quiet">${format(ref?.value,r)}</b><b class="${style}">${compare[status]}</b></summary>
                <div class="score-body"><p>${units}</p><p>${count}</p>${interval}
                ${ref?`<p>Paper column · ${safe(ref.source)}${ref.parsed==null?'':' · '+pct(ref.parsed)+' parsed'}</p>`:''}
                ${m?`<p>Method <span class="mono">${safe(m.method)}</span></p><p class="mono quiet">${safe(m.file)}</p>`:''}
                <p class="mono quiet">${safe(r.task)}</p></div></details>`;
        }).join('')
    }
    one('#tier').onchange=draw;one('#arm').onchange=draw;one('#reference').onchange=draw;draw();
}
go(panels[0][0]);
})();
