function rotation(x){
    const data=dossier.rotation, row=dossier.animals.examples[x.index];
    const controls={random:'Random frame',rigid:'Word frame',spun:'Same word span',remap:'Relabel',broken:'Turn query'};
    const hints={
        random:'All five inputs are in random coordinates. The nearest reference is the one with the largest cosine.',
        rigid:'All five vectors turn together toward four unrelated words. Every cosine stays fixed. Only their orientation inside Glimmer changes.',
        spun:'A common random turn keeps the five vectors in the same three-dimensional word space. They lose the specific alignment to the words.',
        remap:'Every example has a new answer letter. The vectors are byte-for-byte identical to the word frame. Does the answer still point to the same clip?',
        broken:'Only the query is turned. Its length stays fixed, but it no longer has the same relationship to the examples.'
    };
    const summaries=[['Random frame',data.all.random.right,'before'],['Word frame',data.all.rigid.right,'after'],
        ['Direct cosine',data.base,'cosine']];
    const sounds=row.audio.map((src,i)=>[i===4?'Query':'Clip '+(i+1),src,i===4?'The fifth sound is the one to match.':'Reference '+(i+1)+' of 4.']);
    const g=data.gain;
    const pp=x=>(100*x).toFixed(1);
    const high=`<div class="sectionhead"><h2>Same sounds, different coordinates</h2>
        <p>Glimmer gets four labeled clips, then a fifth clip to match. It can answer with any token. Only the correct letter followed by an immediate stop counts.</p></div>
        <div class="box rollup"><div class="stack"><h3>Accuracy on ${data.n} four-way questions</h3>
          <div class="rows">${summaries.map(([name,n,c])=>`<div>${name}</div>
            <div class="track ${c}"><i style="width:${100*n/data.n}%"></i></div><span><b>${pct(n/data.n)}</b></span>`).join('')}</div>
          <p class="small">The mark at 25% shows chance. Each task contributes 200 trials.</p></div>
          <div class="stack"><div><div class="rise">+${pp(g.mean)} points</div>
          <div class="small">Paired 95% interval of ${pp(g.ci95[0])} to ${pp(g.ci95[1])} points</div></div>
          <p>The rotation fixed ${g.plus} errors and introduced ${g.minus}. Glimmer then matched the cosine decision in ${data.all.rigid.agrees} of ${data.n} trials.</p></div></div>`;
    const proof=data.proof;
    const bound=details('Could a fixed preference for a letter explain this?',`<div class="twocol proof">
      <div class="stack"><h3>A pair of incompatible answers</h3>
        <p>Two questions use the same prompt and the same label order. The first needs B and the second needs C. Try increasing C’s score by the same amount on both. This calculation uses Glimmer’s recorded scores in the random frame.</p>
        <label for="boost">Boost for C relative to B &nbsp; <b id="amount"></b></label>
        <input id="boost" type="range" min="0" max="2.50" step=".01" value="0">
        <div class="scale"><span>0</span><span>2.50 logit units</span></div>
        <div id="constraint" aria-live="polite"></div></div>
      <div class="stack"><h3>Every adjustment leaves an error</h3>
        <p>To let B win, the boost must be at most ${proof.scores[0].toFixed(3)}. To let C win, it must be at least ${proof.scores[1].toFixed(3)}. Only these two letters are shown. The other choices can make the task harder.</p>
        <p>The word orientation answered both questions correctly. Across ${proof.n} questions after removing two exact repeats, we found ${proof.conflicts} pairs with incompatible requirements. Each question appears in at most one pair.</p>
        <p><b>That caps any fixed adjustment at ${proof.ceiling} correct. The word orientation got ${proof.word}.</b> The bound allows different adjustments by task and label order. It covers fixed additive preferences for letters or positions.</p></div></div>`);
    main.innerHTML=high+bound+`<div class="line between casebar" id="casebar"></div>
    <div class="turn"><div class="stack"><div class="box stack"><h3>Listen to the five sounds</h3>
        ${playback(sounds)}
        <div>${labelPair('Released answer','Clip '+(row.truth+1))}${labelPair('Direct cosine in either frame','Clip '+(row.nearest+1))}</div></div>
        <div class="small">These ${data.examples.length} sets of clips cover gains, losses and unchanged outcomes in the projection study. The first set here illustrates a gain after rotation. Playback level is normalized.</div></div>
      <div class="box stack"><h3>Change the input to Glimmer</h3>
        <div class="segment">${Object.keys(data.all).map(k=>`<button type="button" data-turn="${k}">${controls[k]}</button>`).join('')}</div>
        <p id="explain" class="small turn-note"></p><div id="answers"></div>
        <div id="verdict" class="inset" aria-live="polite"></div>
        <div id="trial-note" class="small"></div>
        ${details('See the user question',`<pre class="words mono" id="trial-prompt"></pre><p>Each [sound] stands for one injected vector. The bracketed words were never text in the prompt.</p>`)}
      </div></div>
      <div class="spacer"></div>
      ${details('What reaches the model?',`<p>Each clip is represented by five frozen encoders, including the species-supervised Perch. We use the four examples to set the origin and project the query into the space they span. This removes the part of the query that cannot affect the nearest example. The projection already makes matching easier.</p>
        <p>We turn the configuration toward Glimmer’s input vectors for lake, salt, rope and tank. The pairing depends only on a hash of each example’s acoustic features. The words themselves are absent from the question. The rotation preserves every pairwise cosine of the projected vectors. A different task in the projection tab varies the amount of compression.</p>
        <p>Each condition uses the same frozen local model. Both the random and word frames produced ${data.n} complete letters. The interval resamples ${data.groups} query identities 9,999 times. Shared references, earlier attempts and pretraining overlap limit generalization.</p>`)}
      ${details('Recording IDs',`<p class="mono">${safe(row.id)}</p>`+row.source.map((s,j)=>`<p class="mono">${j===4?'Query':'Clip '+(j+1)} · ${safe(s)}</p>`).join(''))}`;
    function changeBias(){
        const amount=one('#boost').valueAsNumber;
        one('#amount').textContent='+'+amount.toFixed(2);
        one('#constraint').innerHTML=proof.scores.map((d,i)=>{
            const target=i===0?'B':'C', best=d>amount?'B':'C';
            return labelPair(`${proof.ids[i]} · needs ${target}`,result(best+' ahead',target+' ahead'));
        }).join('');
    }
    one('#boost').oninput=changeBias;changeBias();
    audition(sounds,4);
    function show(k){
        const t=x.turns[k], a=data.all[k];
        one('#explain').textContent=hints[k];
        one('#answers').innerHTML=`<table><thead><tr><th>Clip</th><th>Label</th><th>Cosine</th><th>Letter probability</th></tr></thead>
          <tbody>${t.prob.map((p,j)=>`<tr><td>${j+1} ${j===row.truth?'✓':''}</td>
          <td><span class="letter ${t.p===j?'selected-letter':''}">${t.order[j]}</span></td>
          <td>${t.cosine[j].toFixed(3).replace('-','−')}</td>
          <td class="${t.p===j?'hot':''}">${pct(p)}<span class="track"><i style="width:${p*100}%"></i></span></td></tr>`).join('')}</tbody></table>`;
        const choice=t.p<0?'No complete reply':`${safe(t.word)} → ${result('Clip '+(t.p+1),'Clip '+(row.truth+1))}`;
        one('#verdict').innerHTML=`<div class="big">${choice}</div><div class="small">${a.right} of ${data.n} correct in this setting · ${a.complete} complete replies</div>`;
        one('#trial-note').textContent='The check marks the true clip. Probabilities use the whole vocabulary. Cosine is shown here for comparison and was never printed in the question.';
        one('#trial-prompt').textContent='Classify the last item by matching it to one of the four examples.\n'+
            [...t.order].map(s=>' [sound] '+s).join('\n')+'\n [sound]\nGive the label of the most similar example. Output exactly one of A, B, C, D.';
        all('[data-turn]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.turn===k)));
    }
    all('[data-turn]').forEach(b=>b.onclick=()=>show(b.dataset.turn));
    show('rigid');
}
