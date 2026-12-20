"""Independently verify the portable experiment bundle with Python 3.10+ only."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run without optimization to enable the consistency checks")

def read(p):
    return json.loads((ROOT/p).read_text(encoding='utf8'))

def rows(p):
    with (ROOT/p).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def hashes(p):
    for line in (ROOT/p).read_text().splitlines():
        digest,file = line.split('  ',1)
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest() == digest, file

def grid(encoder,which):
    # Parse just the small numeric decile arrays, without numpy or pickle.
    with zipfile.ZipFile(ROOT/'state'/(encoder+'.npz')) as z:
        x = z.read(which+'.npy')
    assert x[:8]==b'\x93NUMPY\x01\x00'
    offset = 10+int.from_bytes(x[8:10],'little')
    meta=ast.literal_eval(x[10:offset].decode('ascii'))
    assert meta == {'descr':'<i8','fortran_order':False,'shape':(480,8)}, meta
    vals=list(struct.iter_unpack('<8q',x[offset:]))
    assert len(vals)==480 and all(min(v)>=0 and max(v)<=9 for v in vals)
    return vals

def check_inputs(tag,desc,audit,request,manifest,facts):
    prompt=(ROOT/'inputs'/(tag+'.txt')).read_text()
    assert len(prompt)==desc['characters'] and len(prompt.strip())==audit['prompt_chars']
    assert audit['model']==request['model']=='gpt-6.3-astra'
    assert audit['reasoningEffort']==request['reasoning']=='low'
    assert audit['serviceTier']==request['tier']=='default'
    assert audit['status']==request['status']=='completed'
    assert request['sameReply'] and request['taskMatches'] and audit['prompt_match']
    assert audit['commands']==audit['runCount']==1 and audit['other_tools']==0
    assert audit['command'].endswith('/inputs/'+tag+".txt'")
    assert not re.search(r'songmae|perch|[.]wav|inaturalist|beans_next',prompt,re.I)
    chunks=prompt.split('\nGroup ')[1:]
    assert len(chunks)==48
    evidence=[]
    for i,block in enumerate(chunks):
        header,*body=block.strip().splitlines()
        assert header[:2]==f'{i+1:02d}' and len(body)==10
        assert manifest[10*i]['task'].split('-')[0] in header.lower()
        for j,line in enumerate(body):
            idx,s=line.split('  ',1)
            assert int(idx)==j+1
            evidence.append(s)
    if desc['mode']=='raw':
        assert evidence==[' '.join(map(str,v['direct'])) for v in facts[:480]]
    else:
        cells=[[] for _ in range(480)]
        for mode in desc['mode']:
            letters={'A':'HTKUVFRS','B':'BJEPLMNX'}[mode]
            for i,v in enumerate(grid(desc['encoder'],mode)):
                cells[i].append(' '.join(letter+str(d) for letter,d in zip(letters,v)))
        assert evidence==[' | '.join(v) for v in cells]
    answer=(ROOT/'responses'/(tag+'.txt')).read_text()
    # One response contains two zero-width spaces. The frozen decoder ignores formatting characters.
    clean=''.join(x for x in answer if unicodedata.category(x)!='Cf')
    lines=clean.splitlines()
    assert len(lines)==audit['lines']==48
    ratings=[]
    for i,line in enumerate(lines):
        assert re.fullmatch(fr'{i+1:02d} [0-9]{{5}} [0-9]{{5}}',line)
        ratings.extend(map(int,line[3:].replace(' ','')))
    return ratings

def auc(rows,k):
    pos=[int(r[k]) for r in rows if r['gold']=='1']
    neg=[int(r[k]) for r in rows if r['gold']=='0']
    return statistics.mean((a>b)+.5*(a==b) for a in pos for b in neg)

def check_stats(table,method,summary):
    test=[r for r in table if r[method]!='']
    expected=summary['methods'][method]
    rate=method+'_rating' if method!='pitch' else 'pitch'
    aucs=[]
    for task in [None]+summary['tasks']:
        sub=test if task is None else [r for r in test if r['task']==task]
        spec=expected if task is None else expected['by_task'][task]
        if not sub:
            assert spec is None
            continue
        y=[int(r['gold']) for r in sub]
        p=[int(r[method]) for r in sub]
        n=len(y)
        assert set(p)<={0,1} and sum(y)==n//2
        tp=sum(a==b==1 for a,b in zip(y,p))
        tn=sum(a==b==0 for a,b in zip(y,p))
        assert (tp,tn,n,sum(y),sum(p),tp+tn)==tuple(spec[x] for x in ('tp','tn','n','p','yes','hits'))
        assert spec['valid']==n and spec['accuracy']==(tp+tn)/n
        assert spec['sensitivity']==tp/(n//2) and spec['specificity']==tn/(n//2)
        result=auc(sub,rate)
        assert math.isclose(spec['auc'],result)
        if task:
            aucs.append(result)
    assert math.isclose(expected['mean_auc'],statistics.mean(aucs))

def main():
    for fn in ['locked.sha256','responses.sha256','blind.sha256','findings.sha256']:
        hashes(fn)
    batches=read('batches.json')
    audit=read('audit.json')
    requests={r['tag']:r for r in read('requests.json')['settings']}
    manifest=read('manifest.json')
    facts=read('facts.json')
    stats=read('summary.json')
    scored=rows('scored.csv')
    blind=rows('blind.csv')
    assert len({r['digest'] for r in facts})==len({r['path'] for r in facts})==len(facts)==608
    assert len(scored)==len(blind)==len(manifest)==len({q['id'] for q in manifest})==480
    assert [q['path'] for q in facts]==[r['path'] for r in manifest]+read('reference.json')
    assert set(batches)==set(audit)==set(requests) and len(batches)==8
    assert len({q['species'] for q in scored})==stats['species']==270
    assert len({q['source'] for q in scored})==1 and scored[0]['source']=='inaturalist'
    for i,(r,q,s) in enumerate(zip(scored,manifest,blind)):
        assert r['task']==stats['tasks'][i//120]
        assert all(r[k]==v for k,v in q.items()) and all(r[k]==v for k,v in s.items())
        assert bool(int(r['gold']))==(r['taxon']==['Aves','Amphibia','Insecta','Mammalia'][i//120])
        if i<240:
            assert bool(int(r['pitch']))==((facts[i]['direct'][1]>=2000)==(i<120))
        else:
            assert r['pitch']==''
    for tag,desc in batches.items():
        reply=check_inputs(tag,desc,audit[tag],requests[tag],manifest,facts)
        method=desc['encoder']+{'raw':'','A':'_d','B':'_c','AB':'_both'}[desc['mode']]
        assert len(reply)==480
        for t,r in zip(reply,scored):
            assert t==int(r[method+'_rating']) and (t>4)==bool(int(r[method]))
        check_stats(scored,method,stats)
    check_stats(scored,'pitch',stats)
    for key,s in stats['contrasts'].items():
        a,b=key.split('-vs-')
        delta=[int(r[a]==r['gold'])-int(r[b]==r['gold']) for r in scored]
        assert delta.count(1)==s['gained'] and delta.count(-1)==s['lost']
        assert math.isclose(sum(delta)/480,s['delta'])
    diag=read('diagnostics.json')['matched_one_semitone']
    pairs=0
    used=set()
    for idx,t in enumerate(stats['tasks']):
        rg=range(idx*120,idx*120+120)
        hz=lambda i:facts[i]['direct'][1]
        valid=[(i,j) for i in rg for j in rg if scored[i]['gold']=='1' and scored[j]['gold']=='0'
               and max(hz(i),hz(j))<=min(hz(i),hz(j))*2**(1/12)]
        pairs+=len(valid)
        used.update(i for p in valid for i in p)
        assert diag['by_task'][t]['n_pairs']==len(valid)
        for k,val in diag['by_task'][t]['auc'].items():
            get=lambda i:int(scored[i][k+'_rating'])
            assert math.isclose(val,statistics.mean((get(i)>get(j))+.5*(get(i)==get(j)) for i,j in valid))
    assert pairs==diag['n_pairs'] and len(used)==diag['n_files']
    p=rows('pitch_shift.csv')
    assert len(p)==480
    z=read('embedding_checks.json')
    synth=read('synthetic_scores.json')
    for enc in synth:
        assert sum(float(r[enc+'_edited'])>float(r[enc+'_original']) for r in p)==z[enc]['real_pitch_up']
        assert [sum(v>u for u,v in q) for q in synth[enc]]==z[enc]['matched_synthetic_correct']
    print('Verified all 8 prompts, 3840 ratings, 240 baseline decisions and 11 paired comparisons.')
    print('Reproduced all task accuracies, confusion counts and AUROCs, plus',pairs,'frequency-matched pairs.')
if __name__=='__main__':
    main()
