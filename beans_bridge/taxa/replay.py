"""Rebuild and grade the four presence questions from the offline record.

No language model or feature extractor is imported. NumPy and SciPy suffice.
"""
import csv
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re

for label in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[label]='1'

import numpy as np
from scipy.special import expit,logit

BASE = Path(__file__).resolve().parent.parent
P = BASE/'taxa'
PRIOR = np.array([1367553,55051,15389,63366])/1542778
NAMES = ('Aves','Amphibia','Mammalia','Insecta')


def read(name):
    return json.loads((BASE/name).read_text())


def records(name):
    with (BASE/name).open() as f:
        yield from map(json.loads,f)


def choices():
    names = read('catalog/names.json')
    z = {}
    for r in records('catalog/dictionary/answers.jsonl'):
        k = int(r['key'])
        assert k not in z and r['symbols']==list('ABCDE') and r['top']=='ABCDE'[np.argmax(r['logits'])]
        z[k]=r['logits'][:4]
    assert len(z)==len(names)==14795
    grouped = defaultdict(list)
    for i,name in enumerate(names):
        if re.fullmatch('[A-Z][a-z]+ [a-z]+',name):
            grouped[name.split()[0]].append(i)
    matrix = np.zeros((len(names),4),float)
    for members in grouped.values():
        decision = np.argmax(np.mean([z[i] for i in members],axis=0))
        matrix[members,decision]=1
    print('Dictionary',len(grouped),'genera from',int(matrix.sum()),'two-part names')
    return matrix


def posterior(matrix,mass):
    # Codes are rounded down. Every remaining bit of mass might belong
    # to one of the four groups, up to the quantization bound per channel.
    with np.load(BASE/'sparse/posterior.npz') as data:
        levels = data['bits']
        empty = data['empty']
        assert len(levels)==3733
        limits = np.zeros_like(mass,dtype=bool)
        residual = 0.
        for b in np.unique(levels):
            loc = np.flatnonzero(levels==b)
            x = data[str(b)].astype(float)
            scale = 2.**(-float(b))
            assert x.shape==(len(loc),len(matrix))
            lower = (x @ matrix)*scale
            budget = ((~empty[loc]).astype(float)-x.sum(1)*scale)[:,None]
            assert np.all(budget>=-1e-12)
            upper = lower+np.minimum(budget,matrix.sum(0)*scale)
            assert (mass[loc]>=lower-1e-12).all() and (mass[loc]<=upper+1e-12).all()
            assert ((mass[loc]-lower).sum(1)<=budget.ravel()+1e-12).all()
            residual=max(residual,float(np.max(upper-lower)))
            limits[loc] = (lower>PRIOR+1e-12)|(upper<PRIOR-1e-12)
    print('Posterior intervals contain',mass.size,'of',mass.size,'group masses. Max width',round(residual,7))
    print('Threshold decisions fixed by these intervals alone',int(limits.sum()),'of',limits.size)
    return limits


def encoding(mass,cfg,vectors,moved):
    count,w,_,slope,gain = map(int,cfg.split('-'))
    tags = vectors[w].astype(float)
    words = np.roll(tags[:4],-1,axis=0) if moved else tags[:4]
    x = expit(slope*(logit(np.clip(mass,1e-10,1-1e-10))-logit(PRIOR)))
    if count==4:
        order = sha256(np.asarray(mass,dtype='<f8').tobytes()).digest()
        ids = np.argsort([order[i:i+8] for i in range(0,32,8)],kind='stable')
        signal = words*x[:,None]+tags[4]*(1-x[:,None])
        return signal[ids].astype('f')
    v = x@words+np.prod(1-x)*tags[4]
    return (v*5.131447792053223*gain/np.linalg.norm(v)).astype('f')[None]


def choose(k,arms):
    def rank(tag):
        return sha256(('bridge.1/'+tag).encode()).hexdigest()
    pair = sorted(arms,key=lambda t:rank('group-order/'+k+str(t)))[:2]
    letters = sorted('ABCD',key=lambda t:rank('group-letters/'+k+t))
    return pair,''.join(letters)


def main():
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled')
    priors = read('taxa/probabilities.json')
    order = sorted(priors)
    mass = np.stack([priors[k] for k in order])
    assert mass.shape==(3733,4) and np.all((mass>=0)&(mass<=1))
    matrix = choices()
    certified = posterior(matrix,mass)
    with np.load(P/'boundary.npz') as extra:
        ix = extra['index']
        np.testing.assert_array_equal(ix,np.flatnonzero(~certified.all(1)))
        values = extra['values']
        assert values.shape==(len(ix),len(matrix)) and (values>=0).all()
        np.testing.assert_allclose(values.sum(1),1,rtol=0,atol=3e-12)
        computed = values@matrix
        np.testing.assert_allclose(computed,mass[ix],atol=3e-12,rtol=0)
        np.testing.assert_array_equal(computed>PRIOR,mass[ix]>PRIOR)
        print('Recomputed remaining decisions from',len(ix),'higher-precision rows')
    cfg = read('taxa/choice.json')
    pilots = defaultdict(list)
    for x in records('taxa/artificial.jsonl'):
        name,pattern,j=x['key']
        i = int(pattern[j])
        pilots[name].append([x['first']==i,np.exp(x['logits'][i]-x['lognorm'])])
    assert len(pilots)==24 and all(len(b)==128 for b in pilots.values())
    for name,n in [('four','4'),('one','1')]:
        winner=min((t for t in pilots if t.startswith(n)),key=lambda t:(*-np.mean(pilots[t],0),t))
        assert winner==cfg[name]
    with (BASE/'sparse/episodes.csv').open() as f:
        labels = list(csv.DictReader(f))
    grouped = defaultdict(lambda:defaultdict(list))
    for r in labels:
        grouped[r['audio']][NAMES.index(r['group'])].append((r['id'],int(r['gold'])))
    assert len(labels)==4940 and set(grouped)==set(order)
    logs = {tuple(r['key']):r for r in records('taxa/responses.jsonl')}
    assert len(logs)==17114
    tags = np.load(P/'tags.npy',allow_pickle=False)
    table = defaultdict(list)
    joint = []
    mismatched = defaultdict(int)
    for idx,k in enumerate(order):
        m = mass[idx]
        checks = {}
        for name in ['four','one','moved']:
            method = cfg['one' if name=='one' else 'four']
            x = encoding(m,method,tags,name=='moved')
            checks[name]=sha256(x.tobytes()).hexdigest()
        slots = {}
        for t,qs in grouped[k].items():
            for uid,correct in qs:
                outputs = {}
                scores = {}
                for name in checks:
                    r = logs.pop((uid,name))
                    assert slots.setdefault(name,r['slots'])==r['slots']
                    if checks[name]!=r['slots']:
                        mismatched[name]+=1
                    z = r['logits']
                    scores[name] = z[1]-z[0]
                    a = int(z[1]>z[0])
                    assert r['choices'][a]==r['top'] and ('No','Yes')[a]==r['piece'] and r['first']==a
                    if name=='four':
                        assert r['stopped'] and r['second'] in (200001,200008)
                    outputs[name]=a
                outputs.update(average=int(scores['four']+scores['one']>0),arithmetic=int(m[t]>PRIOR[t]))
                table[t].append({arm:p==correct for arm,p in outputs.items()})
        if len(grouped[k])>=2:
            (a,b),code=choose(k,grouped[k])
            assert all(len({r[1] for r in grouped[k][t]})==1 for t in (a,b))
            truth = [(1,0),(0,1),(1,1),(0,0)].index((grouped[k][a][0][1],grouped[k][b][0][1]))
            decisions=[]
            for tag,delta in [('route',0),('shift',1)]:
                r=logs.pop((k,tag))
                assert r['slots']==slots['four'] and r['top']==r['choices'][r['first']]
                assert r['piece']=='ABCD'[r['first']]
                decisions.append(code.index('ABCD'[(r['first']-delta)%4]))
            joint.append([decisions[0]==truth,decisions[1]==truth,decisions[0]==decisions[1]==truth,
                          decisions[0]==decisions[1]])
    assert not logs and len(joint)==1147
    if mismatched:
        raise ValueError('Float32 signal digests differ on this installation '+str(dict(mismatched)))
    print('Matched every signal digest for',len(labels),'recording questions and',len(joint)*2,'extra prompts')
    for arm in ['four','one','moved','average','arithmetic']:
        good = [[row[arm] for row in table[j]] for j in range(4)]
        expected = read('taxa/offset.json')[arm]
        rates = [np.mean(v) for v in good]
        assert sum(map(sum,good))==expected['correct']
        np.testing.assert_allclose(rates,[g['score'] for g in expected['groups']],atol=1e-12,rtol=0)
        print(f'{arm:12s}',sum(map(sum,good)),'of 4940. Task mean',round(float(np.mean(rates)),6))
    print('Two-group questions, reassigned, both right, same outcome',np.sum(joint,axis=0))
    np.testing.assert_array_equal(np.sum(joint,axis=0),[1005,1010,951,1018])


if __name__=='__main__':
    main()
