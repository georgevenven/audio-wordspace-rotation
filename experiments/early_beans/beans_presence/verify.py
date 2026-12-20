"""Independent checks on original audio, raw prompt contents, response alignment and counts."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys,csv,json,re
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.stats import hypergeom

ROOT=Path(__file__).resolve().parent
T=ROOT/'transfer'
tasks=['bird-presence','amphibian-presence']
modes={'neural':'m47','mel':'h54','direct':'c29','combined':'w83','swapped':'r16'}
def read(path):return json.loads(path.read_text())
def csvrows(path):return list(csv.DictReader(path.open()))
def decode(code):
    lines=(ROOT/'responses'/f'{code}.txt').read_text().splitlines()
    assert [l[:2] for l in lines]==[str(g).zfill(2) for g in range(1,41)]
    assert all(re.fullmatch('[0-9]{2} [01]{5} [01]{5}',line) for line in lines)
    return ''.join(line[3:].replace(' ','') for line in lines)

def verify_audio(meta):
    audio=set(); files=set(); keys=set(); identities=set()
    allspecies=[]
    for folder in [ROOT,T]:
        rows=read(folder/'manifest.json')
        assert len(rows)==400
        species=set()
        for r in rows:
            q=meta[r['id']]
            assert q['task']==r['task'] and q['audio_paths']==[r['path']]
            p=folder/'cache'/Path(r['path']).name
            dig=sha256(p.read_bytes()).hexdigest()
            assert dig==p.stem
            files.add(dig)
            with sf.SoundFile(p) as f:
                wave=f.read(f.samplerate*10,always_2d=True,dtype='float32').mean(1)
                audio.add(sha256(wave.tobytes()).hexdigest())
            keys.add(q['source_audio_ids'][0]);identities.add(q['source_file_paths'][0])
            species.add(json.loads(q['metadata'])['species'])
        allspecies.append(species)
    assert not allspecies[0]&allspecies[1]
    assert len(audio)==len(files)==len(keys)==len(identities)==800
    print(len(files),'distinct released files and first ten seconds.',*[len(s) for s in allspecies],'species with no overlap.')

def primary(meta):
    manifest=read(ROOT/'manifest.json');cards=read(ROOT/'cards.json');donors=read(ROOT/'donors.json')
    details=csvrows(ROOT/'predictions.csv');gold=[int(meta[r['id']]['messages'][1]['content']=='Yes') for r in manifest]
    assert len(manifest)==len(cards)==len(donors)==len(details)==400
    assert [r['id'] for r in manifest]==[c['id'] for c in cards]==[r['id'] for r in details]
    assert all(i!=j and donors[j]==i and manifest[i]['task']==manifest[j]['task'] and manifest[i]['source']==manifest[j]['source'] for i,j in enumerate(donors))
    summary=read(ROOT/'summary.json')
    for mode,code in modes.items():
        lines=(ROOT/'inputs'/f'{code}.txt').read_text().splitlines()
        groups=[s for s in lines if s.startswith('Group ')]
        evidence=[s for s in lines if re.match(r'^\d+ ',s)]
        assert len(groups)==40 and len(evidence)==400
        assert not any(t in '\n'.join(lines) for t in ['.wav','beans_next_','xeno-canto','inaturalist'])
        pred=decode(code)
        for i,s in enumerate(evidence):
            row=details[i]
            q=meta[row['id']]
            assert q['messages'][0]['content'].endswith(groups[i//10][11:]+' Answer Yes or No.')
            n,payload=s.split(' ',1)
            assert int(n)==1+i%10 and int(row['gold'])==gold[i] and row[mode]==pred[i]
            if mode=='swapped':expected=cards[donors[i]]['neural']
            elif mode=='combined':expected=' | '.join(dict.fromkeys([cards[i]['direct'],cards[i]['neural']]))
            else:expected=cards[i][mode]
            assert payload==expected
        for j,task in enumerate(tasks):
            sub=details[j*200:(j+1)*200]
            assert Counter((r['source'],r['gold']) for r in sub)=={(src,v):size for src,size in [('inaturalist',80),('xeno-canto',20)] for v in '01'}
            report=summary[task]['scores'][mode]
            assert sum(r[mode]==r['gold'] for r in sub)==report['hits']
            assert sum(r[mode]==r['gold']=='1' for r in sub)==report['TP']
            if mode=='neural':
                dist=np.array([1.])
                for src in ('inaturalist','xeno-canto'):
                    a=[r for r in sub if r['source']==src]
                    n=len(a); m=sum(r[mode]=='1' for r in a)
                    x=np.arange(n//2+1)
                    law=hypergeom.pmf(x,n,m,n//2)
                    by_hit=np.zeros(n+1)
                    for z,prob in zip(x,law):
                        if prob:by_hit[n//2-m+2*z]=prob
                    dist=np.convolve(dist,by_hit)
                prob=dist[abs(np.arange(201)-100)>=abs(report['hits']-100)].sum()
                assert np.isclose(prob,report['p_conditional'],atol=1e-11)
            if mode=='swapped':
                correct=sum(pred[donors[i]]==details[i]['neural'] for i in range(200*j,200*(j+1)))
                assert correct==summary[task]['donor_agreement']
    print('Verified 2,000 binary predictions, all acoustic rows, source counts, donor recovery and conditional p-values.')

def secondary(meta):
    reports=read(T/'summary.json')
    labels=decode('m47')
    rules=csvrows(T/'rules.csv')
    results=csvrows(T/'predictions.csv')
    bank=csvrows(ROOT/'predictions.csv')
    for task in tasks:
        train={r['id']:labels[i] for i,r in enumerate(bank) if r['task']==task and r['silent']=='False'}
        z=np.load(T/f'{task}.npz')
        assert list(train)==list(z['ref_ids'])
        q=[r for r in results if r['task']==task]
        assert [r['id'] for r in q]==z['ids'].tolist()
        assert len(set(r['species'] for r in q))==len(q)==200
        y=np.array([int(meta[r['id']]['messages'][1]['content']=='Yes') for r in q])
        assert y.sum()==100 and np.array_equal(y,[int(r['gold']) for r in q])
        assert all(meta[r['id']]['source_datasets']==['inaturalist'] for r in q)
        A=np.load(ROOT/'vectors.npz');B=np.load(T/'vectors.npz')
        base=A['neural'][np.isin(A['ids'],list(train))].astype(float)
        query=B['neural'][np.isin(B['ids'],list(z['ids']))].astype(float)
        mean=base.mean(0); w=np.sqrt(np.array([.50,.24,.13,.13]))[None,:,None]
        def flatten(data):
            v=data-mean
            return (w*v/np.maximum(1e-9,np.linalg.norm(v,axis=-1,keepdims=True))).reshape(len(v),-1)
        x=flatten(base);test=flatten(query)
        labels_task=np.array(list(train.values()))=='1'
        direction=x[labels_task].mean(0)-x[~labels_task].mean(0)
        assert np.allclose(test@direction,[float(r['margin']) for r in q],atol=1e-8)
        assert sum((test@direction>0)==y)==reports[task]['scores']['neural']['hits']
        assert sum(r['rule']==str(int(r['family']=='varied notes' if task=='bird-presence' else 0<int(r['hz'])<5400)) for r in rules if r['task']==task)==200
    print('Recomputed all transfer margins using a difference of class means in concatenated feature space.')

if __name__=='__main__':
    table=pq.read_table(ROOT.parent/'beans_crow/cache/metadata.parquet',filters=[('task','in',tasks)])
    meta={r['id']:r for r in table.to_pylist()}
    primary(meta);secondary(meta);verify_audio(meta)
