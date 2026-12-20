"""Run the same Glimmer readout after a reference-only projection."""
from sample import *
from carrier import CODES,Reader
from play import Compass,board,relabel

ALL=['s100','s101','s102','quarter','broken','residual']
METHODS={'beans':ALL+['cycle','triple','r0','r1','r2','r3'],
         'speech':ALL+['map','remap','map_broken','map_residual']}
COUNT={'beans':640,'speech':1639}

def setup(study):
    for root,tag in [(Z,'audit'),(B,'simulation-inputs'),(B,'selection'),(B,'inputs'),(J,'inputs')]:
        check(root/(tag+'.sha256'))
    freeze(Z/'inputs.sha256',[Z/'audit.sha256',J/'inputs.sha256',B/'inputs.sha256',Z/'grade.py',Path(__file__)])
    return {k:v['options'] for k,v in jread(B/'selection.json')['chosen'].items()}

def rows(study):
    for g,k,x,basis in samples():
        if (g=='speech')!=(study=='speech'):continue
        yield g,k,x,basis

def variants(x,basis,study):
    projected=change(x,'span',basis)
    for arm in METHODS[study]:
        v=projected
        if arm=='quarter':v=change(x,'quarter',basis)
        if arm in ['residual','map_residual']:v=change(x,'residual',basis)
        seed=int(arm[1:]) if arm in ALL[:3] else 100
        rotation=1 if arm=='cycle' else 0
        if arm in ['r0','r1','r2','r3']:
            rotation=int(arm[1]);seed=201+rotation
        if rotation:v=np.vstack([np.roll(v[:4],rotation,0),v[-1:]])
        yield arm,v,seed,rotation

def stored(study):
    dest=Z/(study+'.jsonl')
    records={}
    if dest.exists():
        for row in map(json.loads,dest.read_text().splitlines()):
            k=tuple(row['key'])
            assert k not in records and row['top']==CODES[np.argmax(row['logits'])]
            records[k]=row
    return records
def verify(study):
    records=stored(study)
    valid=set()
    for g,k,x,basis in rows(study):
        for arm,z,seed,rotation in variants(x,basis,study):
            key=g,k,arm
            if key not in records:continue
            item=records[key]
            assert item['signal_sha']==H(np.ascontiguousarray(z,dtype='f').tobytes())
            assert item['seed']==seed and item['rotation']==rotation
            valid.add(key)
    assert valid==set(records)
    return records

def reference_hashes(study):
    # Retain digests only. Never show even a baseline answer to this experiment.
    folder=B if study=='beans' else J
    name='predictions' if study=='beans' else 'answers'
    check(folder/(name+'.sha256'))
    digest={}
    for line in (folder/(name+'.jsonl')).read_text().splitlines():
        item=json.loads(line);parts=item['key']
        if study=='beans':
            g,k,mode,arm=parts
            if mode!='centered':continue
        else:
            k,arm=parts;g='speech'
        if arm in ALL[:3]:digest[g,k,arm]=item['vector_sha']
    assert len(digest)==3*COUNT[study]
    return digest

def same_inputs(study,reader,cfg):
    expected=reference_hashes(study)
    start,pos,keys,sha=reader.blank(cfg['style'],1)
    for g,k,x,_ in rows(study):
        for j in range(3):
            values=reader.project(x,(100+j)*10,cfg['space'])[:,None,:].reshape(5,-1).copy()
            values*=reader.natural*cfg['gain']
            h=start.copy();h[pos]=values
            assert H(h.tobytes())==expected[g,k,'s'+str(100+j)]
    print('Baseline input tensors match exactly',len(expected))

def run(study):
    cfg=setup(study)
    output=Z/(study+'.jsonl')
    count=0;total=COUNT[study]*len(METHODS[study])
    prior=verify(study)
    cls=Reader if study=='beans' else Compass
    with cls() as reader,output.open('a',buffering=1) as out:
        same_inputs(study,reader,cfg['1'])
        for g,k,x,basis in rows(study):
            for arm,h,seed,rotation in variants(x,basis,study):
                key=g,k,arm
                count+=1
                if key in prior:continue
                if arm.startswith('map') or arm=='remap':
                    b=board(k)
                    if arm=='remap':b=relabel(b)
                    r=reader.move(h,cfg['1'],b,broken=arm=='map_broken')
                else:
                    c=cfg['3' if arm=='triple' else '1']
                    r=reader.call(h,c,seed,broken=arm=='broken')
                row=dict(key=key,seed=seed,rotation=rotation,**r)
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=out)
                if count%256==0:print(study,count,'/',total,reader.report(),flush=True)
    assert count==len(verify(study))==total
    baseline=B/'predictions.sha256' if study=='beans' else J/'answers.sha256'
    freeze(Z/(study+'.sha256'),[output,baseline,Z/'inputs.sha256'])
    print('Frozen',study,count)
if __name__=='__main__':run(sys.argv[1])
