"""Represent four attributes in the same continuous, unit-length input."""
from collections import Counter
import sys

import numpy as np
from scipy.special import expit

from common import ROOT,H,rank,T3,jread,check,save,freeze
from vectors import gguf,MODEL
from token_check import Vocabulary
sys.path[:0] = [str(ROOT/'induction'),str(ROOT/'scenes')]
from carrier import mix
from challenges import rows,names_in,resolve,observation,stem,pair

F = ROOT/'bundle'
REAL = T3[2::2]
WORDS = ('high','low','long','many')
SYN = ('higher','lower','longer','frequent')
FIELDS = (*WORDS,*SYN,'neutral')
ARMS = ('primary','absolute','literal','synonym','english','random','move','others')
GAIN = 5*5.131447792053223
SIZES = (782,594,863,871)
COUNT = sum(SIZES)+4*192


def word_table():
    reader = gguf.GGUFReader(str(ROOT/'models'/MODEL))
    bank = next(r for r in reader.tensors if r.name=='token_embd.weight')
    with Vocabulary() as v:
        ids = [v.token(' '+w) for w in FIELDS]
        assert len(set(ids))==len(ids)
    return np.stack([gguf.dequantize(bank.data[i:i+1],bank.tensor_type)[0] for i in ids])


def unit(x):
    z = x.astype(float)
    return z/np.linalg.norm(z,axis=-1,keepdims=True)


class Code:
    """The directions are set once from nine word embeddings, before any recordings."""
    def __init__(self,words):
        self.native = words
        self.query = unit(words)
        self.t = self.query[:4]
        self.dual = np.linalg.solve(self.t@self.t.T,self.t)
        self.c = .49*np.linalg.svd(self.t,compute_uv=False)[-1]
        filler = self.query[-1]
        self.b = unit(filler-(filler@self.t.T)@self.dual)
        np.testing.assert_allclose(self.dual@self.t.T,np.eye(4),atol=1.e-12)
        np.testing.assert_allclose(self.b@self.t.T,0.,atol=1.e-12)

    def encode(self,values):
        assert np.isfinite(values).all() and abs(values).max()<=1.
        # Process rows individually, making the absolute encoding independent of matrix shape.
        u = np.stack([self.c*(v@self.dual) for v in values])
        lengths = np.sum(u*u,axis=1,keepdims=True)
        assert lengths.max()<=.98001**2
        return ((u+np.sqrt(1.-lengths)*self.b)*GAIN).astype('f')

    def request(self,item):
        j = item['attribute']
        x = np.asarray(item['values'])
        w = self.query[j].astype('f')*GAIN
        table = self.encode(x)
        primary = np.vstack([table,w])
        changed = np.roll(x,1,axis=0)
        picked = np.arange(4)==j
        return dict(primary=primary,absolute=np.vstack([self.encode(np.array(item['absolute'])),w]),
                    literal=np.vstack([table,self.native[j]]),
                    synonym=np.vstack([table,self.query[j+4].astype('f')*GAIN]),english=table,
                    random=mix(primary,239813),
                    move=np.vstack([self.encode(np.where(picked,changed,x)),w]),
                    others=np.vstack([self.encode(np.where(picked,x,changed)),w]))


def statistics(info):
    if info is None:
        return
    lo,lower,mid,upper,hi,peak = info['freq']
    weight = expit(info['score'][0]/1.25)
    amount = len(info['events'])+.16*info['pulses']+.20*info['active']
    v = np.array([upper/4000.,2000./lower,info['longest']*weight**.45/.8,amount*weight**.50/3])
    return np.log(np.maximum(1.e-7,v))


def features(records):
    keep = np.array([r is not None for r in records])
    plain = np.full((len(records),4),-1.)
    relative = plain.copy()
    if keep.any():
        columns = np.array([statistics(r) for r in records if r is not None])
        plain[keep] = np.tanh(1.5*columns)
        relative[keep] = np.tanh((columns-columns.mean(0))/np.maximum(.1,columns.std(0)))
    return relative,plain


def letters(group,n):
    return ''.join(sorted('ABCD'[:n],key=lambda c:rank('bundle/letters',group+'/'+c)))


def synthetic():
    rng = np.random.default_rng(43918235)
    for i in range(192):
        uid = 'synthetic/%03d'%i
        fields = np.stack([rng.permutation([-.9,-.3,.3,.9]) for j in WORDS],axis=1)
        for j,name in enumerate(WORDS):
            yield dict(id=uid+'/'+name,group=uid,scene=uid,order=letters(uid,4),
                       names=list('abcd'),original=[0,1,2,3],attribute=j,synthetic=True,
                       values=fields.tolist(),absolute=fields.tolist(),missing=0)


def real():
    frozen = jread(ROOT/'scenes/attributes/measured/jobs.json')
    for j,task in enumerate(REAL):
        rr = rows(task)
        assert len(rr)==SIZES[j]
        for r in rr:
            file = stem(r)
            scene = observation(file)
            old,_ = pair(r,scene)
            assert old==frozen[r['id']]
            original = names_in(r)
            assert 2<=len(original)<=4 and len(set(original))==len(original)
            names = sorted(original,key=lambda k:rank('bundle/order',file+'/'+k))
            group = H(file+'/'+'/'.join(names))
            measurements = [scene['measure'].get(resolve(k)) for k in names]
            relative,plain = features(measurements)
            yield dict(id=r['id'],group=group,scene=file,order=letters(group,len(names)),
                       names=names,original=[original.index(q) for q in names],
                       attribute=j,synthetic=False,missing=measurements.count(None),
                       values=relative.tolist(),absolute=plain.tolist())


def validate(code,rows):
    shared,absolute = {},{}
    checks = Counter()
    field_sets = {}
    maxdiff=rot_error=0.
    for item in rows:
        frames = code.request(item)
        g,f,j = item['group'],item['scene'],item['attribute']
        assert len(frames)==len(ARMS)
        slots = frames['primary'][:-1]
        field_sets.setdefault(g,[]).append(j)
        values = np.array(item['values'])
        stamp = (H(slots.tobytes()),item['order'])
        assert shared.setdefault(g,stamp)==stamp
        for species,slot in zip(item['names'],frames['absolute'][:-1],strict=True):
            assert absolute.setdefault((f,species),slot.tobytes())==slot.tobytes()
        for key,x in frames.items():
            n = len(item['names'])
            assert x.dtype==np.float32 and x.shape==(n+int(key!='english'),6656)
            if key in ('primary','absolute','move','others'):
                direct = unit(x[:-1])@code.t.T/code.c
                expected = values.copy()
                if key=='absolute':
                    expected = np.array(item['absolute'])
                if key in ('move','others'):
                    change = (np.arange(4)==j)==(key=='move')
                    expected[:,change] = np.roll(values,1,axis=0)[:,change]
                err = float(np.max(np.abs(direct-expected)))
                maxdiff = max(maxdiff,err)
                assert err<1.e-6
            if key in ('english','literal','synonym'):
                np.testing.assert_array_equal(x[:n],slots)
        a,b = unit(frames['primary']),unit(frames['random'])
        rot_error = max(rot_error,float(np.max(np.abs(a@a.T-b@b.T))))
        if not item['synthetic']:
            checks['missing']+=item['missing']
            checks['options']+=len(slots)
        item['slot_sha'] = {k:H(v.tobytes()) for k,v in frames.items()}
        item['table_sha'] = stamp[0]
        item['exact'] = int(values[:,j].argmax())
        item['tied'] = bool(sum(values[:,j]==values[:,j].max())>1)
        item['synonym'] = int((unit(slots)@code.query[j+4]).argmax())
        item['absolute_exact'] = int(np.array(item['absolute'])[:,j].argmax())
    assert rot_error<1.e-6
    natural = {g:a for g,a in field_sets.items() if not g.startswith('synthetic')}
    highlow = sum({0,1}<=set(v) for v in natural.values())
    print('Shared high/low sets',highlow,'real sets',len(natural),'sets by size',Counter(map(len,natural.values())))
    assert highlow==293 and all(len(v)==len(set(v)) for v in natural.values())
    return dict(real_groups=len(natural),pairs=highlow,real_options=checks,absolute=len(absolute)-192*4,
                max_recovery=maxdiff,max_rotation_error=rot_error,c=float(code.c))


def main():
    deps = [ROOT/'scenes/attributes/measured/inputs.sha256',ROOT/'speak/plan.sha256']
    for p in deps:
        check(p)
    native = word_table()
    code = Code(native)
    data = [*synthetic(),*real()]
    assert len(data)==len({r['id'] for r in data})==COUNT
    audit = validate(code,data)
    print(audit)
    store = F/'words.npy'
    if store.exists():
        np.testing.assert_array_equal(np.load(store),native)
    else:
        np.save(store,native)
    for k,d in [('signals',data),('audit',audit)]:
        file = F/(k+'.json')
        if file.exists():
            assert jread(file)==d
        else:
            save(file,d,True)
    freeze(F/'geometry.sha256',[*deps,F/'packing.py',store,F/'signals.json',F/'audit.json',
               ROOT/'docs/bundle.md',ROOT/'induction/carrier.py'])


if __name__=='__main__':
    main()
