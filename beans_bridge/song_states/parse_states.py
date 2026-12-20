"""Unsupervised readout of continuous Glimmer scores. No access to reference intervals."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter1d
from scipy.cluster.hierarchy import linkage,cut_tree
from sklearn.metrics import silhouette_score

from common import ROOT,hashfile,check,freeze,jread,save
from read_frames import F,SONG,CACHE,COMPLETE,MAIN,bases,name
from extract import FRAME,SOURCE
from linear import unit

sys.path.insert(0,str(SOURCE/'timing'))
from note_events import detect
POOLS = {'words':slice(0,24),'unused':slice(24,48),'wide':slice(48,None)}
TIMINGS = ('distance','component','energy')


def center(a,vocabulary):
    a=a.astype(float)
    a-=a.mean(0)
    if vocabulary:
        a-=a.mean(1,keepdims=True)
    return a


def traces(x):
    """The most stationary fifth provides one quiet template, with no labels."""
    a=np.linalg.norm(np.diff(x,axis=0),axis=1)
    change=.5*(np.r_[a[0],a]+np.r_[a,a[-1]])
    score=uniform_filter1d(change,11,mode='nearest')
    chosen=np.argsort(score,kind='stable')[:len(x)//5]
    template=x[chosen].mean(0)
    d=np.linalg.norm(x-template,axis=1)
    if x.shape[1]<len(x):
        width=x.shape[1]
        _,vec=eigh(x.T@x,subset_by_index=[width-1,width-1])
        component=x@vec[:,0]
    else:
        cov=x@x.T
        val,vec=eigh(cov,subset_by_index=[len(x)-1,len(x)-1])
        component=np.sqrt(max(float(val[-1]),0.))*vec[:,0]
    if component[chosen].mean()>0:
        component=-component
    return dict(distance=d,component=component)


def bounds(v):
    assert v.shape==(1000,) and np.isfinite(v).all()
    keep=v>np.mean(np.percentile(v,[5,95]))
    edges=np.flatnonzero(np.diff(np.r_[0,keep,0])).reshape(-1,2)
    return [(int(a)*5,int(b)*5) for a,b in edges if b-a>=2]


def ward(features):
    """Same criterion as earlier comparison. Build a single tree for the full range of k."""
    n=len(features)
    if n<3:
        return ['0']*n
    x=features-features.mean(0)
    if np.allclose(x,0):
        return ['0']*n
    tree=linkage(x,method='ward')
    assignments=cut_tree(tree,n_clusters=np.arange(2,min(13,n))).T
    best=max(assignments,key=lambda y:silhouette_score(x,y,metric='cosine'))
    return [str(t) for t in best]


def segment(x,times,allow_words):
    if not times:
        return {'ward':[],'token':[]} if allow_words else {'ward':[]}
    means=np.stack([x[a//5:b//5].mean(0) for a,b in times])
    decisions=dict(ward=ward(means))
    if allow_words:
        assert x.shape[1]==24
        decisions['token']=[str(i) for i in means.argmax(axis=1)]
    return {k:[[int(a),int(b),str(t)] for (a,b),t in zip(times,v,strict=True)] for k,v in decisions.items()}


def parse(x,energy,words):
    levels=traces(x)
    proposals={t:bounds(y) for t,y in levels.items()}
    proposals['energy']=energy
    calls = {t+'/'+a:v for t in TIMINGS for a,v in segment(x,proposals[t],words).items()}
    return calls,levels


def records(c,proof,raw):
    def read(m,r=False):
        key=name(c,m,r)
        p=CACHE/(key+'.npz')
        assert hashfile(p)==proof[key]['stored']
        with np.load(p) as a:
            x=a['logits'].astype(float)
            assert x.shape==(1000,432)
            return x
    for method in [*MAIN,'clock','permuted']:
        forward=read(method)
        rows=[(method,forward)]
        if method in MAIN:
            average=(forward+read(method,True))*.5
            rows.append((method+'_both',average))
        for label,signal in rows:
            for block,part in POOLS.items():
                yield label+'/'+block,center(signal[:,part],True),block!='wide'
    table=np.load(SONG/'words.npy')
    sums=unit(bases(c)['full'].astype(float))@unit(table.astype(float)).T
    yield 'geometry/words',center(sums,True),True
    yield 'song/latent',center(raw,False),False


def main():
    check(F/'observed.sha256')
    check(SONG/'source.sha256')
    proof=jread(F/'readings.json')
    prior=SOURCE/'timing/note_events.py'
    all_rows={}
    traces_here={}
    fingerprint={}
    with np.load(FRAME) as z:
        for c in COMPLETE:
            spec=np.load(SOURCE/'cache'/(c+'.npy'))
            support=SOURCE/'timing/acoustic'/(c+'.npz')
            times=detect(spec)
            np.testing.assert_array_equal(times,np.load(support)['bounds'])
            fingerprint[c]=hashfile(support)
            outputs={}
            for label,x,words in records(c,proof,z[c]):
                table,levels=parse(x,times,words)
                traces_here[c+'/'+label]=np.stack([levels[k] for k in TIMINGS[:2]]).astype('f')
                for k,v in table.items():
                    outputs[label+'/'+k]=v
            all_rows[c]=outputs
            assert list(outputs)==list(all_rows[COMPLETE[0]])
            print(c,'readouts',len(outputs))
    save(F/'estimate.json',all_rows,True)
    save(F/'inputs_external.json',dict(previous=hashfile(prior),energy=fingerprint))
    f=F/'traces.npz'
    if f.exists():
        with np.load(f) as z:
            for k,v in traces_here.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        np.savez(f,**traces_here)
    freeze(F/'estimates.sha256',[F/'observed.sha256',F/'inputs_external.json',F/'estimate.json',f,
                   SONG/'source.sha256'])


if __name__=='__main__':
    main()
