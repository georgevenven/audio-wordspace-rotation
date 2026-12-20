"""Choose a new collection using recording metadata and first-window signal only."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np

from common import ROOT,H,hashfile,jread,save,freeze,check
sys.path.insert(0,str(ROOT/'syllables'))
from extract import SOURCE,F as PILOT,backend
from songmae_lab import presets
from songmae_lab.annotations import load_annotations,recording_stem
from songmae_lab.spectra import load_spec

F = ROOT/'new_songs'
CACHE = ROOT/'cache/new_songs'
PREFIX = {'zf':'Z','bf':'B','canary':'C'}
SALT = 'glimmer-song-audit1/'
SELECTION = SOURCE/'selection.json'
OLD_TEST = SOURCE/'timing/sample.json'


def path(k,stem):
    return presets.DEFAULT_SPEC_ROOT/presets.SPECIES[k].spec_dir/(stem+'.npy')


def spec(x):
    return np.ascontiguousarray(load_spec(path(x['dataset'],x['name']))[:,:1000])


def take():
    past=jread(SELECTION)
    old=jread(OLD_TEST)
    demo={k:presets.SPECIES[k].demo for k in PREFIX}
    demo['bf']='4_bird10'
    blocked={k:set(g['previous_windows']+g['previous_fit']+[demo[k]])|
             {r['name'] for r in g['held_out']+g['fit']+old[k]} for k,g in past.items()}
    digest=set()
    for k,stems in blocked.items():
        for s in sorted(stems):
            if path(k,s).exists():
                digest.add(H(spec(dict(dataset=k,name=s)).tobytes()))
    log={'prior_unique':len(digest),'old_12':hashfile(SELECTION),'old_300':hashfile(OLD_TEST),'cohorts':{}}
    clips={}
    for k,letter in PREFIX.items():
        data=load_annotations(presets.DEFAULT_ANNOTATIONS_DIR/presets.SPECIES[k].annotations)
        pool=defaultdict(set)
        for r in data['recordings']:
            s=recording_stem(r)
            b=r['recording']['bird_id']
            if b=='bird10' or s in blocked[k]:
                continue
            if not any(e['onset_ms']<5000 and e['offset_ms']>0 for e in r.get('detected_events',[])):
                continue
            if not path(k,s).exists() or np.load(path(k,s),mmap_mode='r').shape[0]<1000:
                continue
            pool[b].add(s)
        def key(s):
            return H(SALT+k+'/'+s)
        order=sorted((idx,key(s),b,s) for b,items in pool.items()
                     for idx,s in enumerate(sorted(items,key=key)))
        used=Counter()
        duplicates=0
        for _,_,b,s in order:
            row=dict(dataset=k,bird=b,name=s)
            x=spec(row)
            assert x.shape==(128,1000) and np.isfinite(x).all()
            sha=H(x.tobytes())
            if sha in digest:
                duplicates+=1
                continue
            digest.add(sha)
            used[b]+=1
            clips[f'{letter}{sum(used.values()):02d}']=dict(**row,signal=sha)
            if sum(used.values())==30:
                break
        assert sum(used.values())==30
        log['cohorts'][k]=dict(blocked_names=len(blocked[k]),pool=len(order),birds=len(pool),
                       sampled_birds=len(used),split=dict(used),duplicates=duplicates)
        print(k,len(order),'eligible recordings from',len(pool),'birds, used',len(used),'birds')
    assert len(clips)==len({v['signal'] for v in clips.values()})==90
    payload=dict(records=clips,**log)
    p=F/'selection.json'
    if p.exists():
        assert jread(p)==payload
    else:
        save(p,payload)
    freeze(F/'selection.sha256',[p,F/'select_audio.py',PILOT/'source.sha256',ROOT/'docs/fresh-songs.md'])


def dataset():
    check(F/'selection.sha256')
    return jread(F/'selection.json')['records']


def load(c):
    x=np.load(CACHE/(c+'.npy'))
    assert H(x.tobytes())==jread(F/'features.json')[c]
    return x


def encode():
    check(PILOT/'source.sha256')
    CACHE.mkdir(exist_ok=True)
    records=dataset()
    m=backend()
    # A byte-identical re-extraction of the first exploratory song checks the checkpoint and layer.
    control=np.load(SOURCE/'cache/Z1.npy')
    np.testing.assert_array_equal(m.embed_spectrogram(control,layers=(5,))[0],np.load(PILOT/'songmae.npz')['Z1'])
    hashes={}
    for i,(c,row) in enumerate(records.items(),1):
        a=spec(row)
        assert H(a.tobytes())==row['signal']
        z=np.ascontiguousarray(m.embed_spectrogram(a,layers=(5,))[0])
        assert z.shape==(1000,1536) and z.dtype==np.float32 and np.isfinite(z).all()
        hashes[c]=H(z.tobytes())
        p=CACHE/(c+'.npy')
        if not p.exists():
            np.save(p,z)
        np.testing.assert_array_equal(np.load(p),z)
        print(i,'/',len(records),c,hashes[c][:12])
    assert len(set(hashes.values()))==90
    p=F/'features.json'
    if p.exists():
        assert jread(p)==hashes
    else:
        save(p,hashes)
    freeze(F/'features.sha256',[p,F/'selection.sha256'])


if __name__=='__main__':
    take() if 'plan' in sys.argv else encode()
