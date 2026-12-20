"""One independent prefix per waveform. No file metadata beyond sample rate enters the signal path."""
from common import *
import sys, time
import numpy as np
from collect_release import SUBSET,SETTINGS,Z,HOME,validate

DEST=HOME/'encoded'
FINCH='zf-indiv'
BIRDS=['call-type','lifestage']
MAXS={FINCH:[0,2],**{t:[0] for t in BIRDS}}
def features(net,y):
    from song import spec,embed
    m=spec(y,16000)
    if m.shape[1]%1000==1 and m.shape[1]>1:m=m[:,:-1]
    codes=[];dec=[]
    for off in range(0,m.shape[1],1000):
        h,d=embed(net,m[None,:,off:off+1000])
        codes.append(h[0].reshape(len(h[0]),-1));dec.append(d[0])
    z=np.concatenate(codes);decoded=np.concatenate(dec,axis=1)
    assert len(z)==m.shape[1]==decoded.shape[1] and z.shape[1]==1536
    assert np.isfinite(z).all() and np.isfinite(decoded).all() and np.isfinite(m).all()
    return z.astype('f2'),m.astype('f4'),decoded.astype('f4')
def picture(net,m,z):
    from songmae_lab.ssm import rgb_ssm_from_features
    from songmae_lab.presets import RGB_LAYERS
    assert RGB_LAYERS==(1,3,5)
    layers=np.concatenate([net.embed_spectrogram(m[:,j:j+1000],layers=RGB_LAYERS)
                           for j in range(0,m.shape[1],1000)],axis=1)
    assert layers.shape==(3,len(z),1536)
    diff=float(np.linalg.norm(layers[-1]-z.astype('f'))/np.linalg.norm(layers[-1]))
    assert diff<.001,diff
    _,rgb=rgb_ssm_from_features(layers)
    assert np.isfinite(rgb).all()
    return np.rint(rgb*255).astype('u1'),diff

def extract(net,wave,duration,visual):
    short=wave if duration==0 else wave[:16000*duration]
    h,m,d=features(net,short)
    pkg=dict(z=h,mel=m,decoded=d,samples=np.int64(len(short)))
    if visual:
        pkg['rgb'],pkg['error']=picture(net,m,h)
    return pkg

def path_for(r,sec):
    if r['frames']<=32000:sec=0
    return DEST/(r['audio']+'_'+str(sec)+('_withimage' if r['task']==FINCH and sec==0 else '')+'.npz')

def process(net,i,stamp):
    v=validate(SUBSET/str(i))
    with np.load(SUBSET/str(i)/'waveforms.npz') as records:
        seen=0;diff=[]
        for r in v['rows']:
            t=r['task']
            if t not in SETTINGS:continue
            assert r['rate']==16000
            y=records[r['key']]
            assert H(y.tobytes())==r['audio']
            for sec in MAXS[t]:
                dst=path_for(r,sec)
                if dst.exists():continue
                try:
                    data=extract(net,y,sec,t==FINCH and sec==0)
                except Exception:
                    print('Failed on',r['key'],len(y),sec,flush=True)
                    raise
                if 'error' in data:diff.append(data['error'])
                temp=dst.with_suffix('.part')
                with temp.open('wb') as f:np.savez(f,**data)
                temp.replace(dst);seen+=1
        print(i,'new encodes',seen,'worst RGB layer difference',max(diff,default=0),round(time.monotonic()-stamp,2),'s',flush=True)

def finish():
    check(Z/'release.sha256')
    observed={};checks=[]
    for task in SETTINGS:
        for r in jread(Z/(task+'.json')).values():
            for sec in MAXS[task]:
                p=path_for(r,sec)
                if p.name in observed:continue
                with np.load(p) as d:
                    shape=d['z'].shape
                    assert d['mel'].shape==d['decoded'].shape==(128,shape[0])
                    assert int(d['samples'])==min(r['frames'],(sec or 10)*16000)
                    assert np.isfinite(d['z']).all()
                    if task==FINCH and sec==0:
                        assert d['rgb'].shape==shape[:1]*2+(3,) and float(d['error'])<.001
                        checks.append(float(d['error']))
                observed[p.name]=hashfile(p)
    dest=Z/'features.json'
    record=dict(files=observed,images=len(checks),max_error=max(checks))
    if dest.exists():assert jread(dest)==record
    else:save(dest,record,True)
    freeze(Z/'features.sha256',[dest,Z/'release.sha256',ROOT/'bridge/song.py',Path(__file__)])
    print('complete',len(observed),len(checks),max(checks))

def run(parts):
    from song import setup
    net=setup();start=time.monotonic()
    DEST.mkdir(exist_ok=True)
    for i in parts:process(net,i,start)
    if len(parts)==31:finish()
if __name__=='__main__':
    if sys.argv[1:]==['finish']:finish()
    else:run(list(map(int,sys.argv[1:])) or list(range(30,-1,-1)))
