"""Compute both display formats on identical excerpts. No captions or answers needed."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy import signal
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PROBES = BASE/'beans_probes'
OLD = BASE/'beans_compete'
SPLIT = BASE/'beans_edit_split'
ALIGN = BASE/'beans_alignment'
sys.path[:0] = [str(PROBES), str(BASE/'beans_groups')]
import song
import perch
from features import path_map
from anchors import load
sys.path.insert(0, str(ALIGN/'paired'))
from measurements import describe

CACHE = ROOT/'cache'
PAIRS = list(combinations(range(4),2))
ALPHABET = 'abcdefghjkmn'
FILTERS = [signal.butter(6,hz,btype=kind,fs=16000,output='sos') for kind,hz in
           [('highpass',1000.),('bandstop',[1000.,2000.]),('bandstop',[2000.,4000.]),('lowpass',4000.)]]


def read(p):
    return json.loads(p.read_text())


def save(p, obj):
    tmp = p.with_suffix('.part')
    tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(p)


def norm(x):
    return (x/max(abs(x).max(),1e-12)*.8).astype('float32')


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def excerpt(y):
    y = y[:len(y)//800*800]
    assert len(y)>=16000
    start = 0
    if len(y)>80000:
        v = signal.sosfilt(signal.butter(3,[155.,7600.],fs=16000,btype='bandpass',output='sos'),y)
        e = np.mean(v.reshape(-1,800)**2,axis=1)
        activity = np.log1p(e/(np.percentile(e,15)+e.max()*1.e-5+1.e-16))
        start = int(np.argmax(np.convolve(activity,np.ones(100),mode='valid'))*800)
        y = y[start:start+80000]
    return norm(y), start


def load_wave(f):
    assert sha256(f.read_bytes()).hexdigest() == f.stem
    y, offset = excerpt(load(f))
    assert np.isfinite(y).all() and np.any(y)
    return y,dict(digest=sha256(y.tobytes()).hexdigest(),samples=len(y),offset=offset)


def means():
    checks = read(SPLIT/'previous/origin.json')
    out = {}
    for k in ['song','mel','perch']:
        p = PROBES/'state'/f'{k}.npz'
        assert sha256(p.read_bytes()).hexdigest() == checks['state/'+p.name]
        with np.load(p) as z:
            out[k] = z['mean']
    return out


def batch(f):
    y, meta = load_wave(f)
    meta['direct'] = describe(y)
    tmp = io.BytesIO()
    np.savez(tmp,audio=y[None,:],digest=meta['digest'])
    tmp.seek(0)
    _,_,spec,w = song.cpu_batch(tmp)
    return meta,spec[0],w[0]


@torch.inference_mode()
def embed(net, cells):
    n = [len(w) for _,_,w in cells]
    x = torch.zeros((len(n),1,128,1000),dtype=torch.float32,device=net.device)
    assert min(n)>32 and max(n)<=1000
    for j,(_,spec,_) in enumerate(cells):
        x[j,0,:,:n[j]] = (torch.as_tensor(spec,device=net.device)-net.mean)/net.std
    valid = torch.tensor(n,dtype=torch.long,device=net.device) if min(n)<1000 else None
    z,_ = net.core.forward_encoder_inference(x,encoder_layer_idx=5,valid_timebins=valid)
    z = z.reshape(len(n),4,1000,-1).permute(0,2,1,3).reshape(len(n),1000,-1)
    outputs = []
    for i,(meta,spec,weight) in enumerate(cells):
        a = torch.as_tensor(spec,device=net.device).T.contiguous()
        w = torch.as_tensor(weight,device=net.device)
        s = {}
        for name, features in [('song',z[i,:n[i]]),('mel',a-a.mean(1,keepdim=True))]:
            whole = song.summarize(features[None,:,:],w[None,:])[0].cpu().numpy().astype(float)
            feat = features.cpu().numpy().astype(float)
            # Equal relative durations. A clip always produces 32 symbols.
            pooled = np.stack([np.average(feat[idx],weights=weight[idx],axis=0)
                               for idx in np.array_split(np.arange(n[i]),32)])
            assert np.isfinite(whole).all() and np.isfinite(pooled).all()
            s[name] = (whole,pooled)
        outputs.append(s)
    return outputs


def quartet(g, net, mu, workers, check=False):
    fs = [ALIGN/'cache'/Path(q['path']).name for q in g['files']]
    cells = list(workers.map(batch,fs))
    outputs = embed(net,cells)
    if check:
        for i,cell in enumerate(cells):
            one = embed(net,[cell])[0]
            for k in ['song','mel']:
                for v,x in zip(one[k],outputs[i][k]):
                    assert np.linalg.norm(v-x)/max(np.linalg.norm(v),1e-10) < .001
    group = dict(case=g['case'], clips=[r[0] for r in cells])
    for enc in ['song','mel']:
        vals = np.stack([r[enc][0] for r in outputs])
        blocks = unit(vals-mu[enc])
        q = (blocks*np.sqrt([.50,.24,.13,.13])[None,:,None]).reshape(4,-1)
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        cos = q@q.T
        frames = unit(np.concatenate([r[enc][1] for r in outputs])-mu[enc][0])
        ids = cut_tree(linkage(frames,method='average',metric='cosine'),n_clusters=12).ravel()
        assert len(set(ids)) == len(ALPHABET)
        alpha = sorted(ALPHABET,key=lambda c:sha256((g['case']+c).encode()).digest())
        codes = [''.join(alpha[int(c)] for c in word) for word in ids.reshape(4,32)]
        group[enc] = dict(cosine=[float(cos[a,b]) for a,b in PAIRS],codes=codes)
    return group


def language(groups, mu):
    net = song.setup()
    out = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i,g in enumerate(groups):
            path = CACHE/f'group-{i:02d}.json'
            if not path.exists():
                save(path,quartet(g,net,mu,workers,check=i in [0,19,40,71]))
            data = read(path)
            assert data['case']==g['case']
            out.append(data)
            if (i+1)%12==0:
                print('Quartets',i+1,flush=True)
    assert len({q['digest'] for g in out for q in g['clips']}) == 288
    save(ROOT/'relations.json',out)
    for enc in ['song','mel']:
        allcodes = [x for g in out for x in g[enc]['codes']]
        print(enc,'mean distinct symbols',round(np.mean([len(set(c)) for c in allcodes]),2),
              'single-symbol rows',sum(len(set(c))==1 for c in allcodes),flush=True)


def band_values(f,sess,mu):
    y, meta = load_wave(f)
    power = (y.astype(float)**2).sum()
    filtered = [signal.sosfiltfilt(sos,y) for sos in FILTERS]
    energy = [float(1-(v**2).sum()/power) for v in filtered]
    x = np.stack([perch.windows(norm(v))[0] for v in [y,*filtered]]).astype('float32')
    v = sess.run(['embedding'],{'inputs':x})[0]
    v = unit(v.astype(float)-mu)
    delta = 1-(v[0]*v[1:]).sum(1)
    return dict(**meta,energy=energy,perch=delta.tolist())


def bands(panel, mu):
    files = path_map()
    sess = perch.net()
    with (SPLIT/'transfer_blind.csv').open() as f:
        checks = {q['path']:q for q in csv.DictReader(f)}
    ref = read(OLD/'energy_input.json')
    bank = dict(energy=[row['removed'] for row in ref['reference']],
                perch=[x[-4:] for x in read(OLD/'reference.json')['perch']])
    assert all(np.shape(bank[k]) == (128,4) for k in bank)
    original = {q['path']:q for q in read(OLD/'evidence.json')}
    old_energy = {q['path']:q for q in ref['test']}
    out = []
    todo = [r['path'] for r in panel if r['path'] not in original]
    # Re-encode a fixed hash sample from the earlier experiment as an implementation check.
    audit = sorted(original,key=lambda x:sha256(('audit/'+x).encode()).digest())[:12]
    fresh = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for p,r in zip(todo+audit,pool.map(lambda p:band_values(files[p],sess,mu['perch']),todo+audit)):
            prev = checks[p]
            assert r['digest']==prev['digest'] and r['offset']==int(prev['start_sample']) and r['samples']==int(prev['samples'])
            if p in original:
                assert np.allclose(r['energy'],old_energy[p]['removed'],rtol=0,atol=1e-12)
                assert np.allclose(r['perch'],original[p]['perch_delta'][-4:],rtol=0,atol=1e-6)
            fresh[p] = r
            if len(fresh)%60==0:
                print('Additional band files',len(fresh),flush=True)
    for q in panel:
        p = q['path']
        if p in original:
            r = original[p]
            cell = {k:r[k] for k in ['samples','offset','digest']}
            cell.update(perch=r['perch_delta'][-4:],energy=old_energy[p]['removed'])
        else:
            cell = fresh[p]
        for k in bank:
            ranks = (np.asarray(bank[k])<=np.asarray(cell[k])[None,:]).sum(0)
            cell[k+'_digits'] = ''.join(map(str,np.minimum(9,ranks*10//128)))
        if p in original:
            assert cell['perch_digits'] == original[p]['perch'][-4:]
        out.append(dict(path=p,**cell))
    print('Band checks passed. 12 previous recordings re-encoded and 180 new extractions.',flush=True)
    save(ROOT/'bands.json',dict(bank=bank,rows=out))


def main():
    CACHE.mkdir(exist_ok=True)
    plan = read(ROOT/'panels.json')
    t = time.monotonic()
    mu = means()
    if 'language' in sys.argv or len(sys.argv)==1:
        language(plan['groups'],mu)
    if 'bands' in sys.argv or len(sys.argv)==1:
        bands(plan['bands'],mu)
    print('Elapsed seconds',round(time.monotonic()-t,1),flush=True)

if __name__ == '__main__':
    main()
