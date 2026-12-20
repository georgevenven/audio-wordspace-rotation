"""Build a private, self-contained listening view without opening any annotations."""
import base64
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from scan import ROOT, F, H, check, hashfile, jread, COMPLETE, WORDS, clips, signals, norm64


def binary(payload):
    return base64.b64encode(payload).decode('ascii')


def pack(z, dtype):
    return binary(np.asarray(z, dtype=dtype).tobytes())


def measure(directions, ids):
    match = np.full(len(ids),-1)
    scores = np.zeros(len(ids))
    ordered = np.arange(len(ids))
    for t in np.unique(ids):
        item = np.flatnonzero(ids==t)
        if len(item)<2:
            continue
        vectors = directions[item]
        s = vectors @ vectors.T
        np.fill_diagonal(s,np.inf)
        far = s.argmin(1)
        match[item] = item[far]
        scores[item] = s[np.arange(len(item)),far]
    eligible = match>=0
    assert np.all(match!=ordered)
    assert np.all(ids[eligible]==ids[match[eligible]])
    return match, scores


def media(folder,c,name,target):
    payload = (ROOT/'cache'/folder/(c+name)).read_bytes()
    assert H(payload)==target
    return binary(payload)


def clip(c,meta,files):
    folder = 'song_view' if c in COMPLETE else 'song_recall'
    audio = files[c]
    p = F/(c+'.npz')
    assert hashfile(p)==meta['sha']
    with np.load(p) as a:
        data = {k:a[k][:1000] for k in a.files}
    x,gain,order,_,inputs = signals(c)
    x /= norm64(x)[:,None]
    chosen = data['full_id']
    other = data['random_id']
    partner, sim = measure(x,chosen)
    ii = np.flatnonzero(partner>=0)
    for key,z in inputs.items():
        unit = z[:1000].astype(float) / norm64(z[:1000])[:,None]
        observed = np.sum(unit[ii]*unit[partner[ii]],axis=1)
        np.testing.assert_allclose(observed,sim[ii],rtol=0,atol=1.e-6)
    assert order==meta['assigned']
    return dict(audio=media(folder,c,'.ogg',audio['track']),mel=media(folder,c,'.bin',audio['display']),
           c=c, pilot=c in COMPLETE, chosen=pack(chosen,'<u4'), other=pack(other,'<u4'),
           cosine=pack(np.rint(data['full_cosine']*10000),'<i2'),
           baseline=pack(np.rint(data['random_cosine']*10000),'<i2'),
           residual=pack(np.rint((1-data['full_span2'])*10000),'<i2'), anchors=order,
           partner=pack(partner,'<i2'), similarity=pack(np.rint(sim*10000),'<i2'),
           padded=bool(audio.get('pad',audio.get('padded_samples',0))),
           names=int(np.isin(chosen,meta['words']).sum()),
           random_names=int(np.isin(other,meta['words']).sum()))


def build():
    pilot = 'pilot' in sys.argv
    if not pilot:
        check(F/'geometry.sha256')
    for p in ('song_recall/listening.sha256','song_view/audio.sha256'):
        check(ROOT/p)
    assets = {**jread(ROOT/'song_view/audio.json'),**jread(ROOT/'song_recall/listening.json')}
    records = jread(F/'measurements.json')
    keys = COMPLETE if pilot else clips()
    bank = dict(zip(records['Z1']['words'], WORDS, strict=True))
    store = {}
    for c in keys:
        assert list(bank)==records[c]['words']
        store[c] = clip(c,records[c],assets)
        if len(store)%12==0:
            print(len(store),'/',len(keys))
    table = dict(bank=bank, names=WORDS, songs=store)
    raw = json.dumps(table,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    template = (F/'samples.html').read_text()
    html = template.replace('/*source*/',(F/'samples.js').read_text()).replace('@@DATA@@',raw)
    path = F/'words.html'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(html)
    tmp.replace(path)
    print(path.name,len(keys),'recordings, bytes',path.stat().st_size,hashfile(path))


if __name__=='__main__':
    with threadpool_limits(limits=3):
        build()
