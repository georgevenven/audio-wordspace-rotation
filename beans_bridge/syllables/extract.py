"""Recover only unlabelled, continuous frame vectors from the old, fixed spectrograms."""
from pathlib import Path
import sys
import numpy as np
from common import ROOT, BASE, MODEL_REV, H, hashfile, jread,save,freeze

F = ROOT/'syllables'
SOURCE = BASE/'latent_trace/anchors/unseen'
COMPLETE = [g+str(i) for g in 'ZBC' for i in range(1,5)]
FRAME = F/'songmae.npz'
SNAPSHOT = Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots'/MODEL_REV


def backend():
    import torch
    from songmae_lab.model import SongMAEBackend
    torch.set_num_threads(5)
    torch.manual_seed(0)
    return SongMAEBackend(model_source=str(SNAPSHOT),device='cpu',layers=(5,))


def spectra():
    from songmae_lab import presets
    from songmae_lab.spectra import load_spec
    selected = jread(SOURCE/'selection.json')
    records = {}
    for key,data in selected.items():
        cfg = presets.SPECIES[key]
        for x in data['held_out']:
            c = x['id']
            a = SOURCE/'cache'/(c+'.npy')
            b = presets.DEFAULT_SPEC_ROOT/cfg.spec_dir/(x['name']+'.npy')
            s = np.load(a)
            assert s.shape==(128,1000) and x['start']==0
            np.testing.assert_array_equal(s,load_spec(b)[:,:1000])
            records[c] = dict(spec_sha=hashfile(a),bird=x['bird'],dataset=key,recording=x['name'])
    assert sorted(records)==sorted(COMPLETE)
    return records


def main():
    from songmae_lab import model
    manifest = dict(revision=MODEL_REV,selection=hashfile(SOURCE/'selection.json'),
        source=hashfile(model.__file__),files={p.name:hashfile(p) for p in sorted(SNAPSHOT.iterdir())
                    if p.is_file()},layer=6,clips=spectra())
    encoder = backend()
    frames={}
    for c in COMPLETE:
        spec = np.load(SOURCE/'cache'/(c+'.npy'))
        z = encoder.embed_spectrogram(spec,layers=(5,))[0]
        assert z.shape==(1000,1536) and np.isfinite(z).all() and z.dtype==np.float32
        z = np.ascontiguousarray(z)
        manifest['clips'][c]['frame_sha'] = H(z.tobytes())
        print(c,z.shape,manifest['clips'][c]['frame_sha'][:12])
        frames[c] = z
    if FRAME.exists():
        with np.load(FRAME) as stored:
            for c,v in frames.items():
                np.testing.assert_array_equal(stored[c],v)
    else:
        np.savez(FRAME,**frames)
    p=F/'source.json'
    if p.exists():
        assert jread(p)==manifest
    else:
        save(p,manifest)
    freeze(F/'source.sha256',[p,FRAME,F/'extract.py'])


if __name__=='__main__':
    main()
