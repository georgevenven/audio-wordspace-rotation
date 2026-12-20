"""Pinned MIT AST on general sounds. Keep pooled states, activations and top-class scores."""
from common import *
from collect import A,SUBSET
from download import MODEL,FILES,verify
from encode import blocks,signals,signal_id
from scipy.signal import resample_poly
import numpy as np
import sys,time
import torch
from transformers import ASTFeatureExtractor,ASTForAudioClassification
from zero.collect_release import digest

HOME=SUBSET.parent/'general'
TAGS=jread(MODEL/'config.json')['id2label']
LABELS=[TAGS[str(i)] for i in range(527)]
STUDIES=['esc50','watkins','humbugdb','hiceas']
SIGNATURE=H(''.join(hashfile(p) for p in [Path(__file__),A/'download.py',A/'encode.py']))


def prepare(x,sr):
    y=resample_poly(x,16000,sr).astype('f') if sr!=16000 else x.copy()
    y=y[:160000]
    if len(y)<512:
        y=np.pad(y,(0,512-len(y)))
    return y


@torch.inference_mode()
def score(model,frontend,samples):
    feat=frontend(samples,sampling_rate=16000,return_tensors='pt')
    result=model.audio_spectrogram_transformer(**feat)
    z=result.pooler_output
    assert z.shape==(len(samples),768) and torch.isfinite(z).all()
    logit=model.classifier(z)
    assert logit.shape==(len(samples),527) and torch.isfinite(logit).all()
    return z.cpu().numpy(),logit.cpu().numpy()


def process(test=False):
    for name in FILES:
        verify(MODEL/name,name)
    torch.set_num_threads(5)
    model=ASTForAudioClassification.from_pretrained(MODEL,use_safetensors=True,local_files_only=True).eval()
    processor=ASTFeatureExtractor.from_pretrained(MODEL,local_files_only=True)
    assert list(model.config.id2label[i] for i in range(527))==LABELS
    HOME.mkdir(exist_ok=True)
    start=time.monotonic()
    for p in sorted(SUBSET.glob('*/view.json'),key=lambda q:-int(q.parent.name)):
        source=jread(p)
        folder=p.parent
        rows=[r for r in source['rows'] if r['task'] in STUDIES]
        if test:
            rows=[next(r for r in rows if r['task']==k) for k in STUDIES]
        need={signal_id(r):r['key'] for r in rows}
        path=HOME/f'part-{int(folder.name):02d}.npz'
        index=path.with_suffix('.json')
        lock=dict(sig=SIGNATURE,keys=list(need),source=source['waveforms'])
        if not test and path.exists() and index.exists():
            assert jread(index)==dict(lock,digest=hashfile(path))
            continue
        assert digest(folder/'waveforms.npz')==lock['source']
        out=[]
        for block in blocks(signals(folder,need),6):
            raw=[prepare(x,sr) for x,sr in block]
            z,ll=score(model,processor,raw)
            short=[i for i,y in enumerate(raw) if len(y)<156000]
            ext=ll.copy()
            if short:
                ext[short]=score(model,processor,[np.resize(raw[i],160000) for i in short])[1]
            if test:
                inputs=processor(raw,sampling_rate=16000,return_tensors='pt')
                with torch.inference_mode():
                    oracle=model(**inputs).logits.numpy()
                    np.testing.assert_allclose(oracle,ll,atol=1e-5)
                print('reference matches',ll.shape,round(time.monotonic()-start,1),'s')
                return
            out.extend(zip(z,ll,ext))
        latent,logits,repeat=map(np.stack,zip(*out))
        assert len(logits)==len(need)
        with path.with_suffix('.partial').open('wb') as f:
            np.savez(f,keys=list(need),latent=latent,logits=logits,repeat=repeat)
        path.with_suffix('.partial').replace(path)
        save(index,dict(lock,digest=hashfile(path)),True)
        print(folder.name,len(need),round(time.monotonic()-start,1),'s',flush=True)


if __name__=='__main__':
    process('test' in sys.argv)
