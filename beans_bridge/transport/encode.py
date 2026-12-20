"""Mean final wav2vec2 states, with no category names, in the fixed ESC-50 order."""
from common import ROOT, check, freeze, hashfile, jread
from lexicon.generate import M, ESC, EXP
from pathlib import Path
import csv
import numpy as np

STORE=ROOT/'transport'
SOURCE=ROOT/'cache/transport'


def encode():
    import torch
    import soundfile as sf
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    check(ROOT/'replica/trials.sha256')
    assert hashfile(M)==jread(EXP/'origin.json')['csv_sha']
    assert hashfile(SOURCE/'model.safetensors')=='8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a'
    # This is the ASR checkpoint. Omit the CTC head and the training-only random mask.
    encoder,info=Wav2Vec2Model.from_pretrained(SOURCE,local_files_only=True,output_loading_info=True,
                                               mask_time_prob=0.,mask_feature_prob=0.)
    assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'],info
    assert set(info['unexpected_keys'])=={'lm_head.weight','lm_head.bias'}
    features=Wav2Vec2FeatureExtractor.from_pretrained(SOURCE,local_files_only=True)
    assert features.sampling_rate==16000 and features.do_normalize
    encoder.eval().cuda()
    rows=list(csv.DictReader(M.open()))
    assert len(rows)==2000
    fold1=np.array([r['fold']=='1' for r in rows])
    assert fold1.sum()==400
    def read(row):
        data,sr=sf.read(ESC/'audio'/row['filename'],dtype='float32')
        assert sr==44100 and data.shape==(220500,)
        return resample_poly(data,160,441)
    def batch(xs):
        with torch.inference_mode():
            inp=features(xs,sampling_rate=16000,return_tensors='pt')
            x=encoder(inp.input_values.cuda()).last_hidden_state
            assert x.shape==(len(xs),249,768)
            return x.mean(1).cpu().numpy()
    out=[]
    for i in range(0,len(rows),16):
        data=[read(row) for row in rows[i:i+16]]
        h=batch(data)
        if i%400==0:
            check_one=batch(data[:1])
            print(i,'max single difference',np.max(abs(check_one-h[:1])),'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2))
            np.testing.assert_allclose(check_one,h[:1],rtol=.0001,atol=.0001)
        out.append(h)
    x=np.vstack(out)
    assert np.isfinite(x).all() and x.shape==(2000,768)
    assert np.min(np.linalg.norm(x,axis=1))>0
    archive=STORE/'audio.npz'
    if archive.exists():
        with np.load(archive) as f:
            np.testing.assert_allclose(f['states'],x,rtol=1.e-4,atol=1.e-4)
            assert np.array_equal(fold1,f['support'])
    else:
        np.savez(archive,states=x,support=fold1)
    freeze(STORE/'audio.sha256',[ROOT/'replica/trials.sha256',Path(__file__),STORE/'fetch.sh',SOURCE/'config.json',
        SOURCE/'preprocessor_config.json',archive])
    print('Frozen',archive.name,x.shape,'support',int(fold1.sum()))


if __name__=='__main__':
    encode()
