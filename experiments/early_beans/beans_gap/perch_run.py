"""Local inference with a frozen multi-taxon classifier, without benchmark targets."""
from pathlib import Path
from hashlib import sha256
import sys,json
import soundfile as sf
import librosa
import numpy as np
from scipy.signal import resample_poly
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'beans_presence'
MODEL=ROOT/'perch/perch_v2.onnx'
sys.path.append('/home/george-vengrovski/anaconda3/envs/tweetybert/lib/python3.11/site-packages')
import onnxruntime as ort

def excerpt(path):
    with sf.SoundFile(path) as f:
        y=f.read(10*f.samplerate,dtype='float32',always_2d=True).mean(axis=1)
        if f.samplerate!=16000:
            y=librosa.resample(y,orig_sr=f.samplerate,target_sr=16000)
    return y

def windows(y):
    # Same waveform and 8 kHz bandwidth as the previous models.
    x=resample_poly(y,2,1)
    n=int(np.ceil(len(x)/160000))
    assert 1<=n<=2
    pieces=np.pad(x,(0,n*160000-len(x))).reshape(n,160000)
    pieces-=pieces.mean(1,keepdims=True)
    return pieces*(.25/np.maximum(abs(pieces).max(1,keepdims=True),1e-8))

def main():
    assert sha256(MODEL.read_bytes()).hexdigest()=='bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f'
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    net=ort.InferenceSession(str(MODEL),sess_options=opts,providers=['CPUExecutionProvider'])
    for panel,folder in [('pilot',DATA),('transfer',DATA/'transfer')]:
        rows=json.loads((folder/'manifest.json').read_text())
        output=ROOT/f'blind_perch_{panel}.npz'
        logits=[];vectors=[];owners=[];digest=[]
        for a in range(0,len(rows),8):
            batch=[]
            for i,r in enumerate(rows[a:a+8],a):
                clip=excerpt(folder/'cache'/Path(r['path']).name)
                digest.append(sha256(clip.tobytes()).hexdigest())
                w=windows(clip)
                batch.extend(w);owners.extend([i]*len(w))
            scores,x=net.run(['label','embedding'],{'inputs':np.stack(batch).astype('float32')})
            logits.append(scores);vectors.append(x)
            if (a+8)%80==0:print(panel,a+8,flush=True)
        z=np.concatenate(logits);h=np.concatenate(vectors)
        assert np.isfinite(z).all() and np.isfinite(h).all()
        assert z.shape==(len(owners),14795) and h.shape==(len(owners),1536)
        np.savez(output,ids=[r['id'] for r in rows],owner=owners,logits=z,emb=h,sha=digest)
        print(output.name,z.shape,flush=True)
if __name__=='__main__':main()
