"""Check that the two anonymous ESC arrays can be reproduced directly from the raw WAVs."""
from generate import ESC,FEATURES,EXP,M
from song import *
import csv
sys.path.append(str(BASE/'extra_pkgs'))
import dasheng
WEIGHT=Path.home()/'.cache/torch/hub/checkpoints/dasheng_base.pt'
def dash_model():
    assert hashfile(WEIGHT)=='533784d2bfc026e21dde4562fb129d2d4911028fb2c0932615ea0b7b6278481f'
    return dasheng.dasheng_base(path=str(WEIGHT)).eval().cuda()
def main():
    cases=jread(EXP/'cases.json')
    select=[r['query'][j%7] for j,r in enumerate(list(cases.values())[::8])]
    files=list(csv.DictReader(M.open()))
    with np.load(FEATURES,allow_pickle=False) as a:
        arrays={s:a[s][select].astype('f') for s in ['songmae','dasheng']}
    song=setup()
    dash=dash_model()
    ans=[]
    for j,i in enumerate(select):
        p=ESC/'audio'/files[i]['filename']
        y,_=librosa.load(p,sr=32000,mono=True)
        assert len(y)==160000
        x=spec(y,32000)[:,:1000]
        h=song.embed_spectrogram(x,layers=(5,))[0].reshape(50,20,-1).mean(1)
        inp=librosa.resample(y,orig_sr=32000,target_sr=16000)
        with torch.no_grad():z=dash(torch.tensor(inp[None],device='cuda'))[0].cpu().numpy()
        buckets=np.minimum((np.arange(len(z))*.04/.1).astype(int),49)
        d=np.stack([z[buckets==k].mean(0) for k in range(50)])
        out={}
        for tag,v in [('songmae',h),('dasheng',d)]:
            ref=arrays[tag][j]
            diff=float(np.linalg.norm(ref-v)/np.linalg.norm(ref))
            assert diff<.001,(tag,i,diff)
            out[tag]=diff
        ans.append(dict(i=i,wav_sha=hashfile(p),**out))
    print('n',len(ans),'max relative errors', {s:max(r[s] for r in ans) for s in arrays})
    save(EXP/'bank_check.json',ans)
if __name__=='__main__':main()
