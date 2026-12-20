"""Use the repository's actual three-layer self-similarity routine, on the same 3 s audio."""
from song import *
from songmae_lab.ssm import rgb_ssm_from_features,similarity_matrix,scale_matrix
from songmae_lab.presets import RGB_LAYERS
from scipy.ndimage import gaussian_filter1d
def main():
    net=setup();assert RGB_LAYERS==(1,3,5)
    out=ROOT/'cache/vision';out.mkdir(exist_ok=True)
    for i,row in enumerate(jread(D/'crow-description.json')):
        f=Path(row['paths'][0]).stem+'.npz';target=out/f
        if target.exists():continue
        with np.load(ROOT/'cache/crow-description'/f) as d:
            x=d['mel'];z=d['z'].astype('f')
        h=net.embed_spectrogram(x,layers=RGB_LAYERS)
        err=np.linalg.norm(h[-1]-z.reshape(len(z),-1))/np.linalg.norm(h[-1])
        assert err<.001
        _,rgb=rgb_ssm_from_features(h)
        # A matched conventional control with smoothings at three temporal scales.
        direct=np.stack([scale_matrix(similarity_matrix(gaussian_filter1d(x.T,s,axis=0))) for s in [.5,2,6]],axis=-1)
        with target.with_suffix('.part').open('wb') as f:
            np.savez(f,rgb=np.rint(rgb*255).astype('u1'),mel=np.rint(direct*255).astype('u1'))
        target.with_suffix('.part').replace(target)
        if (i+1)%50==0:print(i+1,err)
if __name__=='__main__':main()
