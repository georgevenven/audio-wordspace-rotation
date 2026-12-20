"""Report to what extent the last layer preserved continuous spectral features. No answers."""
from common import *
import numpy as np
from scipy.ndimage import gaussian_filter1d
def measure(m,x):
    m=m[:96,3:-3].astype('f');x=x[:96,3:-3].astype('f')
    cloud=x.max(0);mask=cloud>cloud.max()-20
    peak_err=abs(m.argmax(0)[mask]-x.argmax(0)[mask])
    return [np.corrcoef(m.flat,x.flat)[0,1],np.corrcoef(m.max(0),cloud)[0,1],np.mean(peak_err<=2),np.mean(abs(m-x)),np.mean(abs(m-x)[x>x.max()-22])]
if __name__=='__main__':
    items=jread(D/'crow-description.json')
    res={'render':[],'decoder':[]}
    for r in items:
        k=Path(r['paths'][0]).stem
        with np.load(ROOT/'cache/crow-description'/(k+'.npz')) as t:
            mel=t['mel']
            res['decoder'].append(measure(t['decoder'],mel))
            res['render'].append(measure(np.load(ROOT/'cache/crow-description-render'/(k+'.npy')),mel))
    report=dict(n=len(items),mel_bins=[0,95],edge_frames_dropped=3,columns=['logmel_r','max_over_channels_r','fraction_of_loud_frames_near_peak','mae_db','mae_loud_db'])
    for k,y in res.items():
        a=np.asarray(y);print(k,'median',np.round(np.median(a,axis=0),4))
        report[k]=dict(mean=a.mean(0).tolist(),median=np.median(a,axis=0).tolist(),q10_q90=np.percentile(a,[10,90],axis=0).tolist())
    save(C/'recovery.json',report)
