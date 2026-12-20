"""Inspect just the reference slots of the detection episodes. No answer metadata."""
from common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft
import soundfile as sf
def show(task,count):
    rows=jread(D/(T4[task]+'.json'))
    n=3 if task=='gibbon' else 4
    items=[]
    for j in range(n):
        v=Counter(r['paths'][j] for r in rows)
        print(task,'slot',j, len(v),sum(v.values()),list(v.values())[:12])
        items.append(list(v)[:count])
    fig,panels=plt.subplots(count,n,figsize=(n*4,2.1*count),constrained_layout=True,sharex=True,sharey=True,squeeze=False)
    for j,paths in enumerate(items):
        for idx,path in enumerate(paths):
            p=panels[idx,j]
            y,sr=sf.read(locate(path))
            if y.ndim==2:y=y.mean(1)
            f,t,x=stft(y,sr,nperseg=int(.045*sr),noverlap=int(.04*sr))
            db=20*np.log10(abs(x)+1.e-10)
            db-=np.percentile(db,30,axis=1)[:,None]
            p.imshow(db,aspect='auto',origin='lower',extent=[t[0],t[-1],f[0],f[-1]],vmin=-4,vmax=30,cmap='inferno')
            p.set_ylim(0,3000 if task=='gibbon' else 7500)
            p.set_title('ABCD'[j]+str(idx+1)+'   '+path.split('/')[-1][:7],fontsize=9)
    fig.savefig(ROOT/'cache'/(task+'-supports.png'),dpi=110)
    plt.close(fig)
if __name__=='__main__':
    show('gibbon',2);show('dcase',4)

