"""Fixed energy detector and a deterministic spectral clustering baseline."""
import numpy as np

def detect(spec):
    # 5 ms hop, log-mel values in dB. Suppress low-frequency background.
    energy=10*np.log10(np.sum(10**(spec[15:].astype(float)/10),axis=0))
    active=energy>np.mean(np.percentile(energy,[5,95]))
    runs=np.flatnonzero(np.diff(np.r_[0,active,0])).reshape(-1,2)
    return [(int(a*5),int(b*5)) for a,b in runs if b-a>=2]

def transfer(events,old):
    return [(a,b,t) for a,b in events for s,e,t in old if s<=(a+b)/2<e]

def ward(x):
    """Match the earlier Ward plus cosine silhouette choice of k."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    if len(x)<3: return [0]*len(x)
    x=x-x.mean(0)
    candidates=[AgglomerativeClustering(n_clusters=k,linkage="ward").fit_predict(x)
                for k in range(2,min(13,len(x)))]
    best=max(candidates,key=lambda labels:silhouette_score(x,labels,metric="cosine"))
    return best.tolist()
