"""Show the model only the time order and the top-four event cosine matches."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from evaluate import ENC

HEADER="""Assign acoustic types to the automatically detected sounds from one recording. Each row is one sound, numbered from 1 in time order. Each ID is followed by its four closest other sounds, written as ID=score. Scores are cosine similarities between centered audio encoder vectors, multiplied by 100. Higher means closer. A nearest neighbor can still be a weak match. Each list shows only four neighbors, so an unlisted pair may also be similar.
Use one uppercase letter per type. Give repeats the same letter whether adjacent or far apart. Consider shared neighbors, chains of strong matches and repeated sequences. Avoid splitting a coherent cluster unless the evidence supports it.
"""
END="""Give one line per sound, in order, with the numeric ID then one space then its letter. Include every ID exactly once."""

def graph(x):
    f=x.astype(float)-x.astype(float).mean(0)
    f/=np.linalg.norm(f,axis=1,keepdims=True)
    sim=f@f.T
    np.fill_diagonal(sim,-np.inf)
    ix=np.argsort(-sim,axis=1,kind="stable")[:,:4]
    values=np.rint(100*np.take_along_axis(sim,ix,axis=1)).astype(int)
    return ix,values

def render(means):
    ix,values=graph(means)
    lines=[str(i+1)+" "+" ".join(f"{j+1}={s}" for j,s in zip(js,v)) for i,(js,v) in enumerate(zip(ix,values))]
    return HEADER+"\n".join(lines)+"\n"+END+"\n"

def write(name,text):
    path=HERE/name
    if path.exists(): assert path.read_text()==text
    else: path.write_text(text)

def main():
    items={}
    schedule=(HERE.parent/"order.txt").read_text()
    files=sorted((HERE.parent/"timing/acoustic").glob("*.npz"))
    assert len(files)==12
    for i,f in enumerate(np.random.default_rng(73).permutation(files),49):
        c=f.stem
        x=np.load(f)["means"]
        txt=render(x)
        h=sha256(txt.encode()).hexdigest()
        t=h[:6]
        write("inputs/"+t+".txt",txt)
        schedule+=f"{i} 6 {t} {c} neighbors\n"
        items[c]=dict(trial=t,sha256=h,tokens=len(ENC.encode_ordinary(txt)),count=len(x))
    write("order.txt",schedule)
    write("manifest.json",json.dumps(items,indent=2)+"\n")
    print("tokens",sum(r["tokens"] for r in items.values()))
if __name__=="__main__": main()
