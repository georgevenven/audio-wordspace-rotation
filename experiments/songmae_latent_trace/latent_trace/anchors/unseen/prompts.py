"""Make all ablation texts from one shared, label-free input per recording."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from probe import pivots,links,ENC

ARMS = ("codes","full","anchors","shuffle")
SET1 = ["C1","C2"]
SET2 = ["B1","Z1","B2","Z2"]
RESERVE = ["C3","B3","Z3","C4","B4","Z4"]

def hash_bytes(data):
    return sha256(data).hexdigest()

def package(payload, arm, order=None):
    original=(HERE.parent/"canary_exact.txt").read_text().splitlines()
    anchored=(HERE.parent/"canary_example.txt").read_text().splitlines()
    matrix=np.array(payload["span_similarity"])
    assert np.array_equal(matrix,matrix.T)
    headers=[original[0].replace("canary",payload["song"]),original[1]]
    if arm=="shuffle":
        matrix=matrix[np.ix_(order,order)]
    if arm=="codes": headers.append("Check loudness and neighbouring spans.")
    if arm in ("full","shuffle"): headers.extend(original[2:4])
    if arm=="anchors":
        ids=pivots(matrix,8)
        assert len(ids)==8
        headers.extend([anchored[2],anchored[3],"Anchors "+" ".join(map(str,ids))])
    mat=np.rint(matrix*100).astype(int)
    best=links(matrix)
    for i,s in enumerate(payload["code_spans"]):
        fields=[i,round(s["start_s"]*1000),round(s["end_s"]*1000),s["code"],s["mean_level"],s["peak_mel_bin"]]
        if arm=="anchors":
            fields.extend(["|","-" if i==0 else mat[i,i-1],*best[i],*mat[i,ids]])
        if arm in ("full","shuffle"):
            fields.extend(["|",*mat[i,:i+1]])
        headers.append(" ".join(map(str,fields)))
    return "\n".join([*headers,original[-1],""])

def write_locked(name, txt):
    f=HERE/name
    if f.exists(): assert f.read_text()==txt, f
    else: f.write_text(txt)

def main():
    (HERE/"inputs").mkdir(exist_ok=True)
    demo=json.loads((Path.home()/"Documents/projects/songmae-song-lab/out/canary_spans.json").read_text())
    demo["song"]="canary"
    for arm,original in [("full","canary_exact.txt"),("anchors","canary_example.txt")]:
        assert package(demo,arm)==(HERE.parent/original).read_text()
    rng=np.random.default_rng(20261218)
    manifest={}
    for clip in SET1+SET2+RESERVE:
        payload=json.loads((HERE/"cache"/(clip+".json")).read_text())
        n=len(payload["code_spans"])
        permutation=rng.permutation(n)
        while (permutation==np.arange(n)).any(): permutation=rng.permutation(n)
        runs={}
        for arm in ARMS:
            txt=package(payload,arm,permutation)
            trial=hash_bytes(("trial:"+clip+arm).encode())[:6]
            write_locked("inputs/"+trial+".txt",txt)
            runs[arm]=dict(trial=trial,tokens=len(ENC.encode_ordinary(txt)),sha256=hash_bytes(txt.encode()))
            rows=[r.split(" | ")[0] for r in txt.splitlines() if r[0].isdigit()]
            if arm=="codes": base=rows
            assert rows==base and len(rows)==n
        assert runs["full"]["tokens"]==runs["shuffle"]["tokens"]
        assert runs["full"]["tokens"]<11000
        manifest[clip]=dict(spans=n,shuffle=permutation.tolist(),runs=runs)
        print(clip,n," ".join(f"{arm} {r['trial']} ({r['tokens']})" for arm,r in runs.items()))
    write_locked("manifest.json",json.dumps(manifest,indent=2)+"\n")
    trials=[(clip,arm) for clip in SET1 for arm in ARMS[:3]]
    batches=[trials,[(clip,"shuffle") for clip in SET1],[(c,a) for c in SET2 for a in ARMS[:3]],
             [(c,"shuffle") for c in SET2],[(c,a) for c in RESERVE for a in ARMS]]
    schedule=[]
    for batch,rows in enumerate(batches,1):
        for ix in rng.permutation(len(rows)):
            c,a=rows[ix]
            t=manifest[c]["runs"][a]["trial"]
            schedule.append(f"{len(schedule)+1:02} {batch} {t} {c} {a}")
    write_locked("order.txt","\n".join(schedule)+"\n")

if __name__=="__main__": main()
