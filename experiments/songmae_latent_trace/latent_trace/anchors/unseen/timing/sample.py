"""Independent local timing test. Choose recordings before loading any unit labels for scoring."""
from pathlib import Path
from collections import defaultdict
import json
import sys

import numpy as np
from songmae_lab import presets
from songmae_lab.annotations import recording_stem,load_annotations
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from prepare import DEMO,digest,save

def choose():
    selection=json.loads((D.parent/"selection.json").read_text())
    out={}
    for k,g in selection.items():
        cfg=presets.SPECIES[k]
        blocked=set(g["previous_windows"]+g["previous_fit"]+[DEMO[k]])
        blocked.update(r["name"] for r in g["held_out"]+g["fit"])
        pool=defaultdict(list)
        for rec in load_annotations(presets.DEFAULT_ANNOTATIONS_DIR/cfg.annotations)["recordings"]:
            name=recording_stem(rec)
            bird=rec["recording"]["bird_id"]
            if name in blocked or bird=="bird10": continue
            if not any(e["onset_ms"]<5000 and e["offset_ms"]>0 for e in rec.get("detected_events",[])): continue
            fp=presets.DEFAULT_SPEC_ROOT/cfg.spec_dir/(name+".npy")
            if not fp.exists() or np.load(fp,mmap_mode="r").shape[0]<1000: continue
            pool[bird].append(name)
        # Round-robin by bird, deterministic hash selection within bird.
        rows=sorted((j,digest("note-test-20261218"+s),b,s) for b,stems in pool.items()
                    for j,s in enumerate(sorted(stems,key=lambda s:digest("note-test-20261218"+s))))[:100]
        assert len(rows)==100 and len(set(s for _,_,_,s in rows))==100
        out[k]=[dict(name=s,bird=b) for _,_,b,s in rows]
        print(k,len(pool),"birds",len(rows),"windows")
    save(D/"sample.json",out)

if __name__=="__main__": choose()
