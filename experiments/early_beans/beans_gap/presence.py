"""Per-recording bird, amphibian, insect and mammal decisions with fixed Perch 2.0 weights.

Usage: python presence.py recording.wav [recording2.flac ...]
Applies BEANS-Next's first-ten-seconds convention. Scores are uncalibrated
class masses. A true decision denotes enrichment over the nominal training share.
"""
from pathlib import Path
from hashlib import sha256
import argparse,csv,json,sys
import numpy as np
from scipy.special import softmax
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from perch_run import MODEL,ort,excerpt,windows
COUNTS={'Aves':1367553,'Amphibia':55051,'Insecta':63366,'Mammalia':15389}
TOTAL=1542778

class Presence:
    def __init__(self):
        table=ROOT/'perch/groups.csv'
        if sha256(table.read_bytes()).hexdigest()!='f7e5909095c338a4975457f2052bd7080328d7ee379aeedbf328059a4c6bf6ea':
            raise ValueError('Taxonomy table did not match the fixed model')
        if sha256(MODEL.read_bytes()).hexdigest()!='bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f':
            raise ValueError('Unexpected Perch weights')
        with table.open() as f:self.groups=np.array([row['group'] for row in csv.DictReader(f)])
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(MODEL),sess_options=opts,providers=['CPUExecutionProvider'])
    def predict(self,path):
        y=excerpt(path)
        if not len(y) or not np.isfinite(y).all():
            raise ValueError('Input is empty or contains invalid samples')
        if np.any(y):
            x=windows(y).astype(np.float32)
            logits=self.model.run(['label'],{'inputs':x})[0]
            score=softmax(logits.astype(np.float64),axis=1).mean(0)
            if not np.isfinite(score).all():raise ValueError('Invalid model output')
        else:
            score=np.zeros(len(self.groups))
        result={}
        for name,n in COUNTS.items():
            mass=float(score[self.groups==name].sum())
            result[name]=dict(score=mass,threshold=n/TOTAL,present=mass>n/TOTAL)
        return dict(file=str(path),seconds=len(y)/16000,groups=result)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',nargs='+',type=Path)
    model=None
    for name in parser.parse_args().files:
        if model is None:model=Presence()
        print(json.dumps(model.predict(name)))
