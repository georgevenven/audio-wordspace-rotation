"""BEANS-Next public recording cache and deterministic design helpers."""
from pathlib import Path
import json, hashlib, os
from collections import Counter
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OFFICIAL=BASE/'beans_tier4/official'
RELEASE='bef51eaa9cba023266505ccbd276f87e19c7fef1'
META=BASE/'beans_crow/cache/metadata.parquet'
URL='https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/resolve/'+RELEASE+'/test/'
MDIG='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
MODEL_REV='d47970abb03ad01c575bd98ed21932283d00eaa0'
D=ROOT/'data'
S=ROOT/'scenes'
C=ROOT/'crow'
T=ROOT/'tier4'
P=ROOT/'presence'
I=ROOT/'instruments'
LABELS=['bird-presence','amphibian-presence','mammal-presence','insect-presence']
T4={'crow':'crow-4way','otter':'giant-otter-4way','unseen':'unseen-species-4way','gibbon':'gibbon-fewshot-detection-balanced','dcase':'dcase-fewshot-detection-balanced'}
ATTRS=['vocalization-order','highest-pitch','lowest-pitch','longest-vocalization','vocalization-frequency']
T3=['t3-species-by-'+a+'-'+s for a in ATTRS for s in ['mcq','oe']]
CACHES=['beans_bridge/cache/audio','beans_tier4/cache','beans_crow/cache','beans_alignment/cache','beans_gap/four/cache','beans_gap/full/cache','beans_presence/transfer/cache','beans_presence/cache','beans_probes/cache']
def H(x):
    return hashlib.sha256(x.encode() if isinstance(x,str) else x).hexdigest()
def hashfile(p):
    return H(Path(p).read_bytes())
def rank(salt,x):
    return H('bridge.1/'+salt+'/'+str(x))
def jread(p):
    return json.loads(Path(p).read_text())
def save(p,obj,small=False):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    s=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=None if small else 1,separators=(',',':') if small else None)
    tmp=p.with_suffix('.partial.'+str(os.getpid()))
    tmp.write_text(s+'\n')
    tmp.replace(p)
def questions(tasks=None):
    """Strip the assistant turn and all source, label and metadata fields before materializing a stimulus."""
    import pyarrow.parquet as pq
    assert hashfile(META)==MDIG
    table=pq.read_table(META,columns=['tier','task','id','audio_paths','messages'],filters=[('task','in',list(tasks))] if tasks else None)
    out={}
    for row in table.to_pylist():
        m=row['messages'][0]
        assert m['role']=='user'
        item=dict(id=row['id'],task=row['task'],tier=row['tier'],paths=row['audio_paths'],question=m['content'])
        out.setdefault(item['task'],[]).append(item)
    for v in out.values():v.sort(key=lambda r:rank('question',r['id']))
    return out
def locate(name,required=True):
    x=Path(name).name
    for d in CACHES:
        p=BASE/d/x
        if p.is_file():
            return p
    if required:raise FileNotFoundError(x)
    return None
def freeze(manifest,files):
    files=sorted(set(Path(f) for f in files),key=str)
    text=''.join(f'{hashfile(f)}  {f.relative_to(ROOT)}\n' for f in files)
    p=Path(manifest)
    if p.exists(): assert p.read_text()==text,(manifest,'would replace different evidence')
    else:p.write_text(text)
def check(manifest):
    for line in Path(manifest).read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashfile(ROOT/n)==h,n
