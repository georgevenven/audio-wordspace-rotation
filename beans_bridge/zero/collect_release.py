"""Read BEANS-Zero row groups once. Preserve separate, unopened evaluation columns."""
from common import *
import pyarrow as pa, pyarrow.parquet as pq
import numpy as np
import subprocess, time, sys, shutil

Z=ROOT/'zero'
HOME=ROOT/'cache/zero'
REV='e9e45ffff7500867c885ef74c245c07e66677084'
URL0='https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Zero/resolve/'+REV+'/'
SETTINGS=jread(Z/'config.json')
# Additional detection recordings are for overlap and generalization checks only.
RATES={**{k:v['sample_rate'] for k,v in SETTINGS.items()},'gibbons':9600,'dcase':16000}
assert hashfile(Z/'shards.json')=='639eb2764cf443ac446cf83c37fc46456968e25edd4daada35e52d9c3b4fdca1'
REFS=jread(Z/'shards.json')
SUBSET=HOME/'subset'

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(ref):
    path=HOME/(ref['file']+'.part')
    if not path.exists() or path.stat().st_size<ref['size']:
        assert shutil.disk_usage(HOME).free>10_000_000_000
        print('Request',ref['file'],ref['size'],flush=True)
        subprocess.run(['curl','-fsSL','--retry','5','--retry-all-errors','--connect-timeout','30',
            '--max-time','1000','--limit-rate','18M','--continue-at','-',
            URL0+ref['file'],'-o',str(path)],check=True)
    assert path.stat().st_size==ref['size'] and digest(path)==ref['sha'],path
    return path

def validate(p):
    review=jread(p/'view.json')
    assert digest(p/'waveforms.npz')==review['waveforms']
    assert digest(p/'labels.parquet')==review['sealed']
    with np.load(p/'waveforms.npz',allow_pickle=False) as files:
        assert files.files==[r['key'] for r in review['rows']]
        assert all(H(files[r['key']].tobytes())==r['audio'] for r in review['rows'])
    return review

def process(j,ref):
    folder=SUBSET/str(j)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'view.json').is_file():
        review=validate(folder)
        assert review['source']==ref
        return review
    f=fetch(ref)
    data=pq.ParquetFile(f)
    counts=Counter();rows=[];sealed=[];audio={}
    offset=0
    for i in range(data.num_row_groups):
        t=data.read_row_group(i,columns=['metadata','dataset_name','instruction_text','id'])
        tasks=t['dataset_name'].to_pylist();counts.update(tasks)
        use=[ix for ix,name in enumerate(tasks) if name in RATES]
        if use:
            waves=data.read_row_group(i,columns=['audio'])['audio']
            ids=[]
            for ix in use:
                task=tasks[ix]
                sr=int(json.loads(t['metadata'][ix].as_py())['sample_rate'])
                assert sr==RATES[task],(task,sr)
                raw_id=str(t['id'][ix].as_py())
                k=rank('zero-key',f'{j}/{offset+ix}/{raw_id}')[:32]
                w=waves[ix].values.to_numpy()
                y=np.ascontiguousarray(w[:10*sr],dtype='<f4')
                assert y.ndim==1 and len(y)>0 and np.isfinite(y).all() and k not in audio
                rows.append(dict(task=task,key=k,id=raw_id,source=j,row=offset+ix,rate=sr,
                    frames=len(y),audio=H(y.tobytes()),prompt=t['instruction_text'][ix].as_py()))
                audio[k]=y
                ids.append(k)
            # Carry the selected output column to a separate Parquet without decoding labels in Python.
            raw=data.read_row_group(i,columns=['output']).take(pa.array(use))
            sealed.append(raw.append_column('key',pa.array(ids)))
        offset+=t.num_rows
    assert offset==data.metadata.num_rows
    np.savez(folder/'waveforms.npz',**audio)
    pq.write_table(pa.concat_tables(sealed),folder/'labels.parquet',compression='zstd')
    record=dict(source=ref,counts=dict(counts),rows=rows,waveforms=digest(folder/'waveforms.npz'),
        sealed=digest(folder/'labels.parquet'))
    save(folder/'view.json',record,True)
    assert validate(folder)==record
    data.close()
    # This is the verified, transient download created in fetch. Preserve the smaller verified extracts.
    f.unlink()
    return record

def combine(views):
    seen=set();d=Counter();tasks={t:{} for t in RATES}
    for q in views:
        d.update(q['counts'])
        for r in q['rows']:
            t,k=r['task'],r['key']
            assert k not in seen
            seen.add(k)
            tasks[t][k]=r
    origin=dict(revision=REV,counts=dict(d),shards=[{a:b for a,b in item.items() if a!='rows'} for item in views])
    deps=[Z/'shards.json',Z/'config.json',Path(__file__),ROOT/'docs/zero.md']
    for t,v in tasks.items():
        assert len(v)==d[t]
        p=Z/(t+'.json')
        ordered={k:v[k] for k in sorted(v)}
        if p.exists():assert jread(p)==ordered
        else:save(p,ordered,True)
        print(t,len(v),'distinct clips',len(set(r['audio'] for r in v.values())))
        deps.append(p)
    f=Z/'origin.json'
    if f.exists():assert jread(f)==origin
    else:save(f,origin,True)
    freeze(Z/'release.sha256',[f,*deps])

def main():
    start=time.monotonic()
    views={}
    for j in reversed(range(len(REFS))):
        v=process(j,REFS[j])
        views[j]=v
        print('Validated',j,len(v['rows']),{k:v['counts'].get(k) for k in SETTINGS},
              round(time.monotonic()-start,1),'s',flush=True)
    combine([views[j] for j in range(len(REFS))])
if __name__=='__main__':main()
