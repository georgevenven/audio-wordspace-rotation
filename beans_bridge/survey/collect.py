"""Fill a separate research cache for the remaining public classification and detection tasks."""
from common import ROOT,check,hashfile,jread,save,freeze
from zero import collect_release as upstream
from pathlib import Path
from collections import Counter
import shutil
import sys
import time
import numpy as np
import json
import pyarrow as pa
import pyarrow.parquet as pq
from common import rank,H

A=ROOT/'survey'
CONFIG=ROOT/'cache/zero/scorer/beans_zero/beans_zero_dataset_config.json'
assert hashfile(CONFIG)=='cd2b35bbb737f50655f6f054c4eda4a5733cb81d86965e0a15e46b413fc71660'
CATALOG={r['name']:r for r in jread(CONFIG)['metadata']['components'] if r['task'] in ('classification','detection')}
SETTINGS={k:v for k,v in CATALOG.items() if k not in ('dcase','gibbons','zf-indiv','call-type','lifestage')}
SUBSET=ROOT/'cache/survey/clips'


def extract(j,ref):
    # Some sources store original recording rates, including different rates within a task.
    folder=SUBSET/str(j)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'view.json').exists():
        old=upstream.validate(folder)
        assert old['source']==ref
        return old
    part=upstream.fetch(ref)
    f=pq.ParquetFile(part)
    offset=0
    rows=[];sealed=[];counts=Counter()
    with (folder/'waveforms.npz').open('wb') as out:
        import zipfile,io
        with zipfile.ZipFile(out,'w',allowZip64=True) as archive:
            for i in range(f.num_row_groups):
                table=f.read_row_group(i,columns=['metadata','dataset_name','instruction_text','id'])
                tasks=table['dataset_name'].to_pylist()
                counts.update(tasks)
                chosen=[k for k,t in enumerate(tasks) if t in SETTINGS]
                if chosen:
                    waves=f.read_row_group(i,columns=['audio'])['audio']
                    keys=[]
                    for ix in chosen:
                        sr=int(json.loads(table['metadata'][ix].as_py())['sample_rate'])
                        assert 1000<=sr<=1_000_000,sr
                        raw_id=str(table['id'][ix].as_py())
                        key=rank('zero-key',f'{j}/{offset+ix}/{raw_id}')[:32]
                        values=waves[ix].values.to_numpy()
                        x=np.ascontiguousarray(values[:10*sr],dtype='<f4')
                        assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
                        rows.append(dict(task=tasks[ix],key=key,id=raw_id,source=j,row=offset+ix,
                            rate=sr,frames=len(x),total=len(values),audio=H(x.tobytes()),
                            prompt=table['instruction_text'][ix].as_py()))
                        buf=io.BytesIO()
                        np.save(buf,x,allow_pickle=False)
                        archive.writestr(key+'.npy',buf.getvalue())
                        keys.append(key)
                    raw=f.read_row_group(i,columns=['output']).take(pa.array(chosen))
                    sealed.append(raw.append_column('key',pa.array(keys)))
                offset+=table.num_rows
    assert offset==f.metadata.num_rows
    f.close()
    pq.write_table(pa.concat_tables(sealed),folder/'labels.parquet',compression='zstd')
    record=dict(source=ref,counts=dict(counts),rows=rows,waveforms=upstream.digest(folder/'waveforms.npz'),
         sealed=upstream.digest(folder/'labels.parquet'))
    save(folder/'view.json',record,True)
    assert upstream.validate(folder)==record
    # This transient file is our hash-verified second download, not a user file.
    part.unlink()
    return record


def collect(limit=None):
    check(ROOT/'zero/release.sha256')
    original=jread(ROOT/'zero/origin.json')
    assert len(SETTINGS)==16
    expected={k:n for k,n in original['counts'].items() if k in SETTINGS}
    assert len(expected)==16
    # Reuse the same hash-verifying downloader with an independent local destination.
    upstream.HOME=SUBSET.parent
    SUBSET.mkdir(parents=True,exist_ok=True)
    pieces={}
    start=time.monotonic()
    for j in reversed(range(len(upstream.REFS))):
        assert shutil.disk_usage(SUBSET).free>60_000_000_000
        shard=extract(j,upstream.REFS[j])
        assert shard['counts']==original['shards'][j]['counts']
        pieces[j]=shard
        print('Verified',j,len(shard['rows']),'questions',round(time.monotonic()-start,1),'seconds',flush=True)
        if limit==len(pieces):
            return
    views={k:{} for k in SETTINGS}
    sources=[]
    for j in sorted(pieces):
        part=pieces[j]
        sources.append({k:v for k,v in part.items() if k!='rows'})
        for r in part['rows']:
            records=views[r['task']]
            assert r['key'] not in records
            records[r['key']]=r
    files=[Path(__file__),CONFIG,ROOT/'zero/collect_release.py',ROOT/'zero/release.sha256',ROOT/'docs/survey.md']
    assert sum(map(len,views.values()))==len({k for q in views.values() for k in q})
    for name,records in views.items():
        assert len(records)==expected[name]
        path=A/(name+'.json')
        obj={k:records[k] for k in sorted(records)}
        if path.exists():assert obj==jread(path)
        else:save(path,obj,True)
        files.append(path)
        print(name,len(obj),'unique',len({r['audio'] for r in obj.values()}),'seconds of audio',
              round(sum(r['frames']/r['rate'] for r in obj.values())))
    p=A/'origin.json'
    save(p,dict(revision=upstream.REV,shards=sources,counts=expected),True)
    freeze(A/'release.sha256',files+[p])


if __name__=='__main__':collect(1 if 'test' in sys.argv else None)
