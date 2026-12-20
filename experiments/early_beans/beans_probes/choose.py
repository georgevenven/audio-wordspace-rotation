"""Select salted, recorded-source matched panels. Does not read any earlier predictions."""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import csv,json,re,sys
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'beans_groups'))
from features import path_map
TASKS=['bird-presence','amphibian-presence','insect-presence','mammal-presence']
META=BASE/'beans_crow/cache/metadata.parquet'
def h(k,s):return sha256(('field-probes-v1/'+k+'/'+s).encode()).hexdigest()
def release():
    assert sha256(META.read_bytes()).hexdigest()=='1ae8b0a890b71a0dcc8cb4b96806315aeaa50f5a9c04082ecdf21cfc53c1776f'
    return pq.read_table(META,filters=[('task','in',TASKS)]).to_pylist()
def choose():
    paths=path_map()
    avoid=set(json.loads((BASE/'beans_groups/measurements.json').read_text()))
    for folder in ['beans_presence','beans_presence/transfer','beans_alignment','beans_crow','beans_tier4']:
        avoid|={'audio/'+w.stem[:2]+'/'+w.name for w in (BASE/folder/'cache').glob('*.wav')}
    dates={(int(r['observation']),int(r['sound'])):r['verified_creation_date_utc'] for r in csv.DictReader((BASE/'beans_gap/four/source_dates.csv').open())}
    cells=defaultdict(list);bg={}
    for q in release():
        p=q['audio_paths'][0]
        if q['source_datasets']!=['inaturalist'] or p in avoid:continue
        a=int(re.fullmatch(r'inat_(\d+).wav',q['source_file_paths'][0])[1]);b=int(q['source_audio_ids'][0].split(':')[1])
        if dates[a,b]<'2025-04-01' or sf.info(paths[p]).duration<1.:continue
        sp=json.loads(q['metadata'])['species']
        r=dict(id=q['id'],task=q['task'],path=p)
        cells[q['task'],q['messages'][1]['content']].append((r,sp,a,b))
        bg[p]=(a,b)
    used=set();obs=set();sounds=set();test=[];info={}
    # Fill the least flexible cells first, using a three-recording species cap within each cell.
    for key,pool in sorted(cells.items(),key=lambda kv:(sum(min(3,u) for u in Counter(v[1] for v in kv[1]).values()),kv[0])):
        hist=Counter()
        for r,sp,a,b in sorted(pool,key=lambda x:h('select',x[0]['id'])):
            if r['path'] in used or a in obs or b in sounds or hist[sp]>=3:continue
            test.append(r);hist[sp]+=1
            used.add(r['path']);obs.add(a);sounds.add(b)
            if sum(hist.values())==60:break
        assert sum(hist.values())==60,(key,sum(hist.values()))
        info['/'.join(key)]=dict(n=sum(hist.values()),species=len(hist),eligible=len(pool))
    assert len(test)==len(used)==480
    refs=[]
    for p in sorted(bg,key=lambda p:h('scale',p)):
        a,b=bg[p]
        if p in used or a in obs or b in sounds:continue
        used.add(p);obs.add(a);sounds.add(b);refs.append(p)
        if len(refs)==128:break
    assert len(refs)==128
    test.sort(key=lambda r:(TASKS.index(r['task']),h('order',r['id'])))
    return test,refs,info
def main():
    test,refs,info=choose()
    for k,x in [('manifest',test),('reference',refs),('strata',info)]:
        (ROOT/(k+'.json')).write_text(json.dumps(x,indent=1)+'\n')
    print(len(test),len(refs),info)
if __name__=='__main__':main()
