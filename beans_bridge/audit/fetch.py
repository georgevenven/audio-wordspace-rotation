"""Fetch public notes by catalogue ID for an isolated, post-scoring audit."""
from common import *
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DS='b1047888-ae52-4179-9dd5-5448ea342a24'
API='https://api.gbif.org/v1'
A=ROOT/'audit'
CACHE=ROOT/'cache/eval_audit'
TASK='t1-snr-regression'
SEED='snr-blind-audit'


def subjects():
    check(I/'consistency.sha256')
    assert hashfile(META)==MDIG
    rows=pq.read_table(META,columns=['id','source_datasets','source_audio_ids','source_urls','audio_paths'],
                        filters=[('task','=',TASK)]).to_pylist()
    assert len(rows)==397
    out={}
    for r in rows:
        code,=r['source_audio_ids']
        url,=r['source_urls']
        wave,=r['audio_paths']
        assert code[:2]=='XC' and code[2:].isdigit() and r['source_datasets']==['xeno-canto']
        assert url=='https://xeno-canto.org/'+code[2:] and code not in out
        out[code]=dict(id=r['id'],audio=Path(wave).stem,source=url)
    return out


def client():
    s=requests.Session()
    s.headers['User-Agent']='Bioacoustic benchmark metadata audit/1.0 (public catalogue IDs, research)'
    retry=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])
    s.mount('https://',HTTPAdapter(max_retries=retry))
    return s


def fetch(session,number,part):
    target=CACHE/(str(number)+'.json')
    if not target.exists():
        r=session.get(API+'/occurrence/search',params={'catalogNumber':part,'datasetKey':DS,'limit':100},timeout=(12,60))
        r.raise_for_status()
        result=r.json()
        assert result['endOfRecords'] and len(result['results'])==result['count']
        found={}
        for record in result['results']:
            assert record['datasetKey']==DS
            code=record['catalogNumber']
            assert code in part and code not in found
            assert record['occurrenceID'].endswith('/'+code)
            v=record.get('fieldNotes') or ''
            found[code]=dict(gbif=int(record['key']),note=v,digest=H(v),crawl=record['crawlId'],license=record.get('license'))
        save(target,dict(request=part,records=found),True)
    data=jread(target)
    assert data['request']==part
    return data['records']


def archived():
    keys=sorted(subjects())
    records={}
    for j in range(0,len(keys),28):
        p=jread(CACHE/(str(j)+'.json'))
        assert p['request']==keys[j:j+28]
        for k,a in p['records'].items():
            assert k in p['request'] and k not in records and H(a['note'])==a['digest']
            records[k]=a
    return records


def main():
    CACHE.mkdir(exist_ok=True)
    codes=sorted(subjects())
    with client() as s:
        for j in range(0,len(codes),28):
            part=codes[j:j+28]
            data=fetch(s,j,part)
            print(j,len(data),'/',len(part),flush=True)
    found=archived()
    index={k:{m:v for m,v in r.items() if m!='note'} for k,r in found.items()}
    source=dict(dataset=DS,doi='10.15468/qv0ksn',requested=len(codes),missing=sorted(set(codes)-found.keys()),records=index)
    p=A/'provenance.json'
    if p.exists():assert source==jread(p)
    else:save(p,source,True)
    freeze(A/'provenance.sha256',[p,Path(__file__),A/'plan.md',I/'consistency.sha256'])
    print('Found',len(index),'notes',sum(bool(v['note']) for v in found.values()))


if __name__=='__main__':main()

