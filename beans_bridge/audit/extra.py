"""Complete the seven bat records and the one category-only bird after the initial bird-only search."""
from fetch import *
BATS='6bd8ad26-218d-4657-8549-c30d69356664'


def linked():
    rows=pq.read_table(META,columns=['task','id','source_audio_ids','source_urls','source_datasets','audio_paths'],
                     filters=[('task','in',[TASK,'t1-snr-mcq'])]).to_pylist()
    result={}
    for r in rows:
        code,=r['source_audio_ids']
        source,=r['source_urls']
        assert source=='https://xeno-canto.org/'+code[2:] and r['source_datasets']==['xeno-canto']
        assert len(r['audio_paths'])==1
        key=Path(r['audio_paths'][0]).stem
        entry=result.setdefault(code,dict(regression=[],mcq=[],audio=key,source=source))
        assert key==entry['audio']
        entry['regression' if r['task']==TASK else 'mcq'].append(r['id'])
    assert len(rows)==1004 and len(result)==398 and len({v['audio'] for v in result.values()})==398
    return result


def extra():
    check(A/'provenance.sha256')
    p=CACHE/'supplement.json'
    earlier=archived()
    remaining=sorted(linked().keys()-earlier.keys())
    if not p.exists():
        with client() as s:
            r=s.get(API+'/occurrence/search',params={'catalogNumber':remaining,'limit':100},timeout=32)
            r.raise_for_status()
            found={}
            for v in r.json()['results']:
                ds=v['datasetKey']
                if ds not in [DS,BATS]:continue
                code=v['catalogNumber']
                assert code in remaining and v['occurrenceID'].endswith('/'+code) and code not in found
                text=v.get('fieldNotes') or ''
                found[code]=dict(gbif=int(v['key']),note=text,digest=H(text),crawl=v['crawlId'],license=v.get('license'),dataset=ds)
            assert set(found)==set(remaining)
            save(p,found,True)
    data=jread(p)
    assert set(data)==set(remaining)
    return {**{k:dict(**v,dataset=DS) for k,v in earlier.items()},**data}


def main():
    records=extra()
    assert set(records)==set(linked())
    info={k:{i:j for i,j in v.items() if i!='note'} for k,v in records.items()}
    save(A/'all_sources.json',info,True)
    freeze(A/'all_sources.sha256',[A/'all_sources.json',A/'provenance.sha256',Path(__file__)])
    print(len(records),'records',Counter(v['dataset'] for v in records.values()))


if __name__=='__main__':main()

