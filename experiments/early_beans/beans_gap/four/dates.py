"""Reuse the verified observation list, fetching only additional iNaturalist records."""
from pathlib import Path
from datetime import datetime,timezone
import csv,re,sys
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter
import requests
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'full'))
from provenance import FILE,URL
sys.path.insert(0,str(ROOT))
from evaluate_four import T2
def main():
    pool=pq.read_table(FILE,columns=['source_datasets','source_file_paths','source_audio_ids'],
              filters=[('task','in',list(T2))]).to_pylist()
    pairs={(int(re.fullmatch(r'inat_(\d+).wav',r['source_file_paths'][0])[1]),int(r['source_audio_ids'][0].split(':')[1]))
           for r in pool if r['source_datasets']==['inaturalist']}
    dates={(int(r['observation']),int(r['sound'])):r['verified_creation_date_utc']
           for r in csv.DictReader((ROOT.parent/'full/source_dates.csv').open())}
    additional=pairs-set(dates)
    needed=sorted({p[0] for p in additional})
    print(len(pairs),'iNaturalist pairs',len(needed),'additional observations',flush=True)
    new={}
    with requests.Session() as s:
        s.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,status_forcelist=(429,500,502,503,504))))
        for i in range(0,len(needed),200):
            group=needed[i:i+200]
            r=s.get(URL,params={'id':','.join(map(str,group)),'fields':'id,created_at,sounds.id','per_page':200},timeout=35)
            r.raise_for_status()
            for result in r.json()['results']:
                assert result['id'] in group
                d=datetime.fromisoformat(result['created_at']).astimezone(timezone.utc).date().isoformat()
                for sound in result.get('sounds',[]):
                    new[result['id'],sound['id']]=d
    for pair in additional:dates[pair]=new.get(pair,'')
    assert set(dates)==pairs
    with (ROOT/'source_dates.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['observation','sound','verified_creation_date_utc'])
        for k,v in sorted(pairs):w.writerow([k,v,dates[k,v]])
    print(sum(bool(x) for x in dates.values()),'verified',sum(x>='2025-04-01' for x in dates.values()),'after cutoff')
if __name__=='__main__':main()
