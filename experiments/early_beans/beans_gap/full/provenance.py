"""Check public observation creation dates independently of any benchmark labels or model outputs."""
import csv,json,re
from pathlib import Path
from datetime import datetime,timezone
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
ROOT=Path(__file__).resolve().parent
FILE=ROOT.parent.parent/'beans_crow/cache/metadata.parquet'
URL='https://api.inaturalist.org/v2/observations'

def main():
    pool=pq.read_table(FILE,columns=['source_datasets','source_file_paths','source_audio_ids'],
      filters=[('task','in',['bird-presence','amphibian-presence'])]).to_pylist()
    pairs={(int(re.fullmatch(r'inat_(\d+).wav',r['source_file_paths'][0])[1]),int(r['source_audio_ids'][0].split(':')[1]))
           for r in pool if r['source_datasets']==['inaturalist']}
    needed=sorted(set(k for k,v in pairs))
    print('observations to verify',len(needed),flush=True)
    seen={}
    with requests.Session() as s:
        s.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,status_forcelist=(429,500,502,503,504))))
        for i in range(0,len(needed),200):
            group=needed[i:i+200]
            r=s.get(URL,params={'id':','.join(map(str,group)),'fields':'id,created_at,sounds.id','per_page':200},timeout=35)
            r.raise_for_status()
            for result in r.json()['results']:
                assert result['id'] in group
                d=datetime.fromisoformat(result['created_at']).astimezone(timezone.utc).date().isoformat()
                seen[result['id']]=(d,{p['id'] for p in result.get('sounds',[])})
            print('looked up',i+len(group),'returned',len(seen),flush=True)
    with (ROOT/'source_dates.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['observation','sound','verified_creation_date_utc'])
        for k,v in sorted(pairs):
            d,sounds=seen.get(k,('',set()))
            w.writerow([k,v,d if v in sounds else ''])
    print('verified dates',sum(v in seen.get(k,('',set()))[1] for k,v in pairs))
if __name__=='__main__':main()
