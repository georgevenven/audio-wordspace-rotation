"""Independent raw-response and release check, including option order and paired orientation."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,csv,re
import pyarrow.parquet as pq
import soundfile as sf
import numpy as np
ROOT=Path(__file__).resolve().parent
PAIR=ROOT/'paired'
def get(p):return json.loads(p.read_text())
def answers(path):
    s=path.read_text().replace('С','C').replace('\u200b','')
    assert not re.search(r'[^\s0-9ABCD]',s)
    return re.findall(r'[A-D]',s)

def main():
    meta=ROOT.parent/'beans_crow/cache/metadata.parquet'
    records={r['id']:r for r in pq.read_table(meta,filters=[('task','in',['t1-description-mcq','t2-behavior'])]).to_pylist()}
    def truth(uid):return records[uid]['messages'][1]['content'].strip().upper()
    def choices(uid):
        line=records[uid]['messages'][0]['content']
        opts=re.split(r'(?:^|\s)([a-d])\)\s+',line)
        return {label.upper():s.rstrip(', ').strip() for label,s in zip(opts[1::2],opts[2::2])}
    data=get(ROOT/'manifest.json')+get(ROOT/'behavior.json')+get(PAIR/'manifest.json')
    assert len(data)==len({r['id'] for r in data})==len({r['path'] for r in data})==336
    seen=set()
    for r in data:
        p=ROOT/'cache'/Path(r['path']).name
        assert sha256(p.read_bytes()).hexdigest()==p.stem
        assert records[r['id']]['audio_paths']==[r['path']]
        with sf.SoundFile(p) as f:
            clip=f.read(f.samplerate*10,dtype='float32',always_2d=True).mean(axis=1)
            seen.add(sha256(clip.tobytes()).hexdigest())
    assert len(seen)==336
    prev={p.stem for d in ('beans_crow','beans_tier4') for p in (ROOT.parent/d/'cache').glob('*.wav')}
    assert not ({Path(r['path']).stem for r in data}&prev)
    for d in [ROOT,PAIR]:
        for code,j in get(d/'audit.json').items():
            assert j['model']=='gpt-6.3-astra' and j['runCount']==1 and j['status']=='completed'
            assert j['entire_prompt_verified'] and ('/inputs/'+code+'.txt') in j['soleCommand']
    pilot=get(ROOT/'summary.json')
    cards=get(ROOT/'profiles.json')
    byid={r['id']:r for r in cards}
    for k,code in [('neural','d24'),('text','b37'),('wrong','a61'),('mel','f59')]:
        prompt=(ROOT/'inputs'/f'{code}.txt').read_text()
        lines=[re.sub(r'^[0-9]{2} ','',l) for l in prompt.splitlines() if re.match(r'^\d\d ',l)]
        raw=answers(ROOT/'responses'/f'{code}.txt')
        assert len(lines)==len(raw)==144
        for r,c,l in zip(data[:144],cards,lines):
            assert c['id']==r['id']
            assert l==('' if k=='text' else c[k]+' | ')+r['options']
            assert c['wrong']==byid[c['donor']]['neural'] and c['id']!=c['donor']
        ok=[p==truth(r['id']) for p,r in zip(raw,data)]
        assert sum(ok[:96])==pilot['t1-description-mcq']['hits'][k]
        assert sum(ok[96:])==pilot['t2-behavior']['hits'][k]
    text=get(PAIR/'options.json')
    lines=[l for l in (PAIR/'inputs/e02.txt').read_text().splitlines() if re.match(r'^\d\d ',l)]
    raw=answers(PAIR/'responses/e02.txt')
    assert len(lines)==len(text)==len(raw)==192
    hits=0
    for l,m,x in zip(lines,text,raw):
        labels=choices(m['id'])
        assert l[3:]==', '.join(a+') '+labels['ABCD'[j]] for a,j in zip('abcd',m['order']))
        hits+=('ABCD'.index(truth(m['id']))==m['order']['ABCD'.index(x)])
    result=get(PAIR/'summary.json')
    assert hits==result['text']['permuted']['text']
    pairs=get(PAIR/'pairs.json')
    bank=get(PAIR/'evidence.json')
    complete={p[k] for p in pairs for k in ('one','two')}
    assert complete=={m['id'] for m in text}=={r['id'] for r in data[144:]}
    for k,code in [('neural','p21'),('reversed','v81'),('mel','h34'),('direct','k75'),('combined','w16')]:
        lines=(PAIR/'inputs'/f'{code}.txt').read_text().splitlines()
        texts=[l[3:] for l in lines if re.match(r'^\d\d ',l)]
        signals=[l for l in lines if l.startswith('1) ')]
        outputs=answers(PAIR/'responses'/f'{code}.txt')
        assert len(outputs)==len(texts)==len(signals)==len(pairs)==96
        hits=0
        for p,t,s,x in zip(pairs,texts,signals,outputs):
            a,b=(p['two'],p['one']) if k=='reversed' else (p['one'],p['two'])
            tags=bank['neural' if k=='reversed' else k]
            assert s==f'1) {tags[a]} | 2) {tags[b]}'
            assert t==f"A) {p['A']} | B) {p['B']}"
            hits+=p[x]==choices(a)[truth(a)]
        assert hits==result['paired']['by_mode'][k]['total']
    # Check the precise orientation test with a separate dynamic program over assignments.
    x=np.array(answers(PAIR/'responses/p21.txt'))
    y=np.array(answers(PAIR/'responses/v81.txt'))
    total=Counter({0:1})
    for src in ('inaturalist','xeno-canto'):
        dp=Counter({(0,0):1})
        for p,u,v in zip(pairs,x,y):
            if p['source']!=src:continue
            nxt=Counter()
            for (a,pts),count in dp.items():
                for z in ('A','B'):
                    nxt[(a+int(z=='A'),pts+int(u==z)+int(v!=z))]+=count
            dp=nxt
        tmp=Counter()
        for (a,z),c in dp.items():
            if a==24:
                for prior,w in total.items():tmp[prior+z]+=w*c
        total=tmp
    obs=sum(int(a==p['gold'])+int(b!=p['gold']) for a,b,p in zip(x,y,pairs))
    prob=sum(c for z,c in total.items() if abs(z-96)>=abs(obs-96))/sum(total.values())
    assert abs(prob-result['paired']['two_sided_p'])<1e-12
    print('Validated 336 unique field clips, all 10 complete prompts, released answers and orientation randomization.',obs,prob)
if __name__=='__main__':main()
