"""Independent portable verification of the prompts, responses, assignments and point estimates."""
from base64 import b64decode
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
from math import isclose
from pathlib import Path
import csv
import json
import re
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
TAGS=['j47','r12','h68','p31']
ARMS=['song','swap','shuffle','mel']
METRICS=['first','return','length','novel']
TRANS=str.maketrans('DM','MD')


def read(name):
    return (ROOT/name).read_text(encoding='utf8')


def load(name):
    return json.loads(read(name+'.json'))


def same(a,b):
    assert isclose(a,b,abs_tol=1e-11,rel_tol=1e-10),(a,b)


def digest(text):
    return sha256(text.encode()).hexdigest()


def hashes(audio):
    for file in sorted(ROOT.glob('*.sha256')):
        if file.name=='listening.sha256' and not audio:
            continue
        for line in file.read_text().splitlines():
            h,p=line.split('  ',1)
            assert sha256((ROOT/p).read_bytes()).hexdigest()==h,p


def derive(text,length):
    a,b,c,d=text
    tail='N' if c+d=='XX' else 'B' if c+d in ('DM','MD') else ('D' if 'D' in c+d else 'M')
    changed='N' if length is None else text[length].replace('X','N')
    return a+tail+changed+('Y' if c=='X' or d=='X' else 'N')


def setup():
    rows=load('cases')
    audio=load('audio')
    assert len(rows)==len(audio)==96
    seen={k:set() for k in ('path','source','pcm_hash','segment_hash','bg')}
    strata=defaultdict(list)
    for i,(r,a) in enumerate(zip(rows,audio,strict=True),1):
        assert r['id']==a['id']==f'{i:02d}'
        assert r['panel'] in ('replay','new') and r['taxon'] in ('crow','otter')
        assert r['refs'] in ('DM','MD') and set(r['arms'].values())==set(ARMS)
        refs=r['files'][:2];events=r['files'][2:]
        assert len(events)==4
        lookup={f['label']:n for f,n in zip(refs,r['refs'])}
        assert len(lookup)==2
        answer=''.join(lookup.get(f['label'],'X') for f in events)
        assert answer[:2] in ('DM','MD') and answer==r['transcript']
        assert r['slots']==''.join('LR'['DM'.index(ch)] if r['refs']=='DM' else 'RL'['DM'.index(ch)] for ch in answer[:2])+r['slots'][2:]
        assert [r['types'][k] for k in 'LR'+r['slots']]==[f['label'] for f in r['files']]
        assert len(set(r['types'].values()))==len(r['types'])
        assert r['gold']==derive(answer,r['stretch'])
        assert r['bg']['path'] not in seen['bg']
        seen['bg'].add(r['bg']['path'])
        source_hashes={x:{f[x] for f in a['files']} for x in ('pcm_hash','segment_hash')}
        for k,values in {'path':{f['path'] for f in r['files']},
                         'source':{(r['taxon'],f['source_id']) for f in r['files']},**source_hashes}.items():
            assert len(values)==(6 if r['panel']=='new' else 2+answer.count('X'))
            assert seen[k].isdisjoint(values)
            seen[k].update(values)
        if r['panel']=='replay':
            for j,ch in enumerate(answer):
                if ch in 'DM':
                    pos=r['refs'].index(ch)
                    assert events[j]==refs[pos] and a['hashes'][j+2]!=a['hashes'][pos]
        pos=0
        for j,(start,end) in enumerate(a['intervals']):
            assert start==pos and end-start==(9600 if r['stretch']==j else 6400)
            pos=end+(1600,6400,1600,0)[j]
        assert [f['samples'] for f in a['clips']]==[6400,6400,pos]
        strata[r['block']].append(r)
    assert len(seen['path'])==472 and len(seen['bg'])==96 and seen['bg'].isdisjoint(seen['path'])
    for g in strata.values():
        assert len(g)==8 and len(set((r['taxon'],r['panel']) for r in g))==1
        assert Counter((r['refs'],r['slots'][0]) for r in g)==Counter({(q,n):2 for q in ('DM','MD') for n in 'LR'})
        assert Counter(''.join(sorted(set(r['slots'][2:])&set('LR'))) for r in g)==Counter({'':2,'LR':2,'L':2,'R':2})
        assert sum('X' in r['transcript'] for r in g)==4
        for tag in TAGS:
            assert Counter(r['arms'][tag] for r in g)==Counter({arm:2 for arm in ARMS})
    assert Counter((r['panel'],r['taxon']) for r in rows)=={('new','crow'):24,('new','otter'):40,('replay','crow'):8,('replay','otter'):24}
    print('Verified 472 distinct foreground recordings, 96 backgrounds, assigned names, annotations and durations.')
    return rows


def inventory():
    check=load('coverage')
    counts={}
    for k in (4,6,8,12):
        items=load('codes'+str(k))
        counts[k]=0
        for enc in ('song','mel'):
            n=0
            for item in items:
                a,b,*qs=map(set,item[enc])
                assert len(set.union(a,b,*qs))==k
                n+=sum(bool((a-b|b-a)&q) for q in qs[:2])
            assert n==check['by_size'][str(k)][enc]['events_exclusive']
            counts[k]+=n
        assert counts[k]==check['by_size'][str(k)]['total']
    assert max(counts,key=lambda k:(counts[k],k))==check['selected']==4
    assert load('codes')==load('codes4')


def decode(rows):
    audit=load('audit')
    codes=load('codes')
    slots=defaultdict(dict)
    table={(q['id'],q['tag']):q for q in csv.DictReader(read('decoded.csv').splitlines())}
    header=None
    invalid=[]
    for tag in TAGS:
        a=audit[tag]
        assert (a['executed'],a['reasoning'],a['tier'],a['status'])==('gpt-6.3-astra','low','default','completed')
        assert a['commands']==a['runs']==1 and not a['other_tools']
        assert a['command'].endswith('/inputs/'+tag+".txt'")
        assert a['prompt_matches'] and a['reply_matches'] and a['request_matches'] and a['complete']
        request=read('inputs/'+tag+'.txt')
        assert len(request)==a['characters']==load('sizes')[tag]['characters']
        lines=request.splitlines()
        if header is None:
            header=lines[:-96]
        assert header==lines[:-96]
        response=read('responses/'+tag+'.txt').splitlines()
        assert len(response)==96
        for r,c,prompt,reply in zip(rows,codes,lines[-96:],response,strict=True):
            arm=r['arms'][tag]
            i=r['id']
            entries=prompt.split()
            assert len(entries)==11 and entries[0]==c['id']==i and entries[5]==':' and entries[8]=='|'
            names=entries[1][0]+entries[3][0]
            assert names==(r['refs'].translate(TRANS) if arm=='swap' else r['refs'])
            strings=[entries[j] for j in (2,4,6,7,9,10)]
            for j,w in enumerate(strings):
                orig=c['mel' if arm=='mel' else 'song'][j]
                assert len(w)==len(orig)==(12 if r['stretch']==j-2 else 8)
                if arm=='shuffle':
                    key=lambda t:digest(f'dax-mip-1/time/{i}/{j}/{t}')
                    assert w==''.join(orig[t] for t in sorted(range(len(w)),key=key))
                else:
                    assert w==orig
            value=''.join(ch for ch in reply if unicodedata.category(ch)!='Cf' and not ch.isspace())
            assert value[:2]==i and len(value)==10
            transcript=value[2:6]
            assert set(transcript)<=set('DMX')
            decisions=''
            for j,(ch,valid) in enumerate(zip(value[6:],('DM','DMBN','DMN','YN'),strict=True)):
                if ch not in valid:
                    invalid.append((tag,i,j,ch))
                    ch='?'
                decisions+=ch
            assert table[i,tag]['transcript']==transcript and table[i,tag]['answers']==decisions
            if arm=='swap':
                decisions=decisions.translate(TRANS)
                transcript=transcript.translate(TRANS)
            slots[i][arm]=dict(tag=tag,answers=decisions,transcript=transcript)
    assert invalid==[('h68','02',2,'B')],invalid
    assert len(table)==384
    print('Checked all 384 prompt rows and decoded eight outputs per row. One invalid duration letter counted wrong.')
    return slots


def randomization(group,slots):
    strata=defaultdict(list)
    for r in group:
        strata[r['block'],r['refs']].append(r)
    ways=[1]
    for (block,names),g in sorted(strata.items()):
        nxt=[0]*(len(ways)+8)
        for mask in range(16):
            if mask.bit_count()!=2:continue
            points=sum(slots[r['id']][arm]['answers'][0]==names[(mask>>j)&1] for j,r in enumerate(g) for arm in ('swap','song'))
            for k,v in enumerate(ways):
                nxt[k+points]+=v
        ways=nxt
    score=sum(slots[r['id']][arm]['answers'][0]==r['gold'][0] for r in group for arm in ('swap','song'))
    return dict(observed=score,denominator=sum(ways),upper=sum(ways[score:]),p=sum(ways[score:])/sum(ways),
                histogram={str(j):v for j,v in enumerate(ways) if v})


@lru_cache(maxsize=None)
def subwords(s):
    return {''.join(s[i] for i in ix) for n in range(len(s)+1) for ix in combinations(range(len(s)),n)}


def sim(a,b,mode):
    if mode=='bag':
        common=sum(min(a.count(ch),b.count(ch)) for ch in set(a+b))
    else:
        def supported(w):
            stream=iter(b)
            return all(ch in stream for ch in w)
        common=max(len(z) for z in subwords(a) if supported(z))
    return Fraction(2*common,len(a)+len(b))


def matcher(words,mode,refs):
    a,b,*events=words
    pairs=[(sim(a,w,mode),sim(b,w,mode)) for w in events]
    delta=pairs[0][0]-pairs[0][1]-pairs[1][0]+pairs[1][1]
    start=[refs] if delta>0 else [refs[::-1]] if delta<0 else [refs,refs[::-1]]
    tails=[]
    for left,right in pairs[2:]:
        if max(left,right)<Fraction(1,4):
            tails.append('X')
        else:
            tails.append(refs if left==right else refs[int(right>left)])
    return {''.join(q) for q in product(start,*tails)}


def point_metrics(tr,ans,r):
    score={key:int(ans[k]==r['gold'][k]) for k,key in enumerate(METRICS)}
    score['all']=int(ans==r['gold'])
    score['consistent']=int(ans==derive(tr,r['stretch']))
    score['complete']=int(tr==r['transcript'])
    e=[int(u==v) for u,v in zip(tr,r['transcript'],strict=True)]
    score['events']=sum(e)/4
    score['after']=sum(e[2:])/2
    return score


def results(rows,slots):
    joined=load('joined')
    summary=load('summary')
    diag=load('diagnostics')
    codes=load('codes')
    saved=list(csv.DictReader(read('scored.csv').splitlines()))
    assert len(saved)==384
    lookup={(r['id'],r['arm']):r for r in saved}
    for r,j,c,original in zip(rows,joined,codes,load('continuous'),strict=True):
        q=slots[r['id']]
        assert j['predictions']==q and j['id']==r['id']==c['id']==original['id']
        values={}
        for a,v in q.items():
            scores=point_metrics(v['transcript'],v['answers'],r)
            values[a]=scores
            line=lookup[r['id'],a]
            assert line['gold']==r['gold'] and line['predicted_answers']==v['answers'] and line['predicted_transcript']==v['transcript']
            for k,n in scores.items():
                same(float(line[k]),n)
        values['paired']={k:(v+values['swap'][k])/2 for k,v in values['song'].items()}
        for enc in ['song','mel']:
            for mode in ['bag','lcs']:
                key=enc+'_'+mode
                texts=matcher(c[enc],mode,r['refs'])
                assert texts==set(j['matchers'][key]['transcripts'])
                results=[point_metrics(s,derive(s,r['stretch']),r) for s in texts]
                values[key]={t:sum(a[t] for a in results)/len(results) for t in results[0]}
            d=original[enc]
            pair=d[0][0]+d[1][1]-d[0][1]-d[1][0]
            values[enc+'_dense']={'first':.5 if pair==0 else int(r['refs'][int(pair<0)]==r['gold'][0])}
        for key,m in values.items():
            for k,n in m.items():
                same(j['scores'][key][k],n)
        r['check']=values
    for panel,val in summary.items():
        p,_,tax=panel.partition('_')
        sample=[r for r in rows if r['panel']==p and (not tax or r['taxon']==tax)]
        assert val['n']==len(sample) and val['exact']==randomization(sample,slots)
        for key in sample[0]['check']:
            for metric in sample[0]['check'][key]:
                score=sum(s['check'][key][metric] for s in sample)
                result=val['methods'][key][metric]
                same(result['mean'],score/len(sample))
                same(result['sum'],score)
        for k,info in val['name_swap'].items():
            pairs=Counter((r['check']['song'][k],r['check']['swap'][k]) for r in sample)
            assert info['both_right']==pairs[1,1] and info['both_wrong']==pairs[0,0]
            assert info['first_only']==pairs[1,0] and info['second_only']==pairs[0,1]
        if tax:continue
        post=Counter()
        returns=Counter()
        agreements=0
        decided=0
        for r in sample:
            i=r['id']
            first={v[0] for v in joined[int(i)-1]['matchers']['song_bag']['transcripts']}
            for arm in ('song','swap'):
                resp=slots[i][arm]
                post.update(zip(r['transcript'][2:],resp['transcript'][2:]))
                returns[r['gold'][1],resp['answers'][1]]+=1
                if len(first)==1:
                    decided+=1
                    agreements+=resp['answers'][0] in first
        stats=diag[p]['first']['decisions']
        assert decided==stats['bag_decided'] and agreements==stats['agree']
        table=diag[p]['post']['confusion']['paired']
        for name,char,count in [('returns_matrix','DMBN',returns),('post_event_matrix','DMX',post)]:
            assert table[name]==[[count[a,b]/2 for b in char] for a in char]
        same(table['unknown_recall'],post['X','X']/sum(v for (a,b),v in post.items() if a=='X'))
        same(table['unknown_false_alarm'],sum(post[z,'X'] for z in 'DM')/sum(v for (a,b),v in post.items() if a!='X'))
        print(panel,'first correct',val['exact']['observed'],'/',2*len(sample),'p',val['exact']['p'])
    print('Verified independent baseline matchers, answer matrices, swap counts and all six exact null distributions.')


def check_html(with_audio):
    clips=load('audio')
    tests=[('comparison.html',0)]
    if with_audio:
        tests.extend([('examples.html',16),('listen.html',96)])
    codes=load('codes')
    saved=load('joined')
    for file,n in tests:
        page=read(file)
        data=json.loads(page.split('const S=',1)[1].split(';\nconst clips=',1)[0])
        sound=json.loads(page.split('const clips=',1)[1].split(';\nconst $=',1)[0])
        assert len(sound)==n and len(data['cases'])==96
        for r,j,c in zip(data['cases'],saved,codes,strict=True):
            assert (r['song'],r['mel'])==(c['song'],c['mel']) and r['truth']==j['transcript'] and r['gold']==j['gold']
            for name,p in j['predictions'].items():
                assert r['pred'][name]==[p['transcript'],p['answers']]
        for h,row in enumerate(sound):
            for token,record in zip(row,clips[h]['clips'],strict=True):
                audio=b64decode(token.removeprefix('data:audio/flac;base64,'),validate=True)
                assert audio[:4]==b'fLaC' and sha256(audio).hexdigest()==record['sha256']
    if with_audio:
        print('Checked all 288 FLAC files in the listening edition and the first 48 in the inline edition.')


def main():
    if not __debug__:
        raise ValueError('Assertions are required')
    audio='--audio' in sys.argv
    hashes(audio)
    rows=setup()
    inventory()
    slots=decode(rows)
    results(rows,slots)
    check_html(audio)


if __name__=='__main__':
    main()
