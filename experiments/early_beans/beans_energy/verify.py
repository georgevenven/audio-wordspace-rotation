"""Portable audit of stimulus rows, mappings, responses, counts and randomization tests."""
from base64 import b64decode
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import isclose
from pathlib import Path
import re
from statistics import correlation, mean
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
EDGES=list(combinations(range(4),2))
ALL=list(permutations(range(4)))
DERS=[q for q in ALL if all(q[i]!=i for i in range(4))]
LETTERS='ABCD'
LANG=['song_links','mel_links','song_letters','mixed_time','mel_letters','direct','song_relabel']


def text(name):
    return (ROOT/name).read_text(encoding='utf-8')


def load(name):
    return json.loads(text(name+'.json'))


def rows(name):
    return list(csv.DictReader(text(name+'.csv').splitlines()))


def same(x,y):
    assert isclose(x,y,rel_tol=1.e-10,abs_tol=1.e-12),(x,y)


def hashes(with_audio):
    for path in sorted(ROOT.glob('*.sha256')):
        if path.name=='listening.sha256' and not with_audio:
            continue
        for s in path.read_text().splitlines():
            h,name=s.split('  ',1)
            assert h==sha256((ROOT/name).read_bytes()).hexdigest(),name


def decode(tag,n):
    reply=text('responses/'+tag+'.txt').splitlines()
    assert len(reply)==n
    output=[]
    for i,line in enumerate(reply,1):
        clean=''.join(c for c in line if unicodedata.category(c)!='Cf')
        gid,*parts=clean.split()
        assert gid==f'{i:02d}'
        output.append(''.join(parts))
    return output


def read_inputs():
    audit=load('audit')|load('extra_audit')
    assert len(audit)==10
    for tag,a in audit.items():
        assert (a['model'],a['reasoning'],a['tier'],a['status'])==('gpt-6.3-astra','low','default','completed')
        assert a['request_matches'] and a['reply_matches'] and a['intact']
        assert a['runs']==a['commands']==1 and not a['other_tools']
        assert a['command'].endswith('/inputs/'+tag+".txt'")
        assert a['chars']==len(text('inputs/'+tag+'.txt'))
    plan=load('panels')
    config=load('assignments')
    groups=load('relations')
    options=load('descriptions')
    codes=load('symbols')
    sources=load('sources')
    assert len({q['digest'] for q in sources})==288
    orders=load('relabel')['new_to_old_zero_based']
    follow=rows('followup')
    lang=rows('language')
    blind=rows('language_blind')
    assert len(groups)==len(follow)==len(lang)==len(blind)==len(orders)==len(codes)==72
    for i,(g,q,base) in enumerate(zip(plan['groups'],lang,blind)):
        assert g['case']==groups[i]['case']==q['case']==codes[i]['case']
        assert base.items()<=q.items() and g['source']==q['source']
        assert all(sources[4*i+j]['digest']==r['digest'] for j,r in enumerate(groups[i]['clips']))
        assert len(set(options[i]))==4
        ids=[r['id'] for r in g['files']]
        layout=sorted(ids,key=lambda key:sha256(('interface-test-1/option/'+key).encode()).digest())
        assert q['gold']==''.join(LETTERS[layout.index(v)] for v in ids)
        assert tuple(orders[i]) in DERS
    answers=[{} for _ in range(72)]
    fields=[{} for _ in range(450)]
    values=load('bands')
    key=rows('bands')
    neutral=[]
    for tag in audit:
        block=text('inputs/'+tag+'.txt').splitlines()
        if tag in ('d54','t91'):
            neutral.append(block[:-45])
            reply=decode(tag,45)
            for i,line in enumerate(block[-45:]):
                gid,*items=line.split()
                assert gid==f'{i+1:02d}' and len(items)==len(reply[i])==10
                for j,word in enumerate(items):
                    num=i*10+j
                    m=config[tag]['methods'][num]
                    assert m not in fields[num]
                    assert word==values['rows'][num][m+'_digits']
                    fields[num][m]=reply[i][j]
            continue
        reply=decode(tag,72)
        if tag=='a82':
            for j,line in enumerate(block[-72:]):
                assert line==f'{j+1:02d} '+' | '.join(a+' '+t for a,t in zip(LETTERS,options[j]))
                assert reply[j]==follow[j]['language_scores'] and re.fullmatch('[0-9]{6}',reply[j])
            continue
        assert len(block)==3+3*72
        for j,answer in enumerate(reply):
            assert sorted(answer)==list(LETTERS)
            assert block[4+j*3]==f'{j+1:02d} '+' | '.join(a+' '+t for a,t in zip(LETTERS,options[j]))
            displayed=block[5+j*3].split()
            m=config[tag]['methods'][j] if tag!='h47' else 'song_relabel'
            if m=='direct':
                assert list(map(int,[s for s in displayed if s!='|']))==[x for c in groups[j]['clips'] for x in c['direct']]
            elif m in ['song_links','mel_links','song_relabel']:
                enc='mel' if m=='mel_links' else 'song'
                weights=groups[j][enc]['cosine']
                p=orders[j] if m=='song_relabel' else range(4)
                lookup=[EDGES.index(tuple(sorted((p[a],p[b])))) for a,b in EDGES]
                assert list(map(int,displayed))==[round(weights[k]*1000) for k in lookup]
                if m=='song_relabel':
                    assert answer==follow[j]['same_screen']
                    answer=''.join(answer[p.index(i)] for i in range(4))
                    assert answer==follow[j]['song_relabel']
            else:
                original=codes[j]['mel' if m=='mel_letters' else 'song']['codes']
                assert len(displayed)==4 and all(len(t)==32 for t in displayed)
                if m=='mixed_time':
                    for k,word in enumerate(original):
                        salt='interface-test-1/time/'+groups[j]['case']+str(k)+'/'
                        idx=sorted(range(32),key=lambda n:sha256((salt+str(n)).encode()).digest())
                        assert displayed[k]==''.join(word[n] for n in idx)
                else:
                    assert displayed==original
            assert m not in answers[j]
            answers[j][m]=answer
    assert len(neutral)==2 and neutral[0]==neutral[1]
    for i,out in enumerate(answers):
        assert set(out)==set(LANG) and all((lang[i]|follow[i])[k]==v for k,v in out.items())
    assert len(values['rows'])==len(key)==450
    for j,(b,blindrow,r,d) in enumerate(zip(plan['bands'],rows('bands_blind'),key,values['rows'],strict=True)):
        assert blindrow.items()<=r.items() and b['path']==d['path']==r['path'] and b['panel']==r['panel']
        assert set(fields[j])=={'perch','energy'}
        for k in fields[j]:
            bank=values['bank'][k]
            assert len(bank)==128
            dig=''.join(str(min(9,sum(u[i]<=v for u in bank)*10//len(bank))) for i,v in enumerate(d[k]))
            assert dig==d[k+'_digits']
    assert [(i+1,v) for i,q in enumerate(fields) for v in q.values() if v not in 'AIM']==[(204,'P')]
    for i,v in enumerate(fields):
        span=range((i//10)*10,(i//10+1)*10)
        bad={config[tag]['methods'][i] for tag in ('d54','t91')
             if any(fields[j][config[tag]['methods'][j]] not in 'AIM' for j in span)}
        assert all(key[i][k]==('?' if k in bad else w) for k,w in v.items())
    return [d|v for d,v in zip(lang,follow)],key,fields


def tail(case_scores,total):
    # Exact integer arithmetic first, then divide once at the end.
    dist=Counter({0:1})
    for group in case_scores:
        tmp=Counter()
        for a,n in dist.items():
            for b,m in Counter(group).items():
                tmp[a+b]+=n*m
        dist=tmp
    return sum(v for k,v in dist.items() if k>=total)/sum(dist.values())


def assignment(rows):
    s=load('summary')['language']
    check=load('diagnostic_results')
    rel=load('relations')
    tests={}
    for k in LANG:
        q=s['methods'][k]
        hits=[sum(a==b for a,b in zip(r[k],r['gold'])) for r in rows]
        assert sum(hits)==q['correct'] and hits.count(4)==q['fully_correct']
        same(mean(hits)/4,q['accuracy'])
        if k in ('song_links','song_letters','song_relabel'):
            tests[k]=tail([9*[0]+8*[1]+6*[2]+[4]]*72,sum(hits))
            same(tests[k],q['exact_p'])
        if 'nearest_pair_correct' in q:
            top=[EDGES[max(range(6),key=lambda i:g[k.split('_')[0]]['cosine'][i])] for g in rel]
            assert sum({r[k][a] for a in edge}=={r['gold'][a] for a in edge} for r,edge in zip(rows,top))==q['nearest_pair_correct']
    a,b=sorted(['song_links','song_letters'],key=tests.get)
    same(2*tests[a],s['methods'][a]['holm_p'])
    same(max(tests[b],2*tests[a]),s['methods'][b]['holm_p'])
    repeat=s['reorder']
    together=sum(r['song_links'][j]==r['song_relabel'][j] for r in rows for j in range(4))
    assert together==repeat['follow_recording']
    assert sum(r['song_links'][j]==r['song_relabel'][j]==r['gold'][j] for r in rows for j in range(4))==repeat['both_right']
    both=[[sum(r[k][j]==LETTERS[p[j]] for j in range(4) for k in ('song_links','song_relabel')) for p in ALL] for r in rows]
    same(tail(both,repeat['correct']),repeat['paired_p'])
    place=[[sum(r['same_screen'][j]==r['song_links'][p[j]] for j in range(4)) for p in DERS] for r in rows]
    ag=check['agreement']['items']
    same(sum(map(mean,place)),ag['expected'])
    same(tail(place,together),ag['exact_p'])
    for enc,methods in check['correlations'].items():
        for k,x in methods.items():
            for i,r in enumerate(rows):
                edges=[round(1000*c) for c in rel[i][enc]['cosine']]
                lookup=[EDGES.index(tuple(sorted([LETTERS.index(r[k][j]) for j in pair]))) for pair in EDGES]
                scores=[int(r['language_scores'][j]) for j in lookup]
                same(correlation(edges,scores),x['by_case'][i])
            same(mean(x['by_case']),x['mean'])
    for k,c in s['contrasts'].items():
        a,b=k.split('-')
        q=[(r[a][j],r[b][j],r['gold'][j]) for r in rows for j in range(4)]
        assert c['wins']==sum(x==y!=z for x,z,y in q) and c['losses']==sum(x!=y==z for x,z,y in q)
        assert c['same_choice']==sum(x==z for x,z,y in q)


def check_bands(key,fields):
    digits=load('bands')['rows']
    s=load('summary')['band']
    for name,value in s.items():
        ids=[i for i,r in enumerate(key) if name=='all' or r['panel']==name or
             (name.startswith('new_') and r['panel']=='new' and r['source'].startswith(name[4:]))]
        assert len(ids)==value['n'] and len({key[i]['species'] for i in ids})==value['species']
        for k,info in value['methods'].items():
            cells=Counter()
            for i in ids:
                g=key[i]['gold']
                if k.endswith('_rule'):
                    x=digits[i][k.split('_')[0]+'_digits']
                    opt=dict(M=x[0],A=x[1],I=x[3])
                    tied=[m for m in opt if opt[m]==max(opt.values())]
                    for m in tied:
                        cells[g,m]+=1/len(tied)
                else:
                    cells[g,key[i][k]]+=1
            total=sum(cells[c,c] for c in 'AIM')
            same(total,info['correct'])
            same(total/len(ids),info['accuracy'])
            for i,x in enumerate('AIM'):
                for j,y in enumerate('AIM'):
                    same(cells[x,y],info['confusion'][i][j])
                same(cells[x,x]/value['per_class'][i],info['recall'][i])
        assert value['sensitivity']['one_slot']==[sum(fields[i][k]==key[i]['gold'] for i in ids) for k in ('perch','energy')]
        if name in ['new','previous','all']:
            sens=load('sensitivity')['panels'][name]
            assert sens['slot']['correct']==value['sensitivity']['one_slot']
            same(sens['block']['difference'],value['contrast']['difference'])



def pattern_check(lang):
    # Reconstruct from the displayed strings irrespective of the encoder code.
    patterns=load('patterns')
    config=load('assignments')
    methods=['song_letters','mixed_time','mel_letters']
    displays=[{} for _ in lang]
    for tag in ['y39','b75','n64']:
        block=text('inputs/'+tag+'.txt').splitlines()
        for i,m in enumerate(config[tag]['methods']):
            values=[]
            for w in block[5+3*i].split():
                values.append(sum(w[t]!=w[t-1] and w[t] in w[:t] for t in range(1,len(w))))
            displays[i][m]=values
    descriptions=load('descriptions')
    expected=patterns['results']
    events=Counter()
    accumulator={}
    for i,(r,c,words,a) in enumerate(zip(lang,patterns['cases'],descriptions,displays,strict=True)):
        assert c['n']==i+1 and c['source']==r['source'] and c['words']==words
        assert c['counts']==a and all(r[m]==c['keys'][m] for m in methods+['gold'])
        narrow=[bool(re.search(r'\b(?:repeat(?:s|ed(?:ly)?|ing)?|repetit(?:ive(?:ly)?|ions?))\b',w,re.I)) for w in words]
        marked=[b or bool(re.search(r'\bseries\b',w,re.I)) for b,w in zip(narrow,words)]
        assert narrow==c['narrow'] and marked==c['marked']
        moved=False
        for l,b in zip(LETTERS,marked):
            if not b:
                continue
            events['marked']+=1
            old=r['song_letters'].index(l)
            new=r['mixed_time'].index(l)
            if old==new:
                continue
            moved=True
            events['denominator']+=1
            # Compare the effect of the two assignments under each presentation.
            delta=sum(sign*(a[m][new]-a[m][old]) for m,sign in [('mixed_time',1),('song_letters',-1)])
            events['ties']+=delta==0
            events['credit']+=.5 if delta==0 else int(delta>0)
        events['groups']+=moved
        for label in ['recurrence','shorter','no_series','length']:
            values={'length':list(map(len,words)),'no_series':narrow}.get(label,marked)
            eligible=[(p,q) for p in range(4) for q in range(4) if values[p]>values[q] and
                      (label!='shorter' or len(words[p])<=len(words[q]))]
            for m in methods:
                stats=accumulator.setdefault((label,m),Counter())
                stats['denominator']+=len(eligible)
                stats['groups']+=bool(eligible)
                for key,prefix in [(m,''),('gold','gold_')]:
                    counts=dict(zip(r[key],a[m]))
                    for p,q in eligible:
                        z=counts[LETTERS[p]]-counts[LETTERS[q]]
                        stats[prefix+'credit']+=.5 if not z else int(z>0)
                        stats[prefix+'ties']+=z==0
    for k,v in events.items():
        same(v,expected['moves'][k])
    same(events['credit']/events['denominator'],expected['moves']['fraction'])
    for (label,m),totals in accumulator.items():
        stats=expected[label][m]
        for k,v in totals.items():
            same(v,stats[k])
        for prefix in ['','gold_']:
            same(totals[prefix+'credit']/totals['denominator'],stats[prefix+'fraction'])
        same(stats['fraction']-stats['gold_fraction'],stats['diff'])
    print('Checked 12 recurrence comparisons and the reassignment of all 109 marked descriptions.')



def readout(view,key,index=0):
    if key in ('letters','shuffled'):
        symbols=view['letters']
        if key=='shuffled':
            order=sorted(range(32),key=lambda k:sha256(('motif-shuffle/%d/%d'%(index,k)).encode()).digest())
            symbols=''.join(symbols[k] for k in order)
        sims=[sum(symbols[8*a+t]==symbols[8*b+t] for t in range(8)) for a,b in EDGES]
    else:
        sims=view[key]
        assert len(sims)==6 and all(isinstance(v,int) and abs(v)<=100 for v in sims)
    return {p:sum(v for (a,b),v in zip(EDGES,sims) if p[a]==p[b]) for p in ('AABB','ABAB','ABBA')}


def check_controlled():
    relations=load('relations')
    groups=load('panels')['groups']
    seen=set()
    for prefix in ['motif','local_repeat']:
        items=load(prefix+'_displays')
        results=load(prefix+'_scores')
        tags=['replay','background','same_source'] if prefix=='motif' else ['clean','equal','louder']
        keys=['letters','shuffled','pooled','aligned']+(['dynamic'] if prefix=='local_repeat' else [])
        assert len(items)==72 and set(results['predictions'])==set(tags)
        for src in ['inaturalist','xeno-canto']:
            sample=[q for q in items if q['source']==src]
            assert Counter(q['order'] for q in sample)==Counter(AABB=12,ABAB=12,ABBA=12)
            assert sorted(Counter(q['alphabet'] for q in sample).values())==[4]*9
            allocated=sorted((q['case_index'] for q in sample),key=lambda i:sha256(('motif1/order/'+groups[i]['case']).encode()).digest())
            assert [items[i]['order'] for i in allocated]==['AABB','ABAB','ABBA']*12
        for i,r in enumerate(items):
            assert r['case_index']==i and r['source']==groups[i]['source']
            assert set(r['sources'])==set(map(str,r['foreground']+[r['background']]))
            assert len(r['foreground'])==1+(prefix=='motif') and r['background'] not in r['foreground']
            for j,s in r['sources'].items():
                clip=relations[i]['clips'][int(j)]
                assert clip['digest']==s['digest'] and s['samples']==(64000 if int(j)==r['background'] else 32000)
                assert s['start']==(clip['samples']-s['samples'])//2>=0
            for tag in tags:
                digest=r['audio_hash'][tag]
                assert digest not in seen and len(digest)==64
                seen.add(digest)
        for tag in tags:
            stats=results['results'][tag]
            for enc in ('song','mel'):
                for key in keys:
                    name=enc+'_'+key
                    preds=results['predictions'][tag][name]
                    values=[]
                    for i,(r,p) in enumerate(zip(items,preds,strict=True)):
                        view=r['views'][tag][enc]
                        assert len(view['letters'])==32
                        scores=readout(view,key,i)
                        best=max(scores.values())
                        winners=[label for label,value in scores.items() if value==best]
                        assert list(scores.values())==p['totals'] and p['winners']==winners
                        credit=float(r['order'] in winners)/len(winners)
                        same(credit,p['credit'])
                        values.append(credit)
                    s=stats['scores'][name]
                    same(sum(values),s['credit'])
                    same(mean(values),s['estimate'])
                    assert s['full']==values.count(1) and s['ties']==sum(len(p['winners'])>1 for p in preds)
            for name,k in stats['contrasts'].items():
                a,b=name.split('_vs_')
                same(stats['scores'][a]['estimate']-stats['scores'][b]['estimate'],k['estimate'])
    assert len(seen)==432
    print('Verified all 432 controlled trials, order allocations, displayed comparisons and fixed-rule scores.')


def check_transfer():
    patterns=load('patterns')['cases']
    codes=load('symbols')
    items=load('natural_displays')
    summary=load('natural_scores')
    for dictionary in ['marked','narrow']:
        for enc in ['song','mel']:
            for key,r in summary[dictionary][enc].items():
                wins=[]
                for c,original,g in zip(patterns,codes,items,strict=True):
                    numeric={}
                    for index,(letter,q) in enumerate(zip(c['keys']['gold'],g[enc],strict=True)):
                        assert original[enc]['codes'][index]==q['letters']
                        if key=='returns':
                            numeric[letter]=c['counts'][enc+'_letters'][index]
                        elif key=='sliding':
                            numeric[letter]=q['sliding']['score']
                            a,b=q['sliding']['starts']
                            assert 0<=a<=b-8<=16 and abs(numeric[letter])<=100
                        else:
                            numeric[letter]=max(readout(q,key).values())
                    for a,b in EDGES:
                        if c[dictionary][a]==c[dictionary][b]:
                            continue
                        if not c[dictionary][a]:
                            a,b=b,a
                        delta=numeric[LETTERS[a]]-numeric[LETTERS[b]]
                        wins.append(.5 if delta==0 else float(delta>0))
                assert len(wins)==r['total']
                same(sum(wins),r['credit'])
                same(mean(wins),r['fraction'])
                same(mean(wins)-summary[dictionary][enc]['returns']['fraction'],r['difference'])
    print('Reconstructed the 24 comparisons with natural caption wording.')


def recordings():
    sources=load('sources')
    heard=set()
    for filename in ['examples','listen_inaturalist','listen_xeno_canto']:
        page=text(filename+'.html')
        payload=page.split(', audioData=',1)[1].split(';\nconst $=',1)[0]
        data=json.loads(payload)
        source_index=int(filename=='listen_xeno_canto')
        assert set(data['blocks'])=={'clean','equal','louder'}
        for q in load('motif_listening'):
            if q['i']==source_index:
                encoded=data['blocks'][q['condition']].removeprefix('data:audio/flac;base64,')
                assert sha256(b64decode(encoded,validate=True)).hexdigest()==q['digest']
        have=0
        for i,f in enumerate(data['clips']):
            if not f:
                continue
            have+=1
            encoded=f.removeprefix('data:audio/flac;base64,')
            sound=b64decode(encoded,validate=True)
            assert sound[:4]==b'fLaC' and sha256(sound).hexdigest()==sources[i]['flac_sha256']
            if filename!='examples':
                assert i not in heard and data['src']==sources[i]['source']
                heard.add(i)
                for group in data['neighbors'].values():
                    assert group[i]!=i and data['clips'][group[i]]
        assert have==(16 if filename=='examples' else 144)
    assert heard==set(range(288))
    print('Checked 288 embedded FLAC files plus 16 examples and the three mixes for each listening file.')


def main():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    include='--listen' in sys.argv
    hashes(include)
    lang,bands,raw=read_inputs()
    assignment(lang)
    check_bands(bands,raw)
    pattern_check(lang)
    check_controlled()
    check_transfer()
    print('Checked 10 prompts and replies, 2,016 description slots and 900 animal slots.')
    print('Verified exact randomization tails, renumbering, all case correlations, both scoring rules and the damaged slot.')
    if include:
        recordings()


if __name__=='__main__':
    main()
