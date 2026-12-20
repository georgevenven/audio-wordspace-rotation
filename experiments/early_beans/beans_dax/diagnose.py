"""Follow-up checks using the existing replies only."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import ARMS,read,save,check,KEYS
from evaluate import boot_matrix,estimate,normalized,optimal_orders

SIZES=(4,6,8,12)


def indicator(rows,arm):
    return np.array([[v=='X' for v in r['predictions'][arm]['transcript'][2:]] for r in rows])


def rank_check(x,gold,w):
    # M_ij counts correct rankings of an unknown event in scene i and a familiar event in j.
    x=np.asarray(x)
    t=gold.reshape(-1)
    diff=x.reshape(-1,1)-x.reshape(1,-1)
    wins=(np.sign(diff)+1.)/2.
    legal=t[:,None]&~t[None,:]
    tallies=(wins*legal).reshape(len(x),2,len(x),2).sum((1,3))
    counts=legal.reshape(len(x),2,len(x),2).sum((1,3))
    pos=gold.sum(1)
    den=(w@pos)*(w@(2-pos))
    assert np.all(den>0)
    draws=((w@tallies)*w).sum(1)/den
    idx=(pos==1)
    return dict(auc=float(tallies.sum()/counts.sum()),ci=np.quantile(draws,[.025,.975]).tolist(),
                mixed_n=int(idx.sum()),mixed_credit=float(tallies.diagonal()[idx].sum()),
                mixed=float(tallies.diagonal()[idx].mean()))


def post(rows,w,allm):
    truth=np.array([[s=='X' for s in r['transcript'][2:]] for r in rows])
    freq=(indicator(rows,'song')*1.+indicator(rows,'swap'))/2.
    ranks={'paired':rank_check(freq,truth,w)}
    for key in ['song_bag','song_lcs','mel_bag','mel_lcs','song_dense','mel_dense']:
        matrix=[(allm[r['id']][key.split('_')[0]] if key.endswith('dense') else r['matchers'][key]['sim'])[2:] for r in rows]
        x=1.-np.max(matrix,axis=2)
        ranks[key]=rank_check(x,truth,w)
    conf={}
    for name in ('paired','shuffle','mel','song_bag','song_lcs','mel_bag','mel_lcs'):
        events=np.zeros((3,3))
        ret=np.zeros((4,4))
        for r in rows:
            if name=='paired':
                pairs=[(r['predictions'][a]['transcript'],r['predictions'][a]['answers'][1]) for a in ('song','swap')]
            elif name in ['shuffle','mel']:
                pairs=[(r['predictions'][name]['transcript'],r['predictions'][name]['answers'][1])]
            else:
                result=r['matchers'][name]
                pairs=[]
                for s in result['transcripts']:
                    seen=set(s[2:])-{'X'}
                    pairs.append((s,'B' if len(seen)>1 else next(iter(seen),'N')))
            for text,retcode in pairs:
                for ref,pred in zip(r['transcript'][2:],text[2:]):
                    events['DMX'.index(ref),'DMX'.index(pred)]+=1/len(pairs)
                ret['DMBN'.index(r['gold'][1]),'DMBN'.index(retcode)]+=1/len(pairs)
        conf[name]=dict(post_event_matrix=events.tolist(),returns_matrix=ret.tolist(),
            unknown_recall=float(events[2,2]/events[2].sum()),
            unknown_false_alarm=float(events[:2,2].sum()/events[:2].sum()),
            named_correct=float(events[:2,:2].trace()/events[:2].sum()),
            named_given_accepted=float(events[:2,:2].trace()/events[:2,:2].sum()),
            neither_recall=float(ret[-1,-1]/ret[-1].sum()))
    return dict(ranks=ranks,confusion=conf)


def labels(rows,codes,plan):
    yes=Counter()
    two=Counter()
    sub={}
    for r in rows:
        i=int(r['id'])-1
        a,b,x,y,*_=codes[i]['song']
        correct=int(2*r['scores']['paired']['first'])
        ambiguous=a==b
        matched=bool((set(x)|set(y))&(set(a)|set(b)))
        options=r['matchers']['song_bag']['choices'][0]
        tied=len(options)>1
        for k in ['identical' if ambiguous else 'different','overlap' if matched else 'disjoint','tie' if tied else 'decisive',
                  'first_'+r['gold'][0],'position_'+str(1+r['refs'].index(r['gold'][0]))]:
            sub.setdefault(k,[]).append(correct)
        for arm in ['song','swap']:
            item=r['predictions'][arm]
            m=item['answers'][0]
            yes['predicted_left']+=int(m==r['refs'][0])
            yes['legal']+=int(item['transcript'][:2] in ('DM','MD'))
            if not tied:
                yes['bag_decided']+=1
                yes['agree']+=int(m==options[0][0])
                yes['best_agree_correct']+=int(m==options[0][0] and m==r['gold'][0])
                yes['astra_correct_only']+=int(m==r['gold'][0] and options[0][0]!=m)
                yes['bag_correct_only']+=int(m!=r['gold'][0] and options[0][0]==r['gold'][0])
        p0,p1=[r['predictions'][a] for a in ('song','swap')]
        two['same_transcript']+=int(p0['transcript']==p1['transcript'])
        two['all_questions_both_right']+=int(p0['answers']==p1['answers']==r['gold'])
        two['same_questions']+=int(p0['answers']==p1['answers'])
        two['all_events_both_right']+=int(p0['transcript']==p1['transcript']==r['transcript'])
    subsets={k:dict(n=len(v),credit=sum(v),fraction=sum(v)/(2*len(v))) for k,v in sub.items()}
    def pair(r):
        return [(r['taxon'],plan[int(r['id'])-1]['types'][c]) for c in 'LR']
    labels=sorted(set(t for r in rows for t in pair(r)))
    leave=[]
    for t in labels:
        subset=[r for r in rows if t not in pair(r)]
        leave.append(dict(taxon=t[0],label=t[1],remaining=len(subset),first=float(np.mean([r['scores']['paired']['first'] for r in subset]))))
    return dict(decisions=dict(yes),swaps=dict(two),cases=subsets,omit_type=leave)


def cut_scores(rows,w,views):
    outputs={}
    for enc in ('song','mel'):
        for method in ('bag','lcs'):
            choices={str(k):[] for k in [*SIZES,'average']}
            for r in rows:
                i=int(r['id'])-1
                perms=[]
                for k in SIZES:
                    a,b,x,y,*_=views[k][i][enc]
                    perms.append([[normalized(t,q,method) for q in (a,b)] for t in (x,y)])
                pooled=[[sum(mat[h][j] for mat in perms)/len(perms) for j in (0,1)] for h in (0,1)]
                for k,m in zip([*SIZES,'average'],perms+[pooled]):
                    matches=optimal_orders(m,r['refs'])
                    credit=sum(x[0]==r['gold'][0] for x in matches)/len(matches)
                    if k==4:
                        assert credit==r['scores'][enc+'_'+method]['first']
                    choices[str(k)].append(credit)
            outputs[enc+'_'+method]={k:dict(**estimate(a,w),by_case=a,ties=a.count(.5)) for k,a in choices.items()}
    return outputs


def main():
    for key in ('main_results','followup_plan','locked'):
        check(key+'.sha256')
    plan=read('cases.json')
    joined=read('joined.json')
    allm={q['id']:q for q in read('continuous.json')}
    codes=read('codes.json')
    views={s:read('codes'+str(s)+'.json') for s in SIZES}
    both={}
    for panel in ('new','replay'):
        rows=[r for r in joined if r['panel']==panel]
        w=boot_matrix(rows)
        outcome=dict(post=post(rows,w,allm),first=labels(rows,codes,plan),cuts=cut_scores(rows,w,views),
                     ids=[r['id'] for r in rows])
        both[panel]=outcome
        print(panel,'usage',outcome['first']['decisions'],outcome['first']['swaps'])
        print('subsets',outcome['first']['cases'])
        xs=[v['first'] for v in outcome['first']['omit_type']]
        print('leave one type',min(xs),max(xs))
        print('Astra post',outcome['post']['confusion']['paired'])
        for k,r in outcome['post']['ranks'].items():
            print('reject',k, np.round([r['auc'],*r['ci'],r['mixed']],3))
        for k,m in outcome['cuts'].items():
            print('alphabet',k,{n:[round(v['mean']*100,1),v['ties']] for n,v in m.items()})
    save('diagnostics.json',both)


if __name__=='__main__':
    main()
