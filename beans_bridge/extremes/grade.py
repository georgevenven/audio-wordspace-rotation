"""Post hoc counterfactual checks on identical Tier 3 choices."""
from design import *
from metrics import compare
import csv


def prepare():
    check(S/'locked.sha256')
    design=jread(E/'design.json')
    original=jread(S/'predictions.json')
    decisions=answers(E/'jobs')
    assembled={}
    for uid,row in design['rows'].items():
        record={m:decisions[f'{uid}/{m}']['top'] for m in CONDITIONS}
        record.update(original[uid])
        record.update(row['fixed'])
        assert all(s in 'ABCD'[:len(row['names'])] for s in record.values())
        assembled[uid]=record
    assert len(decisions)==len(CONDITIONS)*len(assembled)
    save(E/'predictions.json',assembled,True)
    freeze(E/'predictions.sha256',[Path(__file__),S/'locked.sha256',E/'jobs/answers.sha256',E/'predictions.json'])
    return design,assembled


def summary(correct,clips):
    entries=compare(correct,'glimmer',clips)
    print('groups',len(set(clips)),{m:round(d['score'],4) for m,d in entries.items()})
    return entries


def grade():
    design,pred=prepare()
    originals=jread(S/'scores.json')
    methods=list(next(iter(pred.values())))
    gold={};stats={};rows=design['rows'];sources=[]
    for key,t in SETS.items():
        src=S/'reports'/(t+'.csv');sources.append(src)
        with src.open() as f:
            raw=list(csv.DictReader(f))
        ids=[r['id'] for r in raw]
        for item in raw:
            k=item['id']
            assert item['audio']==rows[k]['clip'] and key==rows[k]['task']
            assert item['glimmer']==pred[k]['glimmer'] and k not in gold
            gold[k]=item['gold']
        correct={m:[pred[k][m]==gold[k] for k in ids] for m in methods}
        stats[key]=summary(correct,[rows[k]['clip'] for k in ids])
        for m,s in originals[t]['scores'].items():
            assert abs(s['score']-stats[key][m]['score'])<1.e-10
        for m in methods:
            stats[key][m]['different_from_original']=sum(pred[k][m]!=pred[k]['glimmer'] for k in ids)
        for m in ('rotated_names','rotated_bands'):
            def moved(k):
                return 'ABCD'[('ABCD'.index(pred[k]['glimmer'])+1)%len(rows[k]['names'])]
            stats[key][m]['follows_rotation']=sum(pred[k][m]==moved(k) for k in ids)
    assert gold.keys()==pred.keys()
    def name(uid,x):
        return rows[uid]['names']['ABCD'.index(x)]
    pairs=[(q['high'],q['low']) for q in design['both']]
    clips=[rows[h]['clip'] for h,l in pairs]
    both={m:[pred[h][m]==gold[h] and pred[l][m]==gold[l] for h,l in pairs] for m in methods}
    stats['both']=summary(both,clips)
    same=sum(name(h,gold[h])==name(l,gold[l]) for h,l in pairs)
    print('same species in ground truth',same,'of',len(pairs))
    for m in methods:
        stats['both'][m]['same_species']=sum(name(h,pred[h][m])==name(l,pred[l][m]) for h,l in pairs)
    stats['pairs']=dict(n=len(pairs),same_species=same,recordings=len(set(clips)))
    save(E/'scores.json',stats)
    freeze(E/'scores.sha256',[E/'scores.json',E/'predictions.sha256',S/'scores.json',ROOT/'metrics.py',*sources])


if __name__=='__main__':
    grade()
