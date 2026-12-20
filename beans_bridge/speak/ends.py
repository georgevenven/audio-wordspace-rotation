"""Test whether a newline actually ends the entire completion."""
import csv
import sys
from collections import Counter
import numpy as np
from common import ROOT,H,check,save,freeze
from experiment import existing, write, OpenReader, HERE, animals

def plan():
    check(HERE/'scores.sha256')
    freeze(HERE/'ends-inputs.sha256',[HERE/'scores.sha256',ROOT/'docs/end-marker.md',HERE/'ends.py'])


def run():
    check(HERE/'ends-inputs.sha256')
    source=existing(HERE/'outputs.jsonl')
    p=HERE/'endings.jsonl'
    old=existing(p)
    order=[]
    with OpenReader() as g,p.open('a') as out:
        for key,binding,_,clips in animals():
            order.append(key)
            prev=source[(*key,'pattern')]
            assert prev['style']=='memory' and prev['order']==binding
            base,where,letters,_=g.blank_input('memory',binding)
            x=base.copy()
            x[where]=clips['rigid'][0]
            assert H(x.tobytes())==prev['vector_sha']
            if key in old:
                assert old.pop(key)['digest']==prev['vector_sha']
                continue
            log=dict(key=key, digest=prev['vector_sha'], extra=[], outcome='invalid')
            first=prev['prediction']
            if first>=0:
                assert letters[first]==prev['top']
                z=prev['next_token']
                seq=[prev['top'],z]
                log['outcome']='limit'
                for step in range(5):
                    if g.lib.is_end(z):
                        log['outcome']='immediate' if not step else 'trailing_space'
                        break
                    if not g.piece(z).decode(errors='replace').isspace():
                        log['outcome']='continued'
                        break
                    if step==4:
                        break
                    z=int(g.forward(np.vstack([x,g.embed(seq)])).argmax())
                    seq.append(z)
                    log['extra'].append([z,g.piece(z).decode(errors='replace')])
            write(out, log)
            if len(order)%100==0:
                print(len(order),g.report())
    assert not old and list(existing(p))==order and len(order)==640
    freeze(HERE/'ends-outputs.sha256',[HERE/'ends-inputs.sha256',p])


def report():
    check(HERE/'ends-outputs.sha256')
    rows=list(csv.DictReader((HERE/'paired.csv').open()))
    data=existing(HERE/'endings.jsonl')
    results={}
    for tag in ['paper','crow','otter','unseen','zebra']:
        sub=[r for r in rows if (r['domain']!='zebra' if tag=='paper' else r['domain']==tag)]
        statuses=[data[r['domain'],r['id']] for r in sub]
        counts=Counter(d['outcome'] for d in statuses)
        assert sum(counts.values())==len(sub)
        tokens=Counter(d['extra'][-1][1] for d in statuses if d['outcome']=='continued' and d['extra'])
        ok=[d['outcome'] in {'immediate','trailing_space'} for d in statuses]
        correct=sum(legal and r['truth']==r['pattern'] for legal,r in zip(ok,sub))
        results[tag]=dict(n=len(sub),outcomes=dict(counts),valid=sum(ok),correct=correct,most_common=tokens.most_common(8))
        print(tag,len(sub),counts,correct,tokens.most_common(3))
    assert results['paper']['outcomes']['immediate']==38
    p=HERE/'endings.json'
    save(p,results)
    freeze(HERE/'endings.sha256',[HERE/'ends-outputs.sha256',p])


if __name__=='__main__':
    if 'plan' in sys.argv:
        plan()
    else:
        run()
        report()
