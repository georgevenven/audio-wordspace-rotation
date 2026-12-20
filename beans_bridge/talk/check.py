"""Offline independent checks for answer tokens, binding changes and acoustic controls."""
from collections import Counter
import json
import sys

from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ask import ROOT, read_examples, validate_signal, demo, summarize, KEYS
sys.path.insert(0,str(ROOT/'proof'))
from portable import verify_files


def records(filename, keep=None):
    table={}
    for d in map(json.loads,(ROOT/filename).open()):
        g,i,arm=d['key']
        if keep is not None and arm not in keep:
            continue
        if (g,i,arm) in table:
            raise ValueError('Duplicate experiment record')
        table[g,i,arm]=d
    return table


def verify_study():
    verify_files()
    previous=records('free/out.jsonl', {'rigid'})
    bag=records('speak/outputs.jsonl')
    stats=json.loads((ROOT/'speak/scores.json').read_text())['groups']
    labels=json.loads((ROOT/'proof/format.json').read_text())['answer_tokens']
    plans=json.loads((ROOT/'speak/layouts.json').read_text())
    counts={group:Counter() for group in stats}
    log=Counter()
    total=0
    hashed=Counter()
    for g,n,i,x,r,stamp,truth in read_examples():
        total+=1
        current=demo.prepare(x,'span')
        hashed[validate_signal(current,i,stamp)]+=1
        center=demo.prepare(x,'centered').astype('d')
        nearest=int(np.argmax(center[:4]@center[-1]))
        correct=KEYS.index(truth)
        before=previous.pop((g,i,'rigid'))
        assert before['strict']==(labels.index(before['top']) if before['top'] in labels else -1)
        data={'original_valid':before['strict']>=0,'original_correct':before['strict']==correct,
              'original_forced':before['forced']==correct}
        chosen={}
        for arm in ('shuffled','specific','both','pattern','user','remap','span','broken',
                    'subspace','centered','translated'):
            d=bag.pop((g,i,arm))
            order=d['order']
            assert sorted(order)==list(KEYS)
            ids=plans[d['style']]['labels']
            assert d['choices']==[ids[KEYS.index(code)] for code in order]
            pred=d['choices'].index(d['top']) if d['top'] in d['choices'] else -1
            assert d['prediction']==pred
            if pred>=0:
                assert pred==d['forced'] and d['piece'].strip()==order[pred]
            if arm in ('shuffled','specific','both','pattern','user','remap'):
                assert d['slot_sha']==r['slot_sha']
            if arm=='user':
                assert d==r
                report=summarize(r)
                if report['complete_one_letter']:
                    assert report['reference']==KEYS[pred] and report['other_token_probability']>=0
            assert d['forced']==int(np.argmax(d['logits']))
            legal_probability=np.sum(np.exp(np.array(d['logits'])-d['lognorm']))
            assert 0<=legal_probability<=1.000001 and abs(legal_probability-d['mass'])<1e-9
            chosen[arm]=pred
            data[arm+'_valid']=pred>=0
            data[arm+'_correct']=pred==correct
            data[arm+'_nearest']=pred==nearest
            data[arm+'_forced']=d['forced']==correct
            if arm in ('user','pattern'):
                stop=pred>=0 and d['next_piece']=='<|eot|>'
                assert stop==d.get('stopped',False)
                data[arm+'_finished']=stop
                data[arm+'_finished_correct']=stop and pred==correct
        data['stable_match']=chosen['pattern']==chosen['remap']>=0
        data['both_right']=chosen['pattern']==chosen['remap']==correct
        counts[g].update({k:int(v) for k,v in data.items()})
        if g!='zebra':
            counts['paper'].update({k:int(v) for k,v in data.items()})
            log['exact_E']+=int(before['piece']==' E')
            log['cosine']+=int(nearest==correct)
            for kind in ('pattern','user'):
                hit=chosen[kind]==correct
                log[kind+'_gains']+=int(hit and nearest!=correct)
                log[kind+'_losses']+=int(not hit and nearest==correct)
    assert total==640 and not previous and not bag
    for name,fields in counts.items():
        for key,value in fields.items():
            expected=stats[name]['metrics'][key]['total']
            assert expected==value, (name,key,expected,value)
    assert log==Counter(exact_E=591,cosine=417,pattern_gains=15,pattern_losses=11,user_gains=17,user_losses=28)
    print('Checked',total,'questions with',dict(hashed))
    print('Three main tasks, 600 questions')
    print('method          valid   correct  agrees with cosine   correct and stopped')
    for k in ('original','shuffled','specific','both','span','pattern','user','broken'):
        columns=[counts['paper'].get(k+'_'+s,'-') for s in ('valid','correct','nearest','finished_correct')]
        print(f'{k:14}',f'{columns[0]:6}',f'{columns[1]:8}',f'{columns[2]:12}',f'{columns[3]:18}')
    print('Direct centered cosine',log['cosine'],'correct')
    print('Unrestricted E with the original template',log['exact_E'])
    print('Same underlying pattern choice after reassignment',counts['paper']['stable_match'])


if __name__=='__main__':
    verify_study()
