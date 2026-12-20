"""Ask multiple questions about exactly the same anonymous vector table."""
import sys
from functools import lru_cache
from itertools import permutations

import numpy as np

from common import ROOT,H,check,jread,freeze,save
from packing import F, Code, WORDS, ARMS, COUNT
from token_check import Vocabulary
from glimmer import render

sys.path.insert(0,str(ROOT/'speak'))
from experiment import OpenReader, existing, write
from prompt import prompt, QUESTION

QUESTIONS = ('Which animal has the highest pitch?', 'Which animal has the lowest pitch?',
             'Which animal makes the longest individual call?', 'Which animal makes the most calls?')
COUNT_WORDS = {2:'two',3:'three',4:'four'}


@lru_cache(None)
def message(style,order):
    n = len(order)
    assert sorted(order)==list('ABCD'[:n])
    lines = '\n'.join(' @ '+label for label in order)
    answers = ', '.join('ABCD'[:n])
    if style=='knn':
        task = QUESTION['knn'][0].replace('four',COUNT_WORDS[n])
        words = 'Give the label of the most similar example. Output exactly one of '+answers+'.'
        raw = render(task+'\n'+lines+'\n @\n'+words)
        if n==4:
            assert raw==prompt('knn',order)[0]
    else:
        words = ('Each key describes the sound of one animal. Its label immediately follows it.\n'+
                 lines+'\n'+QUESTIONS[WORDS.index(style)]+' Output exactly one of '+answers+'.')
        raw = render(words)
    return raw


def layout(v,style,order):
    raw = message(style,order)
    ids = v.toks(raw)
    pos = np.flatnonzero(ids==v.token(' @'))
    assert len(pos)==len(order)+(style=='knn')
    assert [int(ids[i+1]) for i in pos[:len(order)]]==[v.token(' '+c) for c in order]
    return ids,pos,[v.token(c) for c in order],H(raw)


class Test(OpenReader):
    @lru_cache(maxsize=192)
    def blank_input(self,style,order):
        ids,where,letters,stamp = layout(self,style,order)
        return self.embed(ids),where,letters,stamp


def plan():
    deps = [F/'geometry.sha256',ROOT/'speak/plan.sha256']
    for path in deps:
        check(path)
    labels = {}
    with Vocabulary() as v:
        for n in COUNT_WORDS:
            for choice in permutations('ABCD'[:n]):
                order=''.join(choice)
                for style in ('knn',*WORDS):
                    ids,where,answers,stamp = layout(v,style,order)
                    labels[style+'/'+order] = dict(tokens=len(ids),slots=where.tolist(),choices=answers,sha=stamp)
    assert len(labels)==160
    dest=F/'prompts.json'
    if dest.exists():
        assert jread(dest)==labels
    else:
        save(dest,labels,True)
    print('Verified',len(labels),'message types for',len(ARMS)*COUNT,'readouts')
    freeze(F/'inputs.sha256',[*deps,dest,F/'turns.py',F/'measure.py',ROOT/'metrics.py'])


def run():
    check(F/'inputs.sha256')
    code = Code(np.load(F/'words.npy'))
    path = F/'outputs.jsonl'
    data = jread(F/'signals.json')
    prompts = jread(F/'prompts.json')
    done = existing(path)
    seen = []
    with Test() as g,path.open('a') as file:
        for i,item in enumerate(data,1):
            key = (item['id'],)
            seen.append(key)
            answers = done.pop(key)['outputs'] if key in done else {}
            cached = bool(answers)
            frames = code.request(item)
            for a in ARMS:
                x = frames[a]
                style = WORDS[item['attribute']] if a=='english' else 'knn'
                order = item['order']
                expected = prompts[style+'/'+order]
                assert H(x.tobytes())==item['slot_sha'][a]
                if not cached:
                    if a=='absolute' and item['synthetic']:
                        np.testing.assert_array_equal(x,frames['primary'])
                        answers[a]=answers['primary']
                    else:
                        answers[a]=g.run(style,order,x,True)
                v=answers[a]
                assert v['slot_sha']==item['slot_sha'][a] and v['style']==style and v['order']==order
                assert expected['sha']==v['prompt'] and expected['choices']==v['choices']
                assert expected['tokens']==v['tokens']
            if not cached:
                write(file,dict(key=key,outputs=answers))
            if i==1 or i%64==0 or i==COUNT:
                print('Packed attributes',i,'/',COUNT,g.report())
    assert not done and seen==list(existing(path)) and len(seen)==COUNT
    freeze(F/'outputs.sha256',[F/'inputs.sha256',path])


if __name__=='__main__':
    plan() if 'plan' in sys.argv else run()
