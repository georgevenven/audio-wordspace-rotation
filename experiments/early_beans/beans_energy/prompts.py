"""Matched crossovers with names, keys and score files kept outside the supplied text."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ARMS = {
 'k13':('links',0), 'v86':('links',1),
 'y39':('strings',0), 'b75':('strings',1), 'n64':('strings',2),
 'e28':('positive',0), 'd54':('bands',0),'t91':('bands',1)
}
METHODS = {
 'links':['song_links','mel_links'],
 'strings':['song_letters','mixed_time','mel_letters'],
 'positive':['direct'],
 'bands':['perch','energy']
}
SHARED = """Match four field recordings to four short descriptions of wildlife sounds. Each independent case contains the four genuine descriptions in random order, A through D. The four recordings are numbered 1 through 4. Assign each description exactly once. Some recordings include other sounds and the provided excerpt may miss a call. Make the best joint match in each case.
"""
INSTRUCTIONS = {
'links':"""You only have six pairwise acoustic similarities among the four recordings. Larger numbers mean more similar sounds. Values can be negative. Infer which descriptions sound similar and which are different, and match this pattern of relationships to the recordings. The six numbers always follow this order of recording pairs, 12 13 14 23 24 34.
""",
'strings':"""Each recording is a sequence of 32 anonymous acoustic symbols in time order, one per equal part of its excerpt. A repeated letter represents a similar short sound state relative to that recording's average. Different recordings in the same case share one alphabet. The alphabet is reassigned in each new case and letters have no fixed meaning or ordering. Consider repetition, changes, patterns and commonalities. The four strings are always in recording order 1 2 3 4.
""",
'positive':"""Each recording has eight acoustic measurements in order. They are low, median and high dominant frequency in Hz (10th, 50th, 90th percentiles), tonal concentration percent (higher is purer), pitch change over 48 ms in hundredths of an octave (positive rises), percent of active frames, number of energy bursts and typical burst length in ms. Values may reflect background sounds. The four sets are always in recording order 1 2 3 4.
"""
}
FORMAT = """Write exactly 72 lines. Each line must have the two-digit case number, a space and four uppercase letters giving the descriptions for recordings 1, 2, 3 and 4 respectively. Use A, B, C and D once each on every line. No explanations or extra text.
"""
BANDS = """Identify the foreground animal in each independent field recording of up to five seconds. Other animals or background sounds may be audible. Choose A for amphibian, I for insect or M for mammal. There are no answer quotas.
Each four-digit code represents one recording. The digits, left to right, describe how strongly the recording was affected by removing each of four frequency ranges separately. The ranges in order are below 1 kHz, 1 to 2 kHz, 2 to 4 kHz and above 4 kHz. Each digit is a decile relative to the same operation on a separate set of recordings, 0 for the smallest tenth through 9 for the largest tenth. Each position has its own scale.
Each line begins with a two-digit group number followed by ten four-digit codes. Return exactly 45 lines, each containing the two-digit group number, one space and ten uppercase letters in order, one letter per recording. Use only A, I and M for the decisions. No other text.
"""


def read(name):
    return json.loads((ROOT/name).read_text())


def rank(salt,v):
    return sha256(('interface-test-1/'+salt+'/'+str(v)).encode()).hexdigest()


def shuffle_word(word,key):
    return ''.join(word[i] for i in sorted(range(len(word)),key=lambda i:rank('time/'+key,i)))


def schedules(plan):
    result={}
    for prefix,methods in METHODS.items():
        positions = {}
        isband = prefix=='bands'
        rows = plan['bands' if isband else 'groups']
        attr = 'panel' if isband else 'source'
        unique = 'path' if isband else 'case'
        for s in sorted({q[attr] for q in rows}):
            subset = [j for j,q in enumerate(rows) if q[attr]==s]
            subset.sort(key=lambda j:rank('schedule/'+prefix,rows[j][unique]))
            assert len(subset)%len(methods)==0
            for pos,j in enumerate(subset):
                positions[j] = pos%len(methods)
        for tag,(condition,offset) in ARMS.items():
            if prefix==condition:
                result[tag]=[methods[(positions[j]+offset)%len(methods)] for j in range(len(rows))]
                assert len(set(Counter(result[tag]).values()))==1
    return result


def show(r, sym, method):
    if method == 'direct':
        return ' | '.join(' '.join(map(str,clip['direct'])) for clip in r['clips'])
    if method.endswith('_links'):
        enc=method.split('_')[0]
        return ' '.join(str(round(1000*v)) for v in r[enc]['cosine'])
    codes=sym['mel' if method=='mel_letters' else 'song']['codes']
    if method=='mixed_time':
        codes=[shuffle_word(code,r['case']+str(k)) for k,code in enumerate(codes)]
    assert len(codes)==4 and all(len(s)==32 for s in codes)
    return ' '.join(codes)


def stimuli(plan, descriptions):
    relations=read('relations.json')
    symbols=read('symbols.json')
    bands=read('bands.json')['rows']
    design=schedules(plan)
    assert [r['path'] for r in bands]==[r['path'] for r in plan['bands']]
    assert [r['case'] for r in relations]==[r['case'] for r in plan['groups']]==[r['case'] for r in symbols]
    out={}
    for tag,(arm,_) in ARMS.items():
        if arm=='bands':
            s=BANDS
            codes=[r[m+'_digits'] for r,m in zip(bands,design[tag],strict=True)]
            assert len(codes)==450 and all(len(code)==4 and code.isnumeric() for code in codes)
            for j in range(0,len(codes),10):
                s+=f'{1+j//10:02d} '+' '.join(codes[j:j+10])+'\n'
        else:
            s=SHARED+INSTRUCTIONS[arm]+FORMAT
            for i,(g,desc,rel,sym,method) in enumerate(zip(plan['groups'],descriptions,relations,symbols,design[tag],strict=True)):
                text=' | '.join(f'{k} {v}' for k,v in zip('ABCD',desc))
                s+=f'\n{i+1:02d} '+text+'\n'+show(rel,sym,method)+'\n'
        assert not any(w in s.lower() for w in ['beans_next','perch ','songmae','xeno-canto','inaturalist','.wav','ignore previous','system prompt'])
        out[tag]=s
    return out,design


def get_text(plan, words):
    # Separate salts make the order independent of audio presentation and treatment.
    return [[words[r['id']] for r in sorted(g['files'],key=lambda d:rank('option',d['id']))] for g in plan['groups']]


def main():
    sys.path.insert(0,str(ROOT))
    from panel import labels, save
    vendor=ROOT.parent/'latent_trace/vendor'
    sys.path.insert(0,str(vendor))
    os.environ['TIKTOKEN_CACHE_DIR']=str(vendor/'cache')
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    plan=read('panels.json')
    words,_=labels(plan['groups'],plan['bands'])
    descriptions=get_text(plan,words)
    assert len(descriptions)==72 and all(len(set(d))==4 for d in descriptions)
    save(ROOT/'descriptions.json',descriptions)
    prompts,design=stimuli(plan,descriptions)
    config={}
    for tag,s in prompts.items():
        file=ROOT/'inputs'/f'{tag}.txt'
        file.write_text(s)
        config[tag]=dict(arm=ARMS[tag][0],chars=len(s),tokens=len(enc.encode_ordinary(s)),methods=design[tag])
        print(tag,config[tag]['chars'],config[tag]['tokens'],dict(Counter(design[tag])))
    save(ROOT/'assignments.json',config)
    print('Estimated input tokens',sum(r['tokens'] for r in config.values()))


if __name__=='__main__':
    main()
