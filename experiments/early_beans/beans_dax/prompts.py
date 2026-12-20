"""Build neutral text requests from acoustic strings. Do not include the source key."""
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import BASE,ROOT,TAGS,ARMS,read,save,order,canon,check

HEADER="""Identify sounds from a local vocabulary. Each line is an independent scene. Dax (D) and Mip (M) are arbitrary names for two different call types. The two named strings are examples. After the colon come four events in time order. A vertical bar marks a longer pause between events two and three.
Each lowercase letter represents a short acoustic state, one letter per 50 milliseconds. The same letter refers to a similar state within this line only. The alphabet and the names start over on every line. Use shared symbols and recurring patterns. Different examples of one type can vary and there may be background sounds.
The first two events contain one Dax and one Mip, in either order. Each event after the pause can be Dax, Mip, or an unfamiliar call type (X). There can be zero, one or two unfamiliar events. An event can be stretched to a longer duration than an example. Compare single event lengths, not summed time.
Return exactly 96 lines in order, each with the two-digit scene ID, a space, a four-letter event transcript using D, M, X, a space, and four uppercase answers in this order:
1 Which type came first? D or M.
2 Which names returned after the pause? D for Dax alone, M for Mip alone, B for both, N for neither.
3 Which named type has any single event longer than its example? D, M, or N for neither. Both cannot be longer.
4 Is there any unfamiliar event? Y or N.
Use your best judgment, one line per scene. No explanation, table, headings or punctuation.
"""
WORDS={'D':'Dax','M':'Mip'}


def shuffle(word,i,j):
    return ''.join(word[k] for k in order('time/'+i+'/'+str(j),range(len(word))))


def render(i,ref,arm,code):
    words=code['mel' if arm=='mel' else 'song']
    if arm=='shuffle':
        words=[shuffle(w,i,j) for j,w in enumerate(words)]
    a,b=canon(ref,arm)
    left,right,v,w,x,y=words
    return f'{i} {WORDS[a]} {left} {WORDS[b]} {right} : {v} {w} | {x} {y}'


def create():
    rows=read('cases.json')
    codes=read('codes.json')
    requests={}
    for tag in TAGS:
        lines=[]
        for r,c in zip(rows,codes,strict=True):
            assert r['id']==c['id']
            lines.append(render(r['id'],r['refs'],r['arms'][tag],c))
        requests[tag]=HEADER+'\n'+'\n'.join(lines)+'\n'
    return requests


def main():
    check('source.sha256')
    check('audio.sha256')
    vendor=BASE/'latent_trace/vendor'
    sys.path.insert(0,str(vendor))
    os.environ['TIKTOKEN_CACHE_DIR']=str(vendor/'cache')
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    counts={}
    for tag,s in create().items():
        dest=ROOT/'inputs'/(tag+'.txt')
        dest.write_text(s)
        counts[tag]=dict(characters=len(s),tokens=len(enc.encode_ordinary(s)))
        print(tag,counts[tag])
    save('sizes.json',counts)


if __name__=='__main__':
    main()
