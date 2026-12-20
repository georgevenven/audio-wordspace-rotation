"""Assemble one self-contained listening and annotation inspector from the frozen decisions."""
import base64
import json
import sys

import numpy as np

from common import ROOT,H,check,jread,save,hashfile
from media import F,MEDIA,COMPLETE,PILOT
from evaluation import evaluate

NAMES={'Z':'Zebra finch','B':'Bengalese finch','C':'Canary'}
RUNS={
    'full':'Clock marks every 100 ms',
    'bare':'No clock marks',
    'random':'No word alignment',
    'permuted':'Shuffled frames',
    'delayed':'Audio shifted by 1.4 s',
    'unroll':'Shift corrected after decoding',
    'other':'Answer from another song',
    'projected':'23 anchor directions',
    'native':'23 directions at word scale',
    'astra_codes':'Codes and descriptors',
    'astra_full':'Codes and full similarities',
    'astra_anchors':'Codes and eight anchors',
    'astra_shuffle':'Codes and shuffled similarities',
    'energy_astra':'Energy and Astra',
    'energy_ward':'Energy and Ward',
    'energy_single':'Energy and one type'
}
PROBES={
    'full/words/distance/token':'Word scores → type',
    'full/words/distance/ward':'Word scores → Ward',
    'random/words/distance/token':'Unaligned word scores → type',
    'permuted/words/distance/token':'Shuffled word scores → type',
    'full/words/component/ward':'Word scores, PC1 → Ward',
    'song/latent/distance/ward':'SongMAE → Ward',
    'song/latent/component/ward':'SongMAE, PC1 → Ward',
    'full/words/energy/ward':'Energy and word scores → Ward',
}
HEADS={
    'bare/selected/attended/distance/ward':'Attention output → Ward',
    'bare/matched/attended/distance/ward':'Control heads → Ward',
    'bare/selected/attended/energy/ward':'Energy and attention → Ward'
}
GROUPS={
    'frames':'Energy and continuous frames',
    'random':'Energy and unaligned frames',
    'duration':'Energy and equal vectors',
    'mean':'Energy and averaged frames',
    'swapped':'Shuffled means · as printed',
    'restored':'Shuffled means · restored to audio',
    'events':'Energy and event rotation',
    'event_random':'Energy and unaligned events',
    'reduced':'Energy and projected events',
    'translated':'Energy and natural word scale',
    'neighbors':'Energy and four text neighbors'
}


def text(x):
    return base64.b64encode(x).decode('ascii')


def raw_answers(path):
    return {(v['clip'],v['arm']):v['answer'] for v in map(json.loads,path.open())}


def normalize(units,ref,correct=None,proposals=None):
    truth=list(dict.fromkeys(r[2] for r in ref))
    score,proof=evaluate(units,ref)
    if correct is not None:
        assert list(map(tuple,correct))==proof['correct']
    binding={units[i][2]:truth.index(ref[j][2]) for i,j in proof['correct']}
    hits={i for i,j in proof['correct']}
    indices={}
    blocks=[]
    for i,(a,b,t) in enumerate(units):
        label=indices.setdefault(t,len(indices))
        blocks.append([round(a,2),round(b,2),label,binding.get(t,-1),int(i in hits)])
    n=len(units) if proposals is None else proposals
    return dict(rows=blocks,types=len(indices),joint=round(2*len(hits)/(len(ref)+n),7),
                hits=len(hits),count=n,temporal=score['iou_hits'])


def attention(c,digest):
    """Display the mean of 16 heads with one time bin per 20 ms. Full precision used in the tests."""
    p=ROOT/'cache/song_attention'/(c+'-bare.npz')
    assert hashfile(p)==digest
    with np.load(p) as data:
        a=data['weights'][0].astype(float)
    assert a.shape==(1000,1000)
    block=a.reshape(250,4,250,4).mean(axis=(1,3))
    # Relative strength in each row at lags of at least 200 ms, excluding the diagonal region.
    t=np.tri(250,k=-10,dtype=bool)
    earlier=np.where(t,block,0.)
    peak=earlier.max(1,keepdims=True)
    p=np.divide(earlier,peak,out=np.zeros_like(block),where=peak>0)
    levels=np.rint(255*np.sqrt(p)).astype('u1')
    best=np.where(peak[:,0]==0,-1,earlier.argmax(axis=1)).tolist()
    return dict(map=text(levels.tobytes()),best=best)


def build():
    for p in [F/'audio.sha256',PILOT/'scores.sha256',PILOT/'outputs.sha256']:
        check(p)
    media=jread(F/'audio.json')
    spec=jread(PILOT/'source.json')['clips']
    base=jread(PILOT/'details.json')
    rotate=jread(PILOT/'rotations.json')
    answers=raw_answers(PILOT/'outputs.jsonl')
    modes={k:['Glimmer reply' if i<9 else 'Earlier comparison',v] for i,(k,v) in enumerate(RUNS.items())}
    maps={}
    for folder in ('song_states','song_heads','song_groups','song_attention'):
        p=ROOT/folder/'scores.sha256'
        if p.exists():
            check(p)
            maps[folder]=jread(p.parent/'scores.json')
    ready='song_attention' in maps
    obs=jread(ROOT/'song_attention/observations.json') if ready else {}
    extra={}
    for folder,filename,features in [('song_states','estimate.json',PROBES),('song_heads','calls.json',HEADS),
                                      ('song_groups','details.json',GROUPS)]:
        if folder not in maps:
            continue
        source=ROOT/folder
        extra[folder]=jread(source/filename)
        if folder=='song_groups':
            group_answers=raw_answers(source/'outputs.jsonl')
            design=jread(source/'design.json')
        for name,title in features.items():
            modes[folder+'/'+name]=['Glimmer with proposed intervals' if folder=='song_groups'
                                  else 'External readout',title]
    clips={}
    for c in COMPLETE:
        ref=base[c]['ref']
        tracks={}
        for a in RUNS:
            row=base[c]['methods'][a]
            record=normalize(row['units'],ref,row['correct'])
            key=(c,a)
            if a=='unroll':
                key=(c,'delayed')
            elif a=='other':
                key=(c[0]+str(int(c[1])%4+1),'full')
            if key in answers:
                record.update(answer=answers[key],bad=len(row['bad']))
            tracks[a]=record
        for folder,features in [('song_states',PROBES),('song_heads',HEADS),('song_groups',GROUPS)]:
            if folder not in extra:
                continue
            for name in features:
                item=extra[folder][c][name]
                if folder=='song_groups':
                    t=normalize(item['units'],ref,item['correct'],len(design['clips'][c]['bounds']))
                    prompt_key='swapped' if name=='restored' else name
                    t.update(answer=group_answers[c,prompt_key],bad=len(item['bad']))
                    if name in ('restored','swapped'):
                        order=design['clips'][c]['permutation']
                        assert len(item['units'])==len(order)
                        for b,unit in zip(t['rows'],item['units'],strict=True):
                            b[2]=ord(unit[2])-65
                        t['permutation']=order
                else:
                    t=normalize(item,ref)
                tracks[folder+'/'+name]=t
        audio=(MEDIA/(c+'.ogg')).read_bytes()
        image=(MEDIA/(c+'.bin')).read_bytes()
        assert H(audio)==media[c]['track'] and H(image)==media[c]['display']
        clips[c]=dict(bird=spec[c]['bird'],species=NAMES[c[0]],ref=normalize(ref,ref),
                  anchors=sorted(rotate[c]['anchors']),audio=text(audio),spec=text(image),tracks=tracks,
                  attention=attention(c,obs[c+'/bare']['sha']) if ready else None)
    old=jread(PILOT/'scores.json')
    for k,m in modes.items():
        avg=float(np.mean([x['tracks'][k]['joint'] for x in clips.values()]))
        folder,_,name=k.partition('/')
        d=maps[folder] if name else old
        expected=d['groups']['all'][name or k]['mean']['joint_f1']
        assert abs(avg-expected)<1e-6,(k,avg,expected)
        m.append(round(avg,6))
    return dict(modes=modes,clips=clips)


def main():
    payload=build()
    encoded=json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    html=(F/'template.html').read_text()
    assert html.count('INSERT_RECORDS')==html.count('BROWSER_CODE')==1
    html=html.replace('BROWSER_CODE',(F/'inspect.js').read_text()).replace('INSERT_RECORDS',encoded)
    target=F/'songs.html'
    target.write_text(html)
    print(target.name,len(payload['clips']),'clips',len(payload['modes']),'methods',target.stat().st_size,'bytes')


if __name__=='__main__':
    main()
