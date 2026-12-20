"""Inspect the exact attention choices and pre-existing decisions behind the recurrence test."""
import base64
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from common import ROOT,H,jread,save,freeze,hashfile,check
from library import F,MEDIA,OLD,EXCERPTS,NEW,dataset
sys.path.insert(0,str(ROOT/'song_internal'))
from validation import (matrices,tables,disjoint,query,PILOT,COMPLETE,FRAME,file_for,
                        load,VIEW,F as INTERNAL)
from events import profile
from scores import temporal,name_match
from ask_song import saved

FULL=ROOT/'song_thirds'
GROUP=ROOT/'song_groups'

TITLES={'zf':'Zebra finch','bf':'Bengalese finch','canary':'Canary'}
MODES={
    'full':'Glimmer · 1,000 frames with a clock',
    'bare':'Glimmer · 1,000 frames without marks',
    'permuted':'Glimmer · shuffled time',
    'printed':'Glimmer · shuffled sounds in list order',
    'primary':'Glimmer · shuffled sounds put back',
    'chronological':'Glimmer · sounds in original order',
    'ward':'SongMAE · one mean per sound',
    'ward_three':'SongMAE · three means per sound',
    'attention':'Glimmer attention · automatic boundaries',
    'internal':'Energy · Glimmer attention and Ward',
    'thirds':'Glimmer · three parts of each sound',
    'constant':'Glimmer · repeated average',
    'limited':'Glimmer · three parts with letters A–L',
}
EXTRA={
    'control':'Glimmer · random orientation',
    'honest':'Glimmer · explicitly shuffled order',
    'direction':'Glimmer · directions only',
    'length':'Glimmer · lengths only',
    'constant_rows':'Glimmer · identical sounds',
}
CHANNELS=[VIEW,'input/thirds','full/selected/mean','full/matched/thirds','random/selected/thirds','permuted/selected/thirds']


def numbered(sequence):
    classes={}
    return [[round(a,3),round(b,3),classes.setdefault(t,len(classes))] for a,b,t in sequence]


def track(ref,units,expected,n=None,turn=None,bad=None):
    n=len(units) if n is None else n
    edges,_=temporal(units,ref)
    hits=name_match(edges,units,ref)
    score=(2*len(hits)/(n+len(ref))) if n+len(ref) else 1.
    if expected is not None:
        assert abs(float(expected)-score)<1.e-7,(score,expected)
    types={t:v for (_,_,t),(_,_,v) in zip(ref,numbered(ref),strict=True)}
    rename={units[i][2]:types[ref[j][2]] for i,j in hits.items()}
    bars=[]
    for i,(a,b,t) in enumerate(units):
        bars.append([round(a,2),round(b,2),str(t),rename.get(t,-1),int(i in hits)])
    d=dict(bars=bars,f1=round(score,7),n=n,correct=len(hits),timed=len(edges))
    if turn is not None:
        d.update(answer=turn['answer'],stopped=turn['ended'],bad=len(bad))
    return d


def b64(p,digest):
    data=p.read_bytes()
    assert H(data)==digest
    return base64.b64encode(data).decode()


def audible(target,c,asset):
    return dict(sound=b64(target/(c+'.ogg'),asset['track']),display=b64(target/(c+'.bin'),asset['display']))


def rankdata(c,frames,x,indices,ref,published):
    times,dropped=disjoint(ref)
    ranks=[]
    if not times:
        return [],[],dropped
    values=tables(c,frames,x,indices,times)
    rows=query(times,values)
    for q in rows:
        i=q['order']
        r=published[c,i]
        assert int(r['recent'])==q['recent']
        choices=[]
        scores=[]
        for j,name in enumerate(CHANNELS):
            if name not in values:
                continue
            scores_true=values[name][i,:i]
            pick=int(scores_true.argmax())
            top=scores_true==scores_true.max()
            item=int(times[pick][2]==times[i][2])
            assert int(top.sum())==1 and q[name]==item
            if name in r:
                assert abs(q[name]-float(r[name]))<1e-7
            choices.append(pick)
            scores.append([float(f'{v:.6g}') for v in scores_true])
        assert choices[0]<i
        ranks.append(dict(i=i,adjacent=q['recent'],choices=choices,scores=scores))
    assert len(rows)==sum(1 for label,i in published if label==c)
    return numbered(times),ranks,dropped


def collect(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pilot():
    for file in (OLD/'audio.sha256',PILOT/'scores.sha256',GROUP/'scores.sha256',INTERNAL/'events.sha256'):
        check(file)
    assets=jread(OLD/'audio.json')
    frames=np.load(FRAME)
    source=jread(PILOT/'source.json')['clips']
    refs=jread(PILOT/'details.json')
    direct=saved(PILOT/'outputs.jsonl')
    grouping=saved(GROUP/'outputs.jsonl')
    geom=jread(PILOT/'rotations.json')
    details=jread(GROUP/'details.json')
    design=jread(GROUP/'design.json')['clips']
    table={(r['clip'],r['arm']):r['joint_f1'] for r in collect(PILOT/'paired.csv')}
    typed={(r['clip'],r['arm']):r['joint_f1'] for r in collect(GROUP/'paired.csv')}
    earlier={}
    for r in collect(INTERNAL/'search-pilot.csv'):
        earlier[r['clip'],int(r['order'])]=dict(recent=r['recent'],**{VIEW:r['selected_raw_thirds']})
    from events import parse
    for c in COMPLETE:
        rec=refs[c]
        ref=rec['ref']
        w=np.load(file_for(c,'bare'))['weights']
        x=frames[c]
        items,ranks,excluded=rankdata(c,[('full',w)],x,geom[c]['anchors'],ref,earlier)
        tracks={}
        for k in ('bare','full','permuted'):
            entry=rec['methods'][k]
            tracks[k]=track(ref,entry['units'],table[c,k],turn=direct[c,k],bad=entry['bad'])
        intervals=design[c]['bounds']
        for name,key in [('primary','restored'),('printed','swapped'),('chronological','mean')]:
            v=details[c][key]
            reply=grouping[c,'swapped' if key=='restored' else key]
            tracks[name]=track(ref,v['units'],typed[c,key],len(intervals),reply,v['bad'])
        tracks['ward']=track(ref,details[c]['energy_ward']['units'],typed[c,'energy_ward'])
        more=parse(w[0],x,intervals,'selected')
        tracks['ward_three']=track(ref,profile(x,intervals,3),None)
        tracks['attention']=track(ref,more['selected/own_three'],None)
        tracks['internal']=track(ref,more['selected/energy_residual'],None)
        for name in ('energy_astra','astra_full','astra_codes'):
            tracks[name]=track(ref,rec['methods'][name]['units'],table[c,name])
        yield c,dict(phase='development',species=TITLES[source[c]['dataset']],bird=source[c]['bird'],
               order=design[c]['permutation'],times=items,ranks=ranks,excluded=excluded,
               truth=numbered(ref),tracks=tracks,**audible(EXCERPTS,c,assets[c]))


def validation():
    for p in [NEW/'summary.sha256',INTERNAL/'outcomes.sha256',F/'listening.sha256']:
        check(p)
    assets=jread(F/'listening.json')
    meta=dataset()
    refset=jread(NEW/'reference.json')['clips']
    entries=jread(NEW/'calls.json')
    raw=saved(NEW/'replies.jsonl')
    grades={(r['clip'],r['method']):r['joint_f1'] for r in jread(NEW/'grades.json')}
    base=jread(NEW/'representations.json')
    plan=jread(NEW/'prompts.json')
    cap=jread(NEW/'attention.json')
    estimates=jread(INTERNAL/'units.json')
    internal={(r['clip'],r['method']):r['joint_f1'] for r in collect(INTERNAL/'graded.csv')}
    lookup={(r['clip'],int(r['order'])):r for r in collect(INTERNAL/'search.csv')}
    for c,t in meta.items():
        ref=refset[c]['ref']
        x=load(c)
        items,ranks,excluded=rankdata(c,matrices(c,cap),x,base[c]['geometry']['anchors'],ref,lookup)
        tracks={}
        for k in ['full','bare','permuted','primary','printed','chronological','ward',*EXTRA]:
            arm='constant' if k=='constant_rows' else k
            entry=entries[c][arm]
            a='primary' if arm=='printed' else arm
            tracks[k]=track(ref,entry['units'],grades[c,arm],entry['proposals'],raw.get((c,a)),entry['bad'])
        for name,k in [('ward_three','input/ward_three'),('attention','full/selected/own_three'),
                       ('internal','full/selected/energy_residual')]:
            tracks[name]=track(ref,estimates[c][k],internal[c,k])
        yield c,dict(phase='validation',species=TITLES[t['dataset']],bird=t['bird'],order=plan[c]['primary']['order'],
                times=items,ranks=ranks,excluded=excluded,truth=numbered(ref),tracks=tracks,**audible(MEDIA,c,assets[c]))


def triples(table):
    check(FULL/'scores.sha256')
    decisions=jread(FULL/'decisions.json')
    turns=saved(FULL/'turns.jsonl')
    grades={(r['clip'],r['method']):r['joint_f1'] for r in collect(FULL/'graded.csv')}
    refset=jread(NEW/'reference.json')['clips']
    dev=jread(PILOT/'details.json')
    for c,info in table.items():
        ref=(dev if c in dev else refset)[c]['ref']
        for tag,k in [('thirds','ordered'),('constant','constant'),('limited','limited')]:
            v=decisions[c][k]
            info['tracks'][tag]=track(ref,v['units'],grades[c,k],v['proposals'],turns[c,k],v['bad'])


def main():
    test='pilot' in sys.argv
    clips={}
    for stream in ([pilot] if test else [validation,pilot]):
        for c,d in stream():
            clips[c]=d
            print(c,len(d['ranks']),len(d['truth']),d['excluded'])
    if not test:
        triples(clips)
    names={**MODES,**EXTRA,'astra_codes':'Earlier Astra · codes','astra_full':'Earlier Astra · similarities',
                       'energy_astra':'Earlier Astra · energy and neighbors'}
    data=dict(songs=clips,modes=names)
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    template=(F/'reader.html').read_text()
    html=template.replace('/*application*/',(F/'recall.js').read_text()).replace('__TABLE__',raw.replace('<',r'\u003c'))
    out=F/'recurrence.html'
    temp=out.with_suffix('.part')
    temp.write_text(html)
    temp.replace(out)
    print(len(clips),'recordings',sum(len(d['ranks']) for d in clips.values()),'recall decisions',
          out.stat().st_size,'bytes')


if __name__=='__main__':
    main()
