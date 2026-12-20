"""Assemble a small, no-weights song audit with independent parsing of all candidate replies."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile
import zipfile

from common import ROOT,check,jread
sys.path.insert(0,str(ROOT/'tools'))
from packet import save
from regrade import audit,sanity

P=ROOT/'syllables'
A=ROOT/'song_groups'
N=ROOT/'new_songs'
T=ROOT/'song_thirds'
L=ROOT/'song_internal'
F=ROOT/'song_check'
NAME='check-songs'


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def trials(path):
    out={}
    for line in path.read_text().splitlines():
        t=json.loads(line)
        key=t['clip'],t['arm']
        assert key not in out
        out[key]={k:t[k] for k in ('sha','answer','ended','generated')}
    return out


def example(phase,truth,regions,bird):
    return dict(set=phase,truth=truth,bird=bird,times=regions,transcripts={},tests={})


def legacy(a):
    ret=dict(joint=float(a['joint_f1']),timed=int(a.get('iou_hits',a.get('timed'))),
             typed=int(a['joint_hits']))
    if a.get('strict'):
        ret['strict']=int(a['strict']=='True')
    return ret


def expected(a):
    return dict(joint=float(a['joint_f1']),event=float(a['event_f1']),
                typed=int(a['typed']),timed=int(a['timed']),strict=int(str(a['strict'])=='True'),
                proposals=int(a['proposals']),assigned=int(a['n_units']))


def add(clip,method,turn,source,expect,order=None,timing='energy'):
    assert method not in clip['tests']
    assert clip['transcripts'].setdefault(source,turn)==turn
    item=dict(source=source,expected=expect)
    if order is not None:
        item.update(order=order,timing=timing)
    clip['tests'][method]=item


def extra(clip,method,units,exp):
    assert method not in clip['tests']
    value={k:v for k,v in exp.items() if k in ('event','joint','timed','typed')}
    clip['tests'][method]=dict(units=units,expected=value)


def pilot():
    check(P/'scores.sha256')
    check(A/'scores.sha256')
    old=jread(P/'details.json')
    names=jread(P/'source.json')['clips']
    meta=jread(A/'design.json')['clips']
    birds={}
    data={}
    direct=trials(P/'outputs.jsonl')
    labels=trials(A/'outputs.jsonl')
    for c,info in old.items():
        bird=birds.setdefault((c[0],names[c]['bird']),len(birds))
        data[c]=example('development',info['ref'],dict(energy=meta[c]['bounds']),bird)
    for row in rows(P/'paired.csv'):
        c,k=row['clip'],row['arm']
        if (c,k) in direct:
            add(data[c],k,direct[c,k],'frames/'+k,legacy(row))
        elif k.startswith(('astra_','energy_')):
            extra(data[c],k,old[c]['methods'][k]['units'],legacy(row))
    for row in rows(A/'paired.csv'):
        c,k=row['clip'],row['arm']
        if k.startswith('energy_'):
            continue
        a='swapped' if k=='restored' else k
        times=meta[c]['bounds']
        order=meta[c]['permutation'] if k=='restored' else list(range(len(times)))
        exp=legacy(row)
        exp.update(assigned=int(row['assigned']),proposals=int(row['proposals']))
        add(data[c],'groups/'+k,labels[c,a],'groups/'+a,exp,order)
    return data


def validation():
    check(N/'summary.sha256')
    check(L/'outcomes.sha256')
    refs=jread(N/'reference.json')['clips']
    designs=jread(N/'prompts.json')
    proposals=jread(N/'representations.json')
    outputs=trials(N/'replies.jsonl')
    calls=jread(N/'calls.json')
    internal=jread(L/'units.json')
    data={}
    birds={}
    for c,r in refs.items():
        bird=birds.setdefault((c[0],r['bird']),len(birds))
        data[c]=example('validation',r['ref'],proposals[c]['timing'],bird)
    for row in jread(N/'grades.json'):
        c,k=row['clip'],row['method']
        t=data[c]
        if k=='other':
            # This is another song's exact turn. Keep the other file as the only source.
            continue
        if k in ('ward','single','frequent_ward','null_ward'):
            extra(t,k,calls[c][k]['units'],expected(row))
            continue
        source='primary' if k=='printed' else k
        plan=designs[c][source]
        order=plan['order']
        if k=='printed':
            order=list(range(len(t['times']['energy'])))
        name=k if order is None else 'groups/'+k
        prefix='frames/' if order is None else 'groups/'
        timing=k if k in ('frequent','null') else 'energy'
        turn=outputs[c,source]
        assert plan['sha']==turn['sha']
        add(t,name,turn,prefix+source,expected(row),order,timing)
    for row in rows(L/'graded.csv'):
        c,k=row['clip'],row['method']
        if k in ('input/ward_three','full/selected/own_three','full/selected/energy_residual'):
            extra(data[c],'derived/'+k,internal[c][k],expected(row))
    return data


def triples(data):
    check(T/'scores.sha256')
    raw=trials(T/'turns.jsonl')
    plan=jread(T/'plan.json')
    for row in rows(T/'graded.csv'):
        c,k=row['clip'],row['method']
        if k in ('single','ward','ward_three'):
            continue
        entry=data[c]
        assert entry['times']['energy']==plan[c]['times']
        arm='ordered' if k=='printed' else k
        q=plan[c]['order']
        order=list(range(len(q))) if k=='printed' else q
        assert raw[c,arm]['sha']==plan[c]['arms'][arm]['sha']
        add(entry,'thirds/'+k,raw[c,arm],'thirds/'+arm,expected(row),order)


def build():
    data=pilot()
    data.update(validation())
    triples(data)
    assert len(data)==102
    assert sum(len(t['transcripts']) for t in data.values())==84+120+1350+816
    sanity()
    audit(data)
    files={name:(F/name).read_bytes() for name in ['regrade.py','README.md']}
    files['songs.json']=(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    save(NAME,files)
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as where:
        with zipfile.ZipFile(ROOT/'release'/(NAME+'.zip')) as packet:
            packet.extractall(where)
        subprocess.run(['python3','-I','-B','regrade.py','--show','Z01','groups/primary'],
                       cwd=Path(where)/NAME,check=True)


if __name__=='__main__':
    if 'pilot' in sys.argv:
        sanity()
        audit(pilot())
    else:
        build()
