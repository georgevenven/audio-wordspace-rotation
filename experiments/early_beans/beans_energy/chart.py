"""Build a portable chart and an optional standalone listening copy."""
import base64
import csv
from hashlib import sha256
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from prompts import read,shuffle_word
from decode import check


def rows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def details():
    extra=read('diagnostic_results.json')
    data=read('summary.json')
    data['patterns']=read('patterns.json')['results']
    controlled=read('local_repeat_scores.json')
    data['blocks']=controlled['results']
    data['transfer']=read('natural_scores.json')['marked']
    data['excerpts']=read('local_repeat_displays.json')[:2]
    data['examplePicks']={v:{k:b[:2] for k,b in u.items()} for v,u in controlled['predictions'].items()}
    data['agreement']=extra['agreement']
    for sub,e in read('sensitivity.json')['panels'].items():
        data['band'][sub]['slot_ci']=e['slot']['ci95']
    data['corr']={k:v['mean'] for k,v in extra['correlations']['song'].items()}
    data['cases']=[]
    configuration=read('relabel.json')['new_to_old_zero_based']
    items=zip(rows('language.csv'),rows('followup.csv'),read('relations.json'),read('symbols.json'),read('descriptions.json'),configuration,strict=True)
    for q,f,r,s,words,order in items:
        assert q['case']==r['case']==s['case']
        song=s['song']['codes']
        fields={k:q[k] for k in ['song_letters','mel_letters','mixed_time','song_links','mel_links','direct','gold']}
        data['cases'].append(dict(src=q['source'],d=words,p=dict(**fields,song_relabel=f['same_screen']),
            order=order,ls=f['language_scores'],song_links=[round(v*1000) for v in r['song']['cosine']],
            mel_links=[round(v*1000) for v in r['mel']['cosine']],song_letters=song,mel_letters=s['mel']['codes'],
            mixed_time=[shuffle_word(c,q['case']+str(i)) for i,c in enumerate(song)],direct=[v['direct'] for v in r['clips']]))
    return data


def write(data,name,audio=None):
    if audio is not None:
        i=1 if audio['src']=='xeno-canto' else 0
        audio['blocks']={}
        for file in read('motif_listening.json'):
            if file['i']==i:
                buf=(ROOT/'cache/flac'/file['name']).read_bytes()
                assert sha256(buf).hexdigest()==file['digest']
                audio['blocks'][file['condition']]='data:audio/flac;base64,'+base64.b64encode(buf).decode()
        assert len(audio['blocks'])==3
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    page=(ROOT/'comparison.tpl').read_text().replace('%%DATA%%',payload).replace('%%AUDIO%%',
        json.dumps(audio,separators=(',',':')) if audio is not None else 'null')
    (ROOT/name).write_text(page)


def listen(data):
    sources=read('sources.json')
    files=[]
    labels=[]
    for i,s in enumerate(sources):
        path=ROOT/'cache/flac'/f'{i:03d}.flac'
        buf=path.read_bytes()
        assert buf[:4]==b'fLaC' and sha256(buf).hexdigest()==s['flac_sha256']
        files.append('data:audio/flac;base64,'+base64.b64encode(buf).decode())
        labels.append([s['url'],s['license'],s['original'],s['seconds'],s['offset']])
    with np.load(ROOT/'neighborhood.npz') as z:
        source=np.repeat([r['src'] for r in data['cases']],4)
        select=(source[:,None]==source[None,:])&~np.eye(len(source),dtype=bool)
        nb={k:np.argmax(np.where(select,z[k],-np.inf),axis=1).tolist() for k in ['song','mel']}
    assert len(files)==len(labels)==288
    selected=[0,next(i for i,c in enumerate(data['cases']) if c['p']['song_links']==c['p']['gold']),
              next(i for i,c in enumerate(data['cases']) if c['p']['song_links']==''.join(c['p']['song_relabel'][c['order'].index(j)] for j in range(4))),
              next(i for i,c in enumerate(data['cases']) if c['p']['song_letters']==c['p']['gold'])]
    assert selected==[0,1,5,26]
    examples=dict(src='examples',clips=[f if i//4 in selected else None for i,f in enumerate(files)],labels=labels)
    write(data,'examples.html',examples)
    for src,name in [('inaturalist','listen_inaturalist.html'),('xeno-canto','listen_xeno_canto.html')]:
        clips=[file if s==src else None for file,s in zip(files,source)]
        assert sum(bool(x) for x in clips)==144
        write(data,name,dict(clips=clips,labels=labels,neighbors=nb,src=src))
        assert (ROOT/name).stat().st_size<25*1024*1024


if __name__=='__main__':
    for f in ['results.sha256','neighbor_results.sha256','locked.sha256','joined.sha256']:
        check(f)
    data=details()
    write(data,'comparison.html')
    if '--listen' in sys.argv:
        listen(data)
