"""Build an interactive comparison and local listening editions from the archived evidence."""
from pathlib import Path
import base64
from hashlib import sha256
import sys
import json

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import read,check,ARMS
from prompts import shuffle


def data():
    res=read('summary.json')
    dx=read('diagnostics.json')
    out={}
    for name in ('new','replay'):
        group=res[name]
        out[name]=dict(n=group['n'],primary={k:group['methods']['paired'][k] for k in ('first','return','length','novel','all')},
              matches={k:v['first'] for k,v in group['methods'].items()},swap=group['name_swap']['first'],
              conf=dx[name]['post']['confusion']['paired'],scores=dx[name]['post']['ranks'],p=group['exact']['p'])
    out['cases']=[]
    records=zip(read('joined.json'),read('cases.json'),read('codes.json'),read('audio.json'),strict=True)
    for row,r,c,s in records:
        assert r['id']==row['id']==s['id']==c['id']
        bg=r['bg']
        case=dict(id=r['id'],src=r['taxon'],panel=r['panel'],names=r['refs'],gold=r['gold'],truth=r['transcript'],
                  song=c['song'],mel=c['mel'],shuffle=[shuffle(w,c['id'],j) for j,w in enumerate(c['song'])],
                  ref=[f['label'] for f in r['files'][:2]],actual=[f['label'] for f in r['files'][2:]],
                  intervals=s['intervals'],pred={a:[row['predictions'][a][k] for k in ('transcript','answers')] for a in ARMS},
                  files=[f['name'] for f in r['files']],license=r['files'][0]['license'],
                  bg=[bg['original'],bg['url'],bg['license']])
        out['cases'].append(case)
    return out


def payload(limit):
    result=[]
    for row in read('audio.json')[:limit]:
        clips=[]
        for rec in row['clips']:
            buf=(ROOT/'cache/flac'/rec['name']).read_bytes()
            assert sha256(buf).hexdigest()==rec['sha256'] and buf[:4]==b'fLaC'
            clips.append('data:audio/flac;base64,'+base64.b64encode(buf).decode())
        result.append(clips)
    return result


def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')


def main():
    check('main_results.sha256')
    check('diagnostic_results.sha256')
    manifest=dump(data())
    base=(ROOT/'show.tpl').read_text().replace('%%DATA%%',manifest)
    for count,filename in [(0,'comparison.html'),(16,'examples.html'),(96,'listen.html')]:
        if count and '--audio' not in sys.argv:
            continue
        content=base.replace('%%SOUNDS%%',dump(payload(count)))
        dest=ROOT/filename
        dest.write_text(content)
        assert dest.stat().st_size < 22*1024*1024
        print(filename,dest.stat().st_size,'bytes')


if __name__=='__main__':
    main()
