"""Construct a self-contained listening and result viewer. Local file, no web server or remote data loads."""
from common import *
import sys
from matching import matching, add_published

FOLDER=ROOT/'exhibit'
ASSETS=ROOT/'cache/exhibit'
def slim(info):
    rows=[]
    for v in info['rows']:
        item={k:x for k,x in v.items() if k not in ('initial','language','control')}
        for arm in ['initial','language','control']:
            s=v[arm]
            item[arm]=None if s is None else {k:s.get(k) for k in ['method','file','value','result','scored','ci95']}
        rows.append(item)
    return dict(rows=rows)
def main(draft=False):
    package={}
    for key in ['crow','animals','speech']:
        path=ASSETS/(key+'.json')
        if draft and not path.exists():continue
        package[key]=jread(path)
        assert package[key]['examples']
    if not draft:
        for manifest in ['span/beans-scores','span/speech-scores','results/comparison','sketch/scores','vision/answers']:
            check(ROOT/(manifest+'.sha256'))
        assert all(len(x['generated'])==4 and 'joint' in x['votes'] for x in package['crow']['examples'])
    if 'animals' in package:
        package['rotation']=matching(package['animals'])
    path=ROOT/'results/comparison.json'
    if path.exists():
        package['benchmark']=slim(jread(path))
        add_published(package['benchmark'])
    payload=json.dumps(package,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    tpl=(FOLDER/'fieldbook.tpl').read_text()
    js=(FOLDER/'interface.js').read_text()
    js=js.replace('/* ROTATION */',(FOLDER/'rotation.js').read_text())
    assert '</script>' not in js.lower()
    assert tpl.count('__PAYLOAD__')==tpl.count('__INTERFACE__')==1
    document=tpl.replace('__INTERFACE__',js).replace('__PAYLOAD__',payload)
    dest=ASSETS/'preview.html' if draft else FOLDER/'study.html'
    dest.write_text(document)
    print(dest,round(dest.stat().st_size/1.e6,2),'MB',list(package))
if __name__=='__main__':main('--draft' in sys.argv)
