"""Small interactive comparison and local group explorer from the verified output files."""
from pathlib import Path
import json,csv,base64,io,sys
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from predict import TASKS,read
from evaluate import csvread
NAMES=['Birds','Amphibians','Insects','Mammals']
CLASSES=['Aves','Amphibia','Insecta','Mammalia']
def encode(a):return json.dumps(a,separators=(',',':'))
def main():
    s=read(ROOT/'summary.json');x=read(ROOT/'exploratory.json')
    subset=['unshown','all','novel_species']
    stats={}
    for selected in subset:
        stats[selected]={}
        for k in ['perch','song']:
            series={}
            for choice in ['direct','rank','excess','raw']:
                suffix={'direct':'','rank':'_rank','excess':'_excess','raw':''}[choice]
                prefix='raw_' if choice=='raw' else ''
                groups=[]
                d=x if choice=='excess' else s
                for style in ['group','single']:
                    a=d[selected]['methods'][k+'_'+prefix+style+suffix]
                    groups.append([[v['accuracy'],v['sensitivity'],v['specificity'],v['n']] for v in a['tasks'].values()])
                series[choice]=groups
            stats[selected][k]=series
    groups={};summ={}
    r=csvread(ROOT/'groups.csv')
    for model,tag in [('perch','a17'),('song','k26')]:
        rows=[v for v in r if v['encoder']==model]
        mat=np.load(ROOT/(model+'_readout.npz'))
        spec=read(ROOT/(model+'_groups.json'))
        groups[model]=[]
        summ[model]=[sum(int(v['typical_correct']) for v in rows),sum(int(v['individual_correct']) for v in rows)]
        for j,v in enumerate(rows):
            src=ROOT/'inputs'/f'{tag}_{1+j//9}.png'
            # Only convert the data plot for the lightweight explorer. The actual model saw PNG sheets.
            with Image.open(src) as sheet:
                scan=sheet.crop((0,(j%9)*170,1380,(j%9+1)*170))
                buf=io.BytesIO();scan.save(buf,'WEBP',quality=83,method=4)
                thumb='data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode()
            human=[int(v[t]) for t in CLASSES]
            human.append(int(v['total'])-sum(human))
            groups[model].append(dict(id=j+1,n=int(v['total']),truth=human,representatives=[NAMES[CLASSES.index(c)] if c in CLASSES else 'Other' for c in v['examples'].split()],
                joint=(mat['grouped'][j]*100).round(2).tolist(),solo=(mat['individual'][j]*100).round(2).tolist(),img=thumb,linked=spec[j]['linked'],within=spec[j]['within']))
    allstats=dict(series=stats,groupCorrect=summ)
    chart=(ROOT/'plot.tpl').read_text().replace('CHART_DATA',encode(allstats))
    (ROOT/'comparison.html').write_text(chart)
    if (ROOT/'viewer.tpl').exists():
        viewer=(ROOT/'viewer.tpl').read_text().replace('GROUP_DATA',encode(groups))
        (ROOT/'groups.html').write_text(viewer)
if __name__=='__main__':main()
