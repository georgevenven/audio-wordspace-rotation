"""End-to-end check against the independent four-task output."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from presence import Presence
def main():
    detector=Presence()
    with (ROOT/'four/blind.csv').open() as f:rows=list(csv.DictReader(f))
    tasks=dict(zip(dict.fromkeys(v['task'] for v in rows),['Aves','Amphibia','Insecta','Mammalia']))
    assert list(tasks)==['bird-presence','amphibian-presence','insect-presence','mammal-presence']
    folders={'pilot':ROOT.parent/'beans_presence','transfer':ROOT.parent/'beans_presence/transfer',
             'fresh':ROOT/'full','additional':ROOT/'four'}
    files=json.loads((ROOT/'full/file_scores.json').read_text())
    selected={p for p,f in files.items() if f['silent']}
    for t in tasks:
        q=sorted([r for r in rows if r['task']==t],key=lambda x:abs(float(x['score'])-float(x['cutoff'])))
        selected.update(v['path'] for v in q[:4]+q[-2:])
    out={};delta=[]
    for r in rows:
        p=r['path']
        if p not in selected:continue
        if p not in out:out[p]=detector.predict(folders[r['panel']]/'cache'/Path(p).name)
        res=out[p]['groups'][tasks[r['task']]]
        assert res['threshold']==float(r['cutoff'])
        delta.append(abs(float(r['score'])-res['score']))
        assert int(res['present'])==int(r['prior'])
    assert len(out)==len(selected) and max(delta)<1e-4
    print(len(out),'clips',len(delta),'answers agree. Max score difference',max(delta))
if __name__=='__main__':main()
