"""Pack small, deterministic research deliverables, excluding raw audio, caches and model weights."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OFFICIAL=ROOT.parent/'beans_tier4/official'
OUT=ROOT/'release'
AUDIT=['README.md','plan.md','source_review.csv','task_rows.csv','summary.json','all_sources.json','recheck.py','verify_release.py']
DEMO=['demo/README.md','demo/live-requirements.txt','demo/raw_lookup.py','demo/songcode.py','demo/test_lookup.py',
      'demo/examples.json','demo/examples.npz','common.py','span/geometry.py','induction/carrier.py',
      'bridge/vectors.py','bridge/glimmer.py','bridge/song.py','tools/build_demo.sh','tools/python.sh',
      'tools/vector_link.sh','tools/vectors.cpp','tools/read.cpp','tools/get_model.py',
      'sources/llama_sha.txt','sources/chat_template.jinja','sources/model.json','sources/LICENSE',
      'sources/USAGE_POLICY.md','results/environment.json','docs/induction.md','docs/span.md']
SCORES=['results/regrade.py','results/requirements.txt','results/environment.json','results/predictions.csv.gz',
        'results/comparison.csv','results/comparison.json','results/protocol.json','results/input_audit.json',
        'results/accessible.json','results/reuse.json','docs/comparison.md','docs/reuse.md','docs/design.md',
        'docs/induction.md','docs/span.md','results/README.md',
        'results/margins.csv','results/margins.json','docs/margins.md',
        'results/SCORECARD.md','results/versions.json','results/versions.csv',
        'results/fairness.json','results/caption-lengths.json','docs/versions.md','docs/captions.md']
EXPECTED=json.loads((ROOT/'results/environment.json').read_text())['official_sha256']


def collect(names,src=ROOT,prefix=''):
    data={}
    for k in names:
        p=src/k
        if not p.resolve().is_relative_to(src.resolve()):raise ValueError('Path outside research archive')
        if not p.is_file():raise FileNotFoundError(k)
        data[prefix+k]=p.read_bytes()
    return data


def vendor():
    files=[str(p.relative_to(OFFICIAL)) for p in (OFFICIAL/'beans_next').rglob('*')
           if p.is_file() and (p.suffix in {'.py','.json','.yaml'} or p.name in {'LICENSE','NOTICE'})]
    files+=['LICENSE','scripts/build_t3_results_table.py']
    values=collect(files,OFFICIAL)
    for k,value in EXPECTED.items():
        assert sha256(values[k]).hexdigest()==value
    return {'vendor/beans-next/'+k:v for k,v in values.items()}


def save(name,data):
    OUT.mkdir(exist_ok=True)
    sums=''.join(f'{sha256(data[k]).hexdigest()}  {k}\n' for k in sorted(data))
    data['SHA256SUMS.txt']=sums.encode('utf-8')
    path=OUT/(name+'.zip')
    temp=path.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as pack:
        for k in sorted(data):
            assert not Path(k).is_absolute() and '..' not in Path(k).parts
            info=zipfile.ZipInfo(name+'/'+k,(2026,12,19,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100644<<16)
            pack.writestr(info,data[k])
    with zipfile.ZipFile(temp) as reread:
        assert reread.testzip() is None and len(reread.namelist())==len(data)
        for k,v in data.items():assert reread.read(name+'/'+k)==v
    temp.replace(path)
    print(name,len(data),'verified members',path.stat().st_size,'bytes',sha256(path.read_bytes()).hexdigest())


def build(name):
    if name=='snr-source-audit':
        data=collect(AUDIT,ROOT/'audit')
    elif name=='five-sounds':
        data=collect(DEMO)
        data['README.md']=b'# Five sounds\n\n[Open the demo guide](demo/README.md) for setup. Try these commands with NumPy and SciPy installed.\n\n    python demo/test_lookup.py\n    python demo/raw_lookup.py --example crow\n\nThe offline reader verifies and replays the original predictions. See the guide for fresh local Glimmer inference.\n'
    elif name=='beans-next-regrade':
        data=collect(SCORES)
        data['README.md']=b'# BEANS-Next score verification\n\n[Read the results by task](results/SCORECARD.md) or [reproduce the scores](results/README.md).\n'
        data.update(vendor())
        data.update(collect(AUDIT,ROOT/'audit','audit/'))
    else:raise ValueError(name)
    save(name,data)


if __name__=='__main__':
    for k in sys.argv[1:]:build(k)

