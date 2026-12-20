"""Pack non-audio evidence, then replay the unzipped files with network-free commands."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import os
import re
import sys
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'beans_dax_results.zip'
selected=[p for p in ROOT.iterdir() if p.is_file() and
          (p.suffix in {'.json','.csv','.py','.tpl','.npz','.sha256','.log','.md','.sh','.cjs'} or p.name=='comparison.html')]
for folder in ['inputs','responses']:
    selected.extend(p for p in (ROOT/folder).iterdir() if p.is_file() and p.suffix=='.txt')
assert all(not p.is_symlink() for p in selected)
for p in selected:
    if p.suffix=='.md':
        for s in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            assert s.startswith('https://') or p.parent/s in selected,s

with TemporaryDirectory(dir=ROOT.parent) as tmp:
    work=Path(tmp)
    dest=work/OUT.name
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for f in sorted(selected):
            z.write(f,str(f.relative_to(ROOT.parent)))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        z.extractall(work)
    env=dict(os.environ,PYTHON_BIN=sys.executable,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
    extracted=work/ROOT.name
    subprocess.run([sys.executable,'-I','-B','verify.py'],cwd=extracted,check=True,env=env)
    subprocess.run([sys.executable,'-I','-B','geometry.py'],cwd=extracted,check=True,env=env)
    subprocess.run(['bash','rescore.sh'],cwd=extracted,check=True,env=env,stdout=subprocess.DEVNULL)
    for f in selected:
        assert (extracted/f.relative_to(ROOT)).read_bytes()==f.read_bytes(),f
    dest.replace(OUT)
print('Offline replay identical for all',len(selected),'files. ZIP bytes',OUT.stat().st_size,'digest',sha256(OUT.read_bytes()).hexdigest())
