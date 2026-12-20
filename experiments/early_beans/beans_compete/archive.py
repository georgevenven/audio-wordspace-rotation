"""Assemble a portable results directory and run the standard-library replay from it."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'beans_compete_results.zip'
files=[p for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.py','.md','.tpl','.html','.csv','.json','.sh','.sha256'}]
files.extend(ROOT/p for p in ['predict.log','join.log','results.log','encode.log','details.log','replay.log','energy_extract.log','energy.log','date_audit.log','pitch_matches.log'])
for sub in ['inputs','responses']:
    files.extend(p for p in (ROOT/sub).iterdir() if p.is_file())
assert len(files)==len(set(files)) and not any(p.is_symlink() for p in files)
for f in files:
    if f.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            assert link.startswith('https://') or f.parent/link in files,link
with TemporaryDirectory(dir=ROOT.parent) as tmpdir:
    tmp=Path(tmpdir)
    path=tmp/OUT.name
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in sorted(files):
            z.write(f,ROOT.name+'/'+str(f.relative_to(ROOT)))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        z.extractall(tmp)
    for f in files:
        assert f.read_bytes()==(tmp/ROOT.name/f.relative_to(ROOT)).read_bytes()
    subprocess.run([sys.executable,'-I','-B','verify.py'],cwd=tmp/ROOT.name,check=True)
    subprocess.run(['bash','rescore.sh'], cwd=tmp/ROOT.name, check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, PYTHON_BIN=sys.executable))
    for f in files:
        assert f.read_bytes()==(tmp/ROOT.name/f.relative_to(ROOT)).read_bytes(), f.name
    print("Replayed the extracted archive offline. All files match.")
    path.replace(OUT)
print('Verified',len(files),'files,',OUT.stat().st_size,'bytes. SHA-256',hashlib.sha256(OUT.read_bytes()).hexdigest())
