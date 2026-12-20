"""Create and test the portable results ZIP. Do not include raw files or model outputs."""
from pathlib import Path
import hashlib
import re
import subprocess
import sys
import tempfile
import zipfile

root=Path(__file__).resolve().parent
out=root.parent/'beans_probes_results.zip'
parts=[p for p in root.iterdir() if p.is_file() and p.suffix in {'.py','.sh','.md','.csv','.tpl','.html','.json','.sha256'}]
parts.extend(root/p for p in ['predict.log','results.log','replay.log','orient.log','embeddings.log'])
for folder,ext in [('inputs','*.txt'),('responses','*.txt'),('state','*.npz')]:
    parts.extend((root/folder).glob(ext))
parts=sorted(parts)
assert len(parts)==len(set(parts)) and all(p.is_file() and not p.is_symlink() for p in parts)
for p in parts:
    if p.suffix=='.md':
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if not target.startswith('https://'):
                assert root/target in parts,target
with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
    temp=Path(tmp)
    a=temp/out.name
    with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in parts:
            z.write(p,arcname=root.name+'/'+str(p.relative_to(root)))
    with zipfile.ZipFile(a,'r') as z:
        assert z.testzip() is None
        z.extractall(temp)
    dest=temp/root.name
    for p in parts:
        assert p.read_bytes()==(dest/p.relative_to(root)).read_bytes()
    subprocess.run([sys.executable,'-I','-B','review.py'],cwd=dest,check=True)
    a.replace(out)
print('Verified',len(parts),'files,',out.stat().st_size,'bytes. SHA-256',hashlib.sha256(out.read_bytes()).hexdigest())
