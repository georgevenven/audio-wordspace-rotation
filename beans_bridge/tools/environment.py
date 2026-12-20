"""Small portable record of exact artifacts used, without private filesystem paths or environment variables."""
from common import *
import sys,subprocess,platform
import importlib.metadata as metadata
def digest(path):
    with path.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()
def main():
    from glimmer import MODEL,SHA
    sys.path.insert(0,str(ROOT/'tools/ort'))
    sys.path.insert(0,str(ROOT/'tools/pitch'))
    sys.path.append(str(BASE/'extra_pkgs'))
    packages=['numpy','scipy','scikit-learn','matplotlib','Jinja2','pyarrow','librosa','soundfile','torch',
        'torchvision','torchaudio','transformers','einops','Pillow','soxr','onnxruntime-gpu','torchcrepe','dasheng',
        'resampy','tokenizers','requests','pydantic','pandas','scikit-image','h5py','scikit-learn','safetensors']
    versions={}
    for name in packages:
        try:versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:pass
    lab=Path(sys.executable).parents[2]
    commit=git('-C',str(lab),'rev-parse','HEAD')
    assert commit=='c71d4454e2e5e8c28210a30baf8d365b0631d3ee'
    weights={p.name:p for p in (ROOT/'models').iterdir() if p.is_file()}
    song=Path.home()/'.cache/huggingface/hub/models--georgeven--songmae-base-32x1/snapshots'/MODEL_REV
    weights.update({'SongMAE/'+p.name:p for p in song.iterdir() if p.is_file()})
    weights.update({'Perch/'+name:BASE/'beans_gap/perch'/name for name in ['labels.csv','perch_v2.onnx','groups.csv']})
    weights.update({'CREPE/full.pth':ROOT/'tools/pitch/torchcrepe/assets/full.pth','Dasheng/base.pt':Path.home()/'.cache/torch/hub/checkpoints/dasheng_base.pt'})
    hashed={}
    for k,p in sorted(weights.items()):
        hashed[k]=dict(bytes=p.stat().st_size,sha256=digest(p))
        print(k,hashed[k]['sha256'][:15],flush=True)
    assert hashed[MODEL]['sha256']==SHA
    official={str(p.relative_to(OFFICIAL)):digest(p) for p in sorted((OFFICIAL/'beans_next').rglob('*.py'))}
    official['scripts/build_t3_results_table.py']=digest(OFFICIAL/'scripts/build_t3_results_table.py')
    data=dict(python=platform.python_version(),machine=platform.machine(),packages=versions,
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip(),
        revisions=dict(beans_release=RELEASE,official='f737a44a97abe8cf867ccc14ea4b33fed3be07d3',
           metadata_sha256=MDIG,SongMAE=MODEL_REV,lab=commit,Glimmer=jread(ROOT/'sources/model.json')['sha'],
           llama_cpp=(ROOT/'sources/llama_sha.txt').read_text().strip()),assets=hashed,official_sha256=official)
    dest=ROOT/'results/environment.json'
    if dest.exists():assert jread(dest)==data
    else:save(dest,data)
    freeze(ROOT/'results/environment.sha256',[dest,Path(__file__),ROOT/'sources/model.json',ROOT/'sources/llama_sha.txt'])
if __name__=='__main__':main()

