"""Measure the two releases completely independently and cache by input code hashes."""
from check_shapes import *
from pathlib import Path
from overlap.corpus import Z


def excerpts():
    paths=sorted(queries('gibbon'))
    assert len(paths)==310
    for f in paths:
        assert hashfile(locate(f))==Path(f).stem
    return [Path(f).stem for f in paths],np.stack([read(f) for f in paths])


def main():
    check(AR/'check.sha256')
    check(AR/'shape.sha256')
    check(Z/'release.sha256')
    inputs=[Path(__file__),AR/'shape.sha256',Z/'release.sha256',D/(T4['gibbon']+'.json'),ROOT/'overlap/corpus.py']
    root=ROOT/'cache/arcs'/H(''.join(hashfile(x) for x in inputs))[:18]
    root.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(5) as pool:
        sets={'next':[excerpts()],'zero':batches('gibbon')}
        for group,data in sets.items():
            output={}
            for j,(keys,x) in enumerate(data):
                saved=root/f'{group}-{j:02d}.json'
                if not saved.is_file():
                    found=dict(zip(keys,pool.map(run,x,chunksize=10),strict=True))
                    save(saved,found,True)
                result=jread(saved)
                assert list(result)==keys and not output.keys()&result.keys()
                output.update(result)
                print(group,len(output),'windows',round(time.monotonic()-start,2),'seconds',flush=True)
            assert len(output)=={'next':310,'zero':18560}[group]
            path=AR/(group+'.json')
            if path.exists():assert jread(path)==output
            else:save(path,output,True)
            freeze(AR/(group+'.sha256'),[path,AR/'check.sha256',*inputs])


if __name__=='__main__':
    main()
