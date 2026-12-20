"""Reapply the exact, earlier waveform-only gate with no support sounds."""
from base import *
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly
sys.path.insert(0,str(ROOT/'salience'))
import calibrate as old
from filterbank import maximum,source
ORIG=ROOT/'salience'
INPUTS=[Path(__file__),FIELD/'base.py',*[ORIG/(s+'.py') for s in ('filterbank','ridges','calibrate')]]


def reading(item):
    key,x=item
    y=maximum(resample_poly(x,10,3))
    assert y.shape==(128000,)
    # Keep the earlier extractor and its null signal exactly, including floating point conventions.
    data=np.stack([y,*source(y)]).astype('f')
    dest=old.DEST/(key+'.npy')
    try:
        np.save(dest,data)
        return old.measure(key)
    finally:
        dest.unlink(missing_ok=True)


def verify():
    check(ORIG/'matched.sha256')
    target=jread(ORIG/'matched.json')
    for k in sorted(target)[::17]:
        assert old.measure(k)[1]==target[k]
    print('Prior raw-waveform control reproduced on 19 earlier recordings.')


def main(test):
    start=time.monotonic()
    verify()
    if not test:
        items=fileset('gibbon')
        folder=cache_dir('wave',INPUTS+[Z/'release.sha256'])
    import shutil
    # A single three-wave temporary stays in the process-private directory while being read.
    scratch='/dev/shm' if Path('/dev/shm').is_dir() and shutil.disk_usage('/dev/shm').free>10000000 else None
    with tempfile.TemporaryDirectory(dir=scratch) as work,ThreadPoolExecutor(max_workers=2) as pool:
        old.DEST=Path(work)
        done=0
        for keys,x in [partial('gibbon',32)] if test else batches('gibbon'):
            done+=len(keys)
            if not test and (folder/(keys[0]+'.json')).exists():continue
            results=dict(pool.map(reading,zip(keys,x,strict=True)))
            print(done,'windows, in batch',len(keys),'any ridge',sum(v['events']>0 for v in results.values()),
                   'elapsed',round(time.monotonic()-start,1),'s',flush=True)
            if not test:save_batch(folder,keys[0],results)
    if test:return
    out=finish(folder,items)
    dest=FIELD/'wave.json';save(dest,out,True)
    commit('wave',[dest,*INPUTS,ORIG/'matched.sha256'])


if __name__=='__main__':main('test' in sys.argv)
