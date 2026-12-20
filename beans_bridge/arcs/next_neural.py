"""Run the identical SongMAE measurement on the 310 T4 windows, without matching to other releases."""
from scan import excerpts,AR
from common import ROOT,H,check,freeze,save,jread
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0,str(ROOT/'field'))
from neural import dictionary,setup,representation,encode,FIELD
from locate_events import events


def main():
    check(FIELD/'methods.sha256')
    check(AR/'next.sha256')
    ids,x=excerpts()
    net=setup()
    hz,templates=dictionary()
    data={}
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(x),4):
            samples=np.stack(list(pool.map(representation,x[start:start+4])))
            a=encode(net,templates,samples).astype('f2')
            for name,v in zip(ids[start:start+4],a,strict=True):
                data[name]=events(v,hz)
    assert len(data)==310 and data.keys()==jread(AR/'next.json').keys()
    path=AR/'next_neural.json'
    if path.exists():assert jread(path)==data
    else:save(path,data,True)
    freeze(AR/'next_neural.sha256',[path,AR/'next.sha256',FIELD/'methods.sha256',Path(__file__)])
    print('Measured',len(data),'distinct T4 windows')


if __name__=='__main__':
    main()
