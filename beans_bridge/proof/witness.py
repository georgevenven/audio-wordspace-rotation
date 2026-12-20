"""Enumerate only differences caused by an individual adjacent float, using another BLAS."""
from replay import *
from numerical import values


def audit():
    old=np.load(BASE/'cache/proof-reference.npy',mmap_mode='r')
    out={(r['item'],r['mode'],int(r['seed'])):r for r in read('outputs.csv')}
    scale=json.loads((FOLDER/'format.json').read_text())
    norm=scale['gain']*scale['median_norm']
    changes={}
    pairs={}
    for j,(item,variants) in enumerate(values()):
        for m,name in enumerate(MODES):
            x=variants[name].copy()
            current=x[-1]
            original=old[j,m]
            diff=np.flatnonzero(current!=original)
            if not len(diff):continue
            assert len(diff)==1
            i=int(diff[0])
            assert np.nextafter(original[i],current[i])==current[i]
            assert abs(original[i]-current[i])<1.e-12
            changes[item+'/'+name]=dict(coordinate=i,mkl=float(original[i]),openblas=float(current[i]))
            previous=x.copy()
            previous[-1]=original
            for seed in range(100,103 if name in MODES[:3] else 101):
                def pair(z):
                    v=rotate(z,seed,norm)
                    if name=='broken':v[-1]=rotate(z[-1:],seed+5000,norm)[0]
                    return [sha(z),sha(v)]
                row=out[item,name,seed]
                assert pair(previous)==[row['signal_hash'],row['slot_hash']]
                pairs[f'{item}/{name}/{seed}']=pair(x)
    assert len(changes)==2 and len(pairs)==4
    data=dict(differences=changes,pairs=pairs)
    path=FOLDER/'roundoff.json'
    if path.exists():assert data==json.loads(path.read_text())
    else:path.write_text(json.dumps(data,indent=2)+'\n')
    print('Verified one-ULP alternate digests for',len(pairs),'of',len(out),'reads')


if __name__=='__main__':audit()
