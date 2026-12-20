"""Check the full sequence fed to Glimmer, including unchanged prompt positions, and all angles."""
from common import *
import sys,csv
sys.path[:0]=[str(ROOT/'orient'),str(ROOT/'proof')]
import arrange
import portable
import export
from demo.raw_lookup import prepare,slots
from metrics import csvout
import numpy as np

E=ROOT/'turn'
M=ROOT/'orient'


def angles(x):
    u=x.astype('d')
    u/=np.linalg.norm(u,axis=1)[:,None]
    return u@u.T


def distances(x):
    u=x.astype('d')
    return np.linalg.norm(u[:,None]-u,axis=2)


def main():
    check(ROOT/'proof/export.sha256')
    check(M/'beans.sha256')
    fmt,table,places=export.scaffold()
    assert fmt==jread(ROOT/'proof/format.json')
    refs=arrange.words()
    np.testing.assert_array_equal(refs,arrange.vocab())
    orientation={tuple(r['key']):r for r in map(json.loads,(M/'beans.jsonl').open())}
    originals={r['item']:r for r in portable.read('outputs.csv') if r['mode']=='span' and r['seed']=='100'}
    with np.load(ROOT/'induction/codes.npz') as f:
        codes=dict(zip(f['sources'],f['codes'],strict=True))
    cases=portable.read('questions.csv')
    assert len(orientation)==8320 and len(originals)==len(cases)==640
    records=[]
    n=0
    for episode in cases:
        group,k=episode['group'],episode['item']
        raw=np.stack([codes[episode[q]] for q in 'ABCDQ'])
        signal=prepare(raw,'span')
        baseline=slots(signal,100)
        old=originals.pop(k)
        table[places]=baseline
        assert H(table.tobytes())==old['full_hash']
        assert H(signal.tobytes())==old['signal_hash'] and H(baseline.tobytes())==old['slot_hash']
        base=angles(baseline)
        orig=angles(signal)
        c=arrange.Carrier(signal[:4],refs[:4])
        all_v=dict(arrange.package(signal,c,refs,'beans'))
        for name,v in all_v.items():
            obs=orientation.pop((group,k,name))
            table[places]=v
            assert H(table.tobytes())==obs['vector_sha']
            assert H(v.tobytes())==obs['slot_sha'] and old['signal_hash']==obs['signal_sha']
            assert obs['tokens']==len(table)==194 and obs['input_sha']==fmt['prompt_sha']
            assert obs['top']=='ABCD'[int(np.argmax(obs['logits']))]
            n+=1
        rigid=angles(all_v['rigid'])
        t=distances(all_v['translated'])/c.radius
        ranks=np.argsort(base[-1,:4])
        assert all(np.array_equal(ranks,np.argsort(a[-1,:4])) for a in [orig,rigid,-t])
        record=dict(group=group,item=k,query=episode['Q'],input=H(signal.tobytes()),
                    random_vs_source=float(abs(base-orig).max()),
                    rigid_vs_source=float(abs(rigid-orig).max()),
                    rigid_vs_random=float(abs(rigid-base).max()),
                    translated_distance=float(abs(t-distances(signal)).max()))
        records.append(record)
    assert n==8320 and not orientation and not originals
    maxima={k:max(row[k] for row in records) for k in list(records[0])[4:]}
    assert max(maxima.values())<1.e-6
    print('Every 4-way rank order preserved. Complete prompt digests validated for',n+640,'tensors.')
    print('Worst error among all 640 episodes',maxima)
    csvout(E/'checks.csv',records)
    report=dict(checked=n,baseline=640,maximum=maxima,angles=640*10)
    save(E/'checks.json',report)
    freeze(E/'checks.sha256',[Path(__file__),E/'checks.csv',E/'checks.json',M/'beans.sha256',ROOT/'proof/export.sha256'])


if __name__=='__main__':main()
