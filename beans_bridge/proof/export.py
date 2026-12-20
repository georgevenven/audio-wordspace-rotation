"""Join the individual Glimmer readouts to their released prompts and rebuild their full input tensors."""
from common import ROOT,D,T4,check,jread,save,freeze,H,hashfile
import csv
import json
from pathlib import Path
import sys
import numpy as np
from metrics import reference,letters,csvout
from vectors import gguf,MODEL,SHA
from token_check import Vocabulary
from demo.raw_lookup import prepare,slots,MODES,LETTERS,BASE_NORM,digest
from carrier import make_prompt
from span.geometry import change

STORE=ROOT/'proof'
GROUPS={k:T4[k] for k in ('crow','otter','unseen')}|dict(zebra='zebra-4way')
LOCKS=[ROOT/'induction/predictions.sha256',ROOT/'span/beans.sha256',ROOT/'induction/codes.sha256',
       ROOT/'results/accessible.sha256',ROOT/'results/environment.sha256']


def scaffold():
    raw,choices=make_prompt('copy',1)
    with Vocabulary() as v:
        tokens=v.toks(raw)
        pos=np.flatnonzero(tokens==v.token(' @'))
        assert len(pos)==5
        outputs=[v.token(letter) for letter in choices]
    table=gguf.GGUFReader(str(ROOT/'models'/MODEL))
    tensor=next(t for t in table.tensors if t.name=='token_embd.weight')
    h=gguf.dequantize(tensor.data[tokens],tensor.tensor_type)
    assert h.shape==(len(tokens),6656)
    header=dict(prompt=raw,prompt_sha=H(raw),token_ids=tokens.tolist(),sound_positions=pos.tolist(),
         answers=choices,answer_tokens=outputs,gain=5.,median_norm=BASE_NORM,model=MODEL,model_sha=SHA,
         original=[dict(file=str(p.relative_to(ROOT)),sha256=hashfile(p)) for p in
                   [ROOT/'induction/predictions.jsonl',ROOT/'span/beans.jsonl',ROOT/'induction/codes.npz']])
    return header,h,pos


def original():
    records={}
    for file in ['induction/predictions.jsonl','span/beans.jsonl']:
        for r in map(json.loads,(ROOT/file).read_text().splitlines()):
            group,k,*parts=r['key']
            condition,arm=parts if len(parts)==2 else ('span',parts[0])
            if arm in ['quarter','broken','residual'] and condition=='span':
                condition=arm
            elif arm not in ['s100','s101','s102']:
                continue
            key=(group,k,condition,r['seed'])
            assert key not in records
            records[key]=r
    assert len(records)==12*640
    return records


def bind(x,condition,seed):
    base=condition if condition in MODES else 'span'
    a=prepare(x,base)
    if condition in ['quarter','residual']:
        a=change(prepare(x,'centered'),condition)
    s=slots(a,seed)
    if condition=='broken':
        s[-1]=slots(a,seed+5000)[-1]
    return a,s


def main():
    for file in LOCKS:check(file)
    header,h,pos=scaffold()
    print('Scaffold checked, positions',pos)
    with np.load(ROOT/'induction/codes.npz') as data:
        codes=dict(zip(data['sources'],data['codes'],strict=True))
    episode_rows=[]
    ledger=[]
    readings=original()
    for group,task in GROUPS.items():
        rows=jread(D/(task+'.json'))
        gold=letters(rows,reference(rows))
        for row,truth in zip(rows,gold,strict=True):
            item=row['id']
            names=[Path(p).stem for p in row['paths']]
            x=np.stack([codes[k] for k in names])
            episode_rows.append(dict(group=group,item=item,truth=truth,**dict(zip('ABCDQ',names,strict=True))))
            for mode in (*MODES,'quarter','broken','residual'):
                for seed in range(100,103 if mode in MODES else 101):
                    rec=readings.pop((group,item,mode,seed))
                    a,s=bind(x,mode,seed)
                    h[pos]=s
                    assert rec['signal_sha']==digest(a),(item,mode,seed,'acoustic')
                    assert rec['vector_sha']==digest(h),(item,mode,seed,'prompt')
                    assert rec['input_sha']==header['prompt_sha'] and rec['tokens']==len(h)
                    assert rec['symbols']==list(LETTERS) and rec['top']==LETTERS[np.argmax(rec['logits'])]
                    ledger.append(dict(item=item,mode=mode,seed=seed,signal_hash=digest(a),slot_hash=digest(s),
                          full_hash=digest(h),logmass=rec['logmass'],**dict(zip('ABCD',rec['logits'],strict=True))))
        print(group,len(rows),'episodes and',12*len(rows),'full tensors checked')
    assert not readings
    save(STORE/'format.json',header)
    csvout(STORE/'questions.csv',episode_rows)
    csvout(STORE/'outputs.csv',ledger)
    freeze(STORE/'export.sha256',[STORE/n for n in ['format.json','questions.csv','outputs.csv','export.py']]+LOCKS+
           [ROOT/'demo/raw_lookup.py',ROOT/'span/geometry.py',ROOT/'bridge/token_check.py',ROOT/'metrics.py'])


if __name__=='__main__':
    main()
