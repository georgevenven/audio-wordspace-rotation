"""Create nested, anonymous prompts by dropping columns from the previously locked template."""
from pathlib import Path
import hashlib
import json
import os
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'beans_probes'
VENDOR = ROOT.parent / 'latent_trace/vendor'
sys.path.insert(0, str(VENDOR))
os.environ['TIKTOKEN_CACHE_DIR'] = str(VENDOR / 'cache')
import tiktoken

OLD_CALLS = {'perch_all':'p37', 'song_all':'f62', 'direct':'x75'}
INPUTS = {'u43':'perch_f', 'h76':'song_t', 'q21':'mel_f', 'a57':'perch_ft',
          'd83':'song_f', 'w35':'perch_t', 'c64':'song_ft', 'z92':'mel_t'}
KEYS = 'BJEPLMNX'
COLUMNS = {'t':'BJE', 'f':'LMNX', 'ft':'BJELMNX', 'all':KEYS}
TASKS = ['bird-presence', 'amphibian-presence', 'insect-presence', 'mammal-presence']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def store(name, obj):
    (ROOT / name).write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')

def reduce_prompt(template, values, letters):
    idx=0
    lines=[]
    for s in template.splitlines():
        if re.match(r'^[BJEPLMNX] ',s):
            if s[0] in letters:
                lines.append(s)
        elif re.match(r'^[0-9]+  ',s):
            order,rest=s.split('  ',1)
            assert int(order)==idx%10+1
            assert ''.join(v[0] for v in rest.split())==KEYS
            row=dict(zip(KEYS,values[idx],strict=True))
            lines.append(order+'  '+' '.join(k+str(row[k]) for k in letters))
            idx+=1
        else:
            lines.append(s)
    assert idx==480
    return '\n'.join(lines)+'\n'

def main():
    hashes={}
    for name in ['locked.sha256','responses.sha256','blind.sha256','findings.sha256']:
        for line in (OLD / name).read_text().splitlines():
            h,f=line.split('  ',1)
            assert digest(OLD/f)==h, f
            hashes[f]=h
    paths=['manifest.json','reference.json','facts.json','batches.py','protocol.md',
           'state/perch.npz','state/song.npz','state/mel.npz','audit.json','scored.csv']
    oldaudit=json.loads((OLD/'audit.json').read_text())
    for name,tag in OLD_CALLS.items():
        for folder,suffix in [('inputs','prompt'),('responses','reply')]:
            rel=f'{folder}/{tag}.txt'
            paths.append(rel)
            (ROOT/f'previous/{name}_{suffix}.txt').write_bytes((OLD/rel).read_bytes())
    store('previous/audit.json',{k:oldaudit[v] for k,v in OLD_CALLS.items()})
    store('previous/origin.json',{k:hashes[k] for k in paths})
    (ROOT/'previous/protocol.md').write_bytes((OLD/'protocol.md').read_bytes())
    manifest=json.loads((OLD/'manifest.json').read_text())
    facts=json.loads((OLD/'facts.json').read_text())
    assert len(manifest)==480 and len(facts)==len({r['digest'] for r in facts})==608
    assert all(not r['silent'] for r in facts)
    assert all(r['task']==TASKS[i//120] and r['path']==facts[i]['path'] for i,r in enumerate(manifest))
    table=[dict(**r,dominant_hz=f['direct'][1],direct=f['direct']) for r,f in zip(manifest,facts[:480])]
    template=(OLD/'inputs/p37.txt').read_text()
    for enc in ['perch','song','mel']:
        with np.load(OLD/'state'/f'{enc}.npz') as z:
            raw=z['raw_change']
            assert raw.shape==(608,8)
            ref=raw[480:]
            bins=np.minimum(9,(np.sum(raw[:480,None,:]>=ref[None,:,:],1)*10)//128)
            assert np.array_equal(bins,z['B'])
        for r,v in zip(table,bins,strict=True):
            r[enc]=''.join(map(str,v))
        if enc!='mel':
            parsed=reduce_prompt(template,bins,KEYS)
            assert parsed==(ROOT/f'previous/{enc}_all_prompt.txt').read_text()
        np.save(ROOT/f'previous/{enc}_distances.npy',raw,allow_pickle=False)
    store('evidence.json',table)
    tokenizer=tiktoken.get_encoding('o200k_base')
    batches={}
    for tag,method in INPUTS.items():
        enc,arm=method.split('_')
        letters=COLUMNS[arm]
        prompt=reduce_prompt(template,[v[enc] for v in table],letters)
        assert not re.search(r'beans|perch|songmae|log.mel|[.]wav|inaturalist',prompt,re.I)
        if enc!='mel':
            ref=(ROOT/f'previous/{enc}_all_prompt.txt').read_text().splitlines()
            expected=[]
            for s in ref:
                if re.match('^[A-Z] ',s) and s[0] in KEYS and s[0] not in letters:
                    continue
                if re.match('^[0-9]+  ',s):
                    k,vals=s.split('  ',1)
                    s=k+'  '+' '.join(v for v in vals.split() if v[0] in letters)
                expected.append(s)
            assert prompt.splitlines()==expected
        (ROOT/f'inputs/{tag}.txt').write_text(prompt)
        batches[tag]=dict(method=method,letters=letters,chars=len(prompt),tokens=len(tokenizer.encode_ordinary(prompt)))
    store('batches.json',batches)
    print('prompts',len(batches),'estimated input tokens',sum(v['tokens'] for v in batches.values()))
    print('retained prior comparisons',list(OLD_CALLS.keys()))
    print('prompt mapping',[(k,v['method'],v['tokens']) for k,v in batches.items()])

if __name__=='__main__':
    main()
