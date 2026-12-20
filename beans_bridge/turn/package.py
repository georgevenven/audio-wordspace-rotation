"""Pack both the basic replay and the arbitrary-word experiment without weight or audio files."""
from common import *
from tools import packet
import re


def build():
    for lock in ['proof/portable.sha256','turn/checks.sha256','orient/beans-scores.sha256','results/reuse.sha256']:
        check(ROOT/lock)
    members=['turn/'+s for s in ['checks.csv','checks.json','rescore.py','listen.py','test_frame.py','paired.json']]
    members+=['proof/'+s for s in ['format.json','questions.csv','outputs.csv','expected.json','roundoff.json','portable.py']]
    members+=['orient/'+s for s in ['rotate.py','beans.jsonl','beans-scores.json','beans-scored.csv','audit.json']]
    members+=['results/disjoint.npz','results/accessible.json','results/reuse.json','induction/codes.npz',
              'docs/orientation.md','docs/reuse.md']
    data=packet.collect(sorted(set(members+packet.DEMO)))
    data['README.md']=(ROOT/'turn/guide.md').read_bytes()
    data['proof/README.md']=(ROOT/'proof/portable.md').read_bytes().replace(b'replay.py',b'portable.py')
    # Check all counts in the overview against the independently regenerated values.
    scores=jread(ROOT/'turn/paired.json')['combined']
    counts=re.findall(r'\| (\d+) \| (\d+) \|',data['README.md'].decode())
    for k,(a,b) in zip(['random','subspace','rigid','broken','translated','cosine'],counts,strict=True):
        assert scores['accuracy']['right'][k]==int(a) and scores['agreement']['right'][k]==int(b)
    packet.save('rotate-and-listen',data)


if __name__=='__main__':build()
