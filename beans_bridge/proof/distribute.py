"""Package the verified portable entry point and retain the original archived result."""
from tools import packet
from common import ROOT,freeze,check

P=ROOT/'proof'
check(P/'replay.sha256')
check(P/'export.sha256')
files=packet.collect(['proof/questions.csv','proof/outputs.csv','proof/format.json','proof/roundoff.json',
    'proof/expected.json','induction/codes.npz','results/accessible.json','results/reuse.json',
    'docs/induction.md','docs/span.md','docs/reuse.md'])
files['proof/README.md']=(P/'portable.md').read_bytes()
files['proof/replay.py']=(P/'portable.py').read_bytes()
files['README.md']=b'# Five-vector replay\n\nRun \x60python proof/replay.py\x60. Read [the full guide](proof/README.md) for assumptions and limitations.\n'
packet.save('five-vector-replay',files)
freeze(P/'portable.sha256',[P/n for n in ['witness.py','portable.md','numerical.py','portable.py','roundoff.json',
      'replay.sha256','distribute.py']]+[ROOT/'release/five-vector-replay.zip'])
