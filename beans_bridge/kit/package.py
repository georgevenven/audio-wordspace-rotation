"""Export just the tested NumPy adapter plus guide and example."""
from common import ROOT, check, freeze
from tools.packet import save, collect

here = ROOT / 'kit'
names = ['README.md', 'sound_keys.py', 'example.py', 'test_sound_keys.py', 'matches.json']
check(here / 'checks.sha256')
save('sound-keys', collect(names, here))
freeze(here / 'package.sha256', [here / n for n in names + ['checks.sha256', 'package.py']] +
       [ROOT / 'tools/packet.py', ROOT / 'release/sound-keys.zip'])
