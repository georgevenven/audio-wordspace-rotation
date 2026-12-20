"""Create an offline proof package without model weights."""
import sys
from common import ROOT,check,freeze

sys.path.insert(0,str(ROOT/'tools'))
from packet import save,collect


def main():
    folder=ROOT/'limits'
    check(folder/'extension.sha256')
    paths = ['limits/'+s for s in ('check.py','stronger.py','README.md','pairs.json','bounds.json',
                                  'robust-pairs.json','robust-bounds.json')]
    paths += ['question/outputs.jsonl','question/paired.csv','question/scores.json','proof/questions.csv',
              'question/exchange.json','question/variation.json','docs/exchange.md']
    data = collect(paths)
    data['README.md'] = ('# Can fixed letter preferences explain the rotation result?\n\n'
                         '[Read the argument and see one pair](limits/README.md). From this directory, '
                         'verify the stored data and every contradiction using Python 3.11 or newer.\n\n'
                         '    python -I -B limits/stronger.py\n').encode()
    name = 'check-the-rotation'
    save(name,data)
    freeze(folder/'package.sha256',[folder/'extension.sha256',folder/'package.py',folder/'README.md',
            ROOT/'release'/f'{name}.zip',ROOT/'tools/packet.py',ROOT/'question/variation.sha256'])


if __name__=='__main__':
    main()
