"""A small independent replay for the acoustic message experiment."""
import sys
from common import ROOT,check,freeze

sys.path.insert(0,str(ROOT/'tools'))
from packet import collect,save


def main():
    home = ROOT/'taxa'
    check(home/'boundary.sha256')
    paths = ['taxa/'+f for f in ('REPORT.md','GUIDE.md','responses.jsonl','artificial.jsonl','replay.py',
             'tags.npy','probabilities.json','boundary.npz','choice.json','individual.csv','changes.csv',
             'scores.json','offset.json','ensemble.json','ensemble.csv')]
    paths += ['catalog/dictionary/answers.jsonl','catalog/names.json','sparse/episodes.csv','sparse/posterior.npz',
              'sparse/REPORT.md','docs/presence-offset.md','docs/message.md','docs/sparse-names.md',
              'results/SCORECARD.md','question/REPORT.md']
    archive = 'check-presence'
    data = collect(paths)
    data['README.md'] = ('# Audio tags in a language model\n\n'
        '[Check the predictions](taxa/GUIDE.md) or [read the results](taxa/REPORT.md). '
        'This archive contains the files needed by the check. Some background reports link to '
        'additional experiments in the separate full research record.\n').encode()
    save(archive,data)
    freeze(home/'package.sha256',[home/'boundary.sha256',home/'package.py',ROOT/'release'/f'{archive}.zip',
           home/'REPORT.md',home/'GUIDE.md',ROOT/'tools/packet.py'])


if __name__=='__main__':
    main()
