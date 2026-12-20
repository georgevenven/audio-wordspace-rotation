"""Add the natural-question readout to the independently verified rotation package."""
from common import ROOT, check, jread
from tools import packet
import hashlib
import zipfile
import re


def build():
    for k in ['speak/scores.sha256','free/scores.sha256','turn/checks.sha256']:
        check(ROOT/k)
    base=ROOT/'release/rotate-and-listen.zip'
    with zipfile.ZipFile(base) as z:
        prior={p.split('/',1)[1]:z.read(p) for p in z.namelist()}
    for line in prior.pop('SHA256SUMS.txt').decode().splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256(prior[name]).hexdigest()==h
    prior['ROTATION.md']=prior.pop('README.md')
    more=packet.collect(['talk/ask.py','talk/check.py','letters/templates.py','speak/layouts.json',
        'speak/outputs.jsonl','speak/scores.json','speak/paired.csv','speak/selection.json',
        'speak/pilot.jsonl','free/out.jsonl','free/scores.json','free/scored.csv',
        'docs/unrestricted.md','docs/free-choice.md'])
    assert not set(more).intersection(prior)
    guide=(ROOT/'talk/guide.md').read_text()
    data=jread(ROOT/'speak/scores.json')['groups']['paper']['metrics']
    rows=re.findall(r'\| (\d+) \| (\d+) \| ([—0-9]+) \|',guide)
    for k,(valid,correct,finished) in zip(['original','shuffled','specific','both','pattern','user'],rows,strict=True):
        assert data[k+'_valid']['total']==int(valid)
        assert data[k+'_correct']['total']==int(correct)
        if finished!='—':
            assert data[k+'_finished_correct']['total']==int(finished)
    packet.save('ask-five-sounds',dict(**prior,**more,**{'README.md':guide.encode()}))


if __name__=='__main__':
    build()
