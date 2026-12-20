"""Use exactly the original acoustic inputs for the post hoc response-length check."""
from common import *
from caption_run import freeze_captions

F=ROOT/'brief'
OLD=ROOT/'meaning/t1-caption'
INSTRUCTION=('Write one plain sentence of 6 to 12 words. Describe the most obvious audible pattern in the '
             'vocalization. Use everyday words. Leave out numbers, species names, behaviors and the measurement '
             'method. Give only the sentence.')


def make():
    check(OLD/'inputs.sha256')
    original=jread(OLD/'jobs.json')
    jobs={k:dict(prompt=job['prompt'],system=INSTRUCTION) for k,job in original.items()}
    assert len(jobs)==213 and all(set(v)=={'prompt','system'} for v in original.values())
    freeze_captions(F/'answers',jobs,['brief/prepare.py','brief/compare.py','docs/short.md','docs/captions.md',
            'results/caption-loader.sha256','bridge/caption_run.py','meaning/t1-caption/inputs.sha256'])


if __name__=='__main__':make()
