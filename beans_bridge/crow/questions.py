"""Independent question construction for the four-way description experiment."""
from choices import *
from collections import Counter
NAME='crow-description'
ORDER=['text','duration','mel','decoder','render','neural','swapped']
SYSTEM="""Answer one bioacoustics multiple-choice question. Choose the best description of the foreground crow call. Treat measurements as approximate. Duration and dominant frequency are useful, and a single call may have two joined parts. Distinguish spacing of harmonics from the most energetic harmonic. Treat unsteady estimates, note boundaries and amplitude modulation as less certain. Quiet and loud are relative, since recording levels vary. The mark ? means unresolved. Use only the given alternatives. Reply with exactly the letter of the best answer."""
def job(question,evidence):
    q=question.replace('<Audio><AudioHere></Audio>','').strip()
    if evidence:
        q='Acoustic observations\n'+evidence+'\n\n'+q
    return task(q+'\nAnswer with one letter (A, B, C, or D).',system=SYSTEM)
def make(mode):
    source='neural' if mode=='swapped' else 'mel' if mode=='duration' else mode
    p=C/f'evidence_{source}.json'
    rows=jread(D/(NAME+'.json'));assert len(rows)==200
    ix=[r['id'] for r in rows]
    jobs={};deps=['crow/questions.py','docs/crow.md','data/crow-description.json']
    if mode!='text':
        deps+=[str(p.relative_to(ROOT)),'crow/evidence.py','bridge/song.py']
        if source in ('render','neural'):deps+=['bridge/invert.py']
        feats=jread(p)
    for i,row in enumerate(rows):
        obs=''
        if mode!='text':
            k=ix[(i+1)%len(ix)] if mode=='swapped' else ix[i]
            if mode=='swapped':assert k!=ix[i]
            f=feats[k]
            obs=f['text']
            if mode=='duration':obs=f"Estimated duration of one main call is {f['feature']['duration']} milliseconds."
        jobs[row['id']]=job(row['question'],obs)
    assert len(jobs)==200
    freeze_jobs(C/'runs'/mode,jobs,deps)
if __name__=='__main__':
    for k in sys.argv[1:] or ORDER:
        assert k in ORDER;make(k)
