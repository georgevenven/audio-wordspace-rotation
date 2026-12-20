"""First pass on semantic tasks and the order ablation on acoustic description."""
from observe import *
from choices import freeze_jobs,task
from narrator import freeze_captions
sys.path.insert(0,str(OFFICIAL))
from beans_next.post_process.answers import question_options
ARMS=['full','acoustic','names']
MODES=['notes','summary','shuffle','single','mismatch']
GUIDE=("Answer a question about audible animal behavior. Use the measurements provided. The detections can include unrelated background sounds. "
       "Species hypotheses are approximate. Repeated letters within one record suggest similar timbres. Pitch numbers are spectral peaks.")
CALL_GUIDE=(" Decide if the specified call type is audible. Consider the typical repertoire, tempo, repetitions and modulation. "
    "An alarm can be sharp, harsh or rapidly repeated. Begging may include repeated insistent, high or raspy cries. "
    "Short contact notes associated with flying can be faint. A complex repeated phrase can be a song. "
    "Prefer the specific type supported by the evidence. Do not infer every call type from an animal's presence. Return Yes or No.")
DESCRIBE=("Match the foreground sound to one of the descriptions. Local letters label recurring timbres. "
    "Frequency numbers are noisy peak estimates, not necessarily the fundamental. Consider rhythm, texture and motion in pitch. "
    "Respond with just the option letter.")
def notes(x,mode='notes'):
    if mode=='summary':return x['summary']
    p=x['phrase']
    if mode=='shuffle':p=[p[i] for i in sorted(range(len(p)),key=lambda i:rank('scramble',i))]
    return x['summary']+'\nStrong events in order, with timbre, duration and peak at start, middle, end.\n'+' | '.join(p)
def clean(r):return r['question'].replace('<Audio><AudioHere></Audio>','').strip()
def deps(subset):
    return ['meaning/'+subset+'.json','docs/meaning.md','docs/offsets.md','bridge/notation.py','bridge/offsets.py',
        'meaning/observe.py','meaning/prepare.py','instruments/offset_recovery.json','results/notation.json','sources/bn_labels.txt']
def primary(k,extra,base,prefer):
    return extra[k]['aligned'] if prefer else base[k]
def exercise(subset):
    extra=jread(M/(subset+'.json'))
    base=jread(ROOT/'results/notation.json')
    prefer=better()
    if subset=='core':
        rows=records(DESC)
        for mode in MODES:
            jobs={}
            for j,r in enumerate(rows):
                f=stem(rows[(j+1)%len(rows)]) if mode=='mismatch' else stem(r)
                sound=primary(f,extra,base,prefer and mode!='single')
                prompt=notes(sound,mode)+'\n\n'+clean(r)
                jobs[r['id']]=task(prompt,'abcd',DESCRIBE)
            freeze_jobs(M/'general'/mode,jobs,deps(subset)+['data/'+DESC+'.json'])
    else:
        for arm in ARMS:
            jobs={}
            for t in CALLS:
                for r in records(t):
                    f=stem(r)
                    line=[]
                    if arm!='names':line.append(notes(primary(f,extra,base,prefer)))
                    if arm!='acoustic':line.append(extra[f]['species'])
                    line.append(clean(r))
                    content='\n'.join(line)
                    if t==CALLS[-1]:
                        for j,name in enumerate(CATS):
                            request='\nFor this decision consider only "'+name+'".'
                            if name=='call':request+=' This means a call without a more specific type.'
                            jobs[r['id']+'|'+str(j)]=task(content+request+' Is this label present?', ['Yes','No'],GUIDE+CALL_GUIDE)
                    else:jobs[r['id']]=task(content,['Yes','No'],GUIDE+CALL_GUIDE)
            assert len(jobs)==8560
            freeze_jobs(M/'calls'/arm,jobs,deps(subset)+['data/'+t+'.json' for t in CALLS])
        jobs={}
        for r in records(BEHAV):
            f=stem(r)
            prompt=notes(primary(f,extra,base,prefer))+'\n'+extra[f]['species']+'\n'+clean(r)
            jobs[r['id']]=task(prompt,list(question_options(r)),GUIDE+' Choose one option. Reply with just its letter.')
        freeze_jobs(M/'behavior',jobs,deps(subset)+['data/'+BEHAV+'.json'])
    cap=T1CAP if subset=='core' else T2CAP
    jobs={};blind={}
    for r in records(cap):
        f=stem(r)
        info=primary(f,extra,base,prefer)
        context=notes(info)
        if cap==T1CAP:
            instruction=("Write a short acoustic field description in one natural sentence. Describe perceived sound, pitch, rhythm, texture and changes. "
              "Peaks and measurements are approximate. Do not name a species or a behavior. No explanation or description of the measurement method.")
            blind[r['id']]=info['summary']
        else:
            context+='\n'+extra[f]['species']
            instruction=("You are transcribing a naturalist's field observations. Mention the most likely foreground animal by its common name, "
                "the likely call type or behavior and how it sounds. Add audible background details only if well supported. "
                "The species guesses are approximate. Use one short sentence without confidence or apparatus descriptions.")
            blind[r['id']]=extra[f]['species']+' '+info['summary']
        jobs[r['id']]=dict(prompt=context+'\n'+clean(r),system=instruction)
    path=M/cap
    save(path/'raw.json',blind,True)
    freeze_captions(path,jobs,deps(subset)+['data/'+cap+'.json','meaning/'+cap+'/raw.json'])
if __name__=='__main__':exercise(sys.argv[1])
