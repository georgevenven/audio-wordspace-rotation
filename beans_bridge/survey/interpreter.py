"""Compile name and acoustic-tag translations in Glimmer, independent of test answers."""
from species import *
from choices import task,freeze_jobs,answers,soft
from download import MODEL
from functools import lru_cache

TAG_NAMES=jread(MODEL/'config.json')['id2label']
AUDIOSET=[TAG_NAMES[str(i)] for i in range(527)]
ESC=vocabulary('esc50')
BOOK=A/'translator'
PASS=['first','second']
SEMANTIC=['docs/survey.md','docs/transfer-names.md','survey/species.py','survey/registry.json',
          'survey/registry.py','survey/interpreter.py','survey/aliases.json','survey/download.py']
assert len(AUDIOSET)==len(set(AUDIOSET))==527
assert len(ESC)==50


def codes(q):
    assert len(q)<899
    return [str(101+i) for i in range(len(q))]


def order(key,mode,q):
    assert mode in PASS and len(set(q))==len(q)
    return sorted(q,key=lambda k:rank('translation/'+key+'/'+mode,k))


def choices_for(key,mode,q,instructions,targets,tail):
    sorted_names=order(key,mode,q)
    letters=codes(sorted_names)
    lines='\n'.join(f'{code} {name.replace("_"," ")}' for code,name in zip(letters,sorted_names))
    prompt=instructions+'\n\n'+lines+'\n\n'
    return {f'{key}/{mode}/{i}':task(prompt+tail+' '+value,letters,
            system='Choose the best match. Output only the corresponding three-digit number.')
            for i,value in enumerate(targets)}


def collect_tasks():
    jobs={}
    for level in LEVELS:
        q=vocabulary('unseen-'+level+'-cmn')
        targets=list(lineage(level).values())
        desc='Identify the animal from its biological classification. Find its English common name in this list. A few names use a regional name or another language.'
        for run in PASS:
            jobs.update(choices_for('names-'+level,run,q,desc,targets,'Which of these is the common name for'))
    options=[*ESC,'other_or_uninformative']
    text='Translate an audio event tag into the closest recognizable source of that sound. Use the most specific category justified by the tag. If unrelated to everything here or too generic to tell, select other or uninformative.'
    for key,items in [('ast',AUDIOSET),('perch',SOUNDS)]:
        tags=[n.replace('_',' ') for n in items]
        for run in PASS:
            jobs.update(choices_for(key,run,options,text,tags,'Audio event tag:'))
    return jobs


def mapping(raw,key,n,options):
    all_logits=[]
    for run in PASS:
        displayed=order(key,run,options)
        align=[displayed.index(q) for q in options]
        rows=[raw[f'{key}/{run}/{i}'] for i in range(n)]
        assert all(row['symbols']==codes(displayed) for row in rows)
        all_logits.append(np.array([r['logits'] for r in rows],float)[:,align])
    return np.stack(all_logits)


def read_maps():
    logits=answers(BOOK)
    maps={}
    for level in LEVELS:
        q=vocabulary('unseen-'+level+'-cmn')
        names=sci_names(level)
        z=mapping(logits,'names-'+level,len(names),q)
        ties=0
        for i,n in enumerate(names):
            ties+=int(q[z[:,i].mean(0).argmax()]==nearest_alias(n,level))
        maps[level]=dict(options=q,sources=names,logits=z.astype('f'))
        print('translation',level,len(names),'agree with external',ties,'order agreement',
              round(float(np.mean(z[0].argmax(1)==z[1].argmax(1))),3))
    for key,items in [('ast',AUDIOSET),('perch',SOUNDS)]:
        q=[*ESC,'other_or_uninformative']
        z=mapping(logits,key,len(items),q)
        maps[key]=dict(options=q,sources=items,logits=z.astype('f'))
        print(key,len(items),'mapped',sum(z.mean(0).argmax(1)<50),'order agreement',
              round(float(np.mean(z[0].argmax(1)==z[1].argmax(1))),3))
    return maps


def prepare():
    jobs=collect_tasks()
    assert len(jobs)==2*(200+101+36+527+198)
    save(A/'ast_names.json',AUDIOSET)
    freeze_jobs(BOOK,jobs,[*SEMANTIC,'survey/ast_names.json'])


if __name__=='__main__':
    prepare()
