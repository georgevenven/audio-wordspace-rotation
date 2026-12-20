"""Two routes for reading the same semantic classifier outputs on the ESC-50 questions."""
from interpreter import *
from table import *
from scipy.special import softmax
import re

DESC=A/'environment'
ACTS=['joint','audio','bio']
ESC_INDEX=[PI[q] for q in SOUNDS]
ESC_BIO=[INDEX[n].get('common',n).replace('_',' ') for n in P]


def sorted_rows(test):
    rows=releases(['esc50'],GENERAL,partial=test)
    if test:
        have={signal_id(r) for r in releases(['esc50'],CACHE,partial=True)}
        rows=[r for r in rows if signal_id(r) in have]
    for item in rows:
        options=item['prompt'].split(': ',1)[-1].split(', ')
        assert options==ESC
    ids=[signal_id(r) for r in rows]
    return rows,ids


def ordered(rows,ids,folder,fields):
    all_vectors={}
    for keys,data in batches(rows,folder,fields):
        for i,h in enumerate(keys):all_vectors[h]=[data[f][i] for f in fields]
    return [np.stack(v).astype(float) for v in zip(*(all_vectors[h] for h in ids))]


def evidence(test=False):
    rows,ids=sorted_rows(test)
    z,extra=ordered(rows,ids,GENERAL,['logits','repeat'])
    p,r=ordered(rows,ids,CACHE,['p_max','p_extra'])
    a=.55*z+.45*extra
    b=.5*(p+r)
    return rows,ids,z,a,b


def compact(names,z,k):
    ids=np.argsort(-z,kind='stable')[:k]
    return '; '.join(f'{names[i]} {z[i]-z[ids[0]]:.1f}' for i in ids)


def questions(test):
    jobs={}
    _,ids,_,audio,bio=evidence(test)
    unique={}
    for i,h in enumerate(ids):
        unique[h]=dict(audio='AudioSet: '+compact(AUDIOSET,audio[i],10),
                    bio='Perch: '+compact(ESC_BIO,bio[i],10))
    for mode in PASS:
        choices=order('environment',mode,ESC)
        menu='\n'.join(f'{code} {text.replace("_"," ")}' for code,text in zip(codes(choices),choices))
        intro=('Identify the main event in a short sound recording. Choose one of these answers.\n\n'+menu+
               '\n\nIndependent audio classifiers report their strongest tags with score differences from the best. '
               'Zero is strongest. Generic sound tags, recording noise and animal species matches can be misleading. '
               'Use the whole pattern, including possible confusions with very similar sounds.\n')
        def ask(lines):
            return task(intro+lines,codes(choices),system='Reply with only the three-digit code of the best answer.')
        jobs[mode+'/prior']=ask('No evidence available.')
        for source in ACTS:
            for h,cues in unique.items():
                lines='\n'.join(cues.values()) if source=='joint' else cues[source]
                jobs[mode+'/'+source+'/'+h]=ask(lines)
    print(len(ids),'questions',len(unique),'unique',len(jobs),'jobs')
    if not test:
        freeze_jobs(DESC,jobs,[*SEMANTIC,'docs/survey-options.md','survey/release.sha256',
             'survey/features.sha256','survey/environment.py','survey/ast_names.json'])


def lexical(names):
    clean=lambda tag:set(re.findall('[a-z]+',tag.lower()))-{'and','the','a','or','of'}
    v=np.zeros((len(names),len(ESC)))
    for i,text in enumerate(names):
        src=clean(text)
        for j,dest in enumerate(ESC):
            tgt=clean(dest)
            v[i,j]=len(src&tgt)/max(1,len(src|tgt))
    return v


def normalize_mass(x):
    # Uniform smoothing matters if every detected tag maps to "other".
    p=np.maximum(x,0.)+.00006
    return p/p.sum(-1,keepdims=True)


def assignment(z,mapper,temperature=1.):
    return normalize_mass(softmax(z/temperature,axis=1)@mapper)


def combine(a,b):
    return normalize_mass(.77*a+.23*b)


def read(logits,ids,source):
    z=[]
    for run in PASS:
        options=order('environment',run,ESC)
        idx=[options.index(n) for n in ESC]
        names=[run+'/prior']*len(ids) if source=='prior' else [run+'/'+source+'/'+h for h in ids]
        z.append(np.asarray([logits[q]['logits'] for q in names])[:,idx])
    return softmax(np.mean(z,axis=0),axis=1)


def predict(maps):
    rows,ids,z,x,p=evidence(False)
    y=p[:,ESC_INDEX]
    assert len(rows)==400
    rng=np.random.default_rng(713)
    def matrix(tag):
        result=maps[tag]
        assert result['options']==[*ESC,'other_or_uninformative']
        return softmax(result['logits'].mean(0).astype(float),axis=1)[:,:-1]
    a=matrix('ast');b=matrix('perch')
    xa=assignment(x,a,.85);yb=assignment(y,b,1.)
    aligned=combine(xa,yb)
    jobs=answers(DESC)
    lm={k:read(jobs,ids,k) for k in ACTS+['prior']}
    estimates=dict(compiled=aligned,compiled_ast=xa,compiled_perch=yb,compiled_native=assignment(z,a,.85),
        compiled_scrambled=combine(assignment(x,rng.permutation(a),.85),assignment(y,rng.permutation(b))),
        lexical=combine(assignment(x,lexical(AUDIOSET),.85),assignment(y,lexical(SOUNDS))),
        blended=normalize_mass(np.sqrt(aligned*lm['joint'])),**lm)
    pred={}
    for i,r in enumerate(rows):
        choice={m:ESC[int(v[i].argmax())] for m,v in estimates.items()}
        choice['open_ast']=AUDIOSET[int(z[i].argmax())]
        choice['open_perch']=ESC_BIO[int(p[i].argmax())]
        pred[r['key']]=choice
    return pred


if __name__=='__main__':
    questions('test' in sys.argv)
