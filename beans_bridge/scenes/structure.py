"""Blind numeric, structured and structural-caption prompts for one recording at a time."""
from temporal import *
LAYOUT=S/'structure'
COUNT='t3-species-count-oe'
PER='t3-vocalization-count-per-species-oe'
BAND='t3-frequency-range-description'
ORDERED='t3-ordered-species-summary'
LIST='t3-species-listing-open-list'
STRUCT='t3-structural-captioning'
PLAIN=[COUNT,TOTAL]
TABLE=[PER,BAND,ORDERED,LIST]
THRESHOLDS={'rule':-.52,'strict':.65,'loose':-1.32}
BASESYS=("A bird recording was processed by two frozen wildlife recognizers and a time-frequency localizer. "
         "An evidence value of 75 to 100 is strong, about 40 to 75 plausible, and below 25 weak. "
         "Some calls are missed, while two names may be alternate guesses for the same sound. "
         "Estimated intervals are in seconds. Short notes can be part of a longer call. "
         "Reason about the likely number of real vocalizing species, avoiding double counting. ")
def entries(scene):
    names=scene['open']
    return [(n,scene['measure'][n]) for n in names]
def limits(d):
    lo,a,m,b,hi,mode=d['freq']
    return max(80,round(.86*lo/10)*10),min(11800,round(1.13*hi/10)*10)
def phrases(d):return len(d['events'])
def describe(scene):
    lines=[f"Recording, {scene['seconds']:.2f} s. Candidate species in decreasing strength."]
    for name,x in entries(scene):
        low,high=limits(x)
        ev=', '.join(f'{e[0]:g}–{e[1]:g}' for e in x['events'][:6])
        lines.append(f"{name} | evidence {detect(x['score'][0])}, {phrases(x)} phrases ({x['pulses']} notes), {low}–{high} Hz | {ev}")
    return '\n'.join(lines)
def render(t,pairs):
    pairs=sorted(pairs,key=lambda v:v[1]['onset'])
    if t==COUNT:return str(len(pairs))
    if t==TOTAL:return str(sum(phrases(x) for _,x in pairs))
    if not pairs:
        return 'None' if t!=STRUCT else 'No clear vocalizations are audible.'
    names=[n for n,x in pairs]
    if t==LIST:return ', '.join(names)
    if t==PER:return '; '.join(f'{n}: {phrases(x)}' for n,x in pairs)
    if t==BAND:return ', '.join(f'{n}: {limits(x)[0]}-{limits(x)[1]} Hz' for n,x in pairs)
    if t==ORDERED:
        return '; '.join(f"{n}: {phrases(x)} call{'s' if phrases(x)>1 else ''}, {limits(x)[0]}–{limits(x)[1]} Hz" for n,x in pairs)
    assert t==STRUCT
    total=sum(phrases(x) for _,x in pairs)
    sound=('one vocalization' if total==1 else f'{total} vocalizations')
    return f"There {'is' if total==1 else 'are'} {sound} from {', '.join(names)}. "+' '.join(
        f"{n} calls {phrases(x)} time{'s' if phrases(x)>1 else ''} starting at {x['onset']:g} seconds." for n,x in pairs)
def predicted(pairs,cut):
    return [(n,d) for n,d in pairs if d['score'][0]>cut]
def table_options(r,scene):
    t=r['task']
    all_pairs=entries(scene)
    q=task(describe(scene)+'\n\n'+text_of(r)+'\n\nFirst choose how many of the leading species to retain for this answer. Reply only with an integer 0 to 7.',
           '01234567',BASESYS+"You are selecting which species have enough independent evidence to include in a short field report.")
    return q,[render(t,all_pairs[:i]) for i in range(8)]
def generate():
    LAYOUT.mkdir(exist_ok=True)
    flights=jread(S/'flight.json')
    answers={};counts={};captions={};select={}
    for t in PLAIN+TABLE+[STRUCT]:
        for r in rows(t):
            k=r['id'];f=stem(r)
            if t==TOTAL and 'flight' in text_of(r).lower():
                counts[k],answers[k]=night(r,flights[f])
                continue
            scene=observation(f)
            values=entries(scene)
            answers[k]={key:render(t,predicted(values,cut)) for key,cut in THRESHOLDS.items()}
            obs=describe(scene)+'\n\n'+text_of(r)
            if t==STRUCT:
                captions[k]=dict(prompt=obs,system=BASESYS+"Write a concise natural caption about when and how the sounds occur. Mention likely species and their calls when clear. Give no confidence values, instrumentation or caveats. Use one or two sentences.")
            elif t in TABLE:
                select[k],answers[k]['choices']=table_options(r,scene)
            else:
                instruction="Count distinct species, not calls." if t==COUNT else "Count distinct vocalizations across all species. A bird may give multiple calls."
                counts[k]=task(obs,[str(i) for i in range(61)],BASESYS+instruction+' Return a single integer.')
    assert len(answers)==sum(map(len,[counts,select,captions]))
    save(LAYOUT/'blind.json',answers,True)
    extras=['scenes/'+n+'.py' for n in ['structure','catalog','temporal','challenges','localize','flight']]
    extras+=['docs/scenes.md','docs/temporal.md','scenes/catalog.json','scenes/flight.json','scenes/structure/blind.json']
    extras+=['data/'+t+'.json' for t in PLAIN+TABLE+[STRUCT]]
    freeze_jobs(LAYOUT/'numbers',counts,extras)
    freeze_jobs(LAYOUT/'list',select,extras)
    from narrator import freeze_captions
    freeze_captions(LAYOUT/'captions',captions,extras)
if __name__=='__main__':generate()
