"""Explicit method choices with published specialist values from Tables 3 through 6."""
from common import *
R=ROOT/'results'
INPUT=jread(R/'input_audit.json')['tasks']
REFERENCES=[]
def add(tier,task,name,metric,n,target,initial,language,control):
    assert task in INPUT and task not in [q['task'] for q in REFERENCES]
    assert (target is not None)==INPUT[task]['headline']
    digits=3 if tier==4 or metric in ('accuracy','macro_f1','band_iou') else 0 if metric=='Hz' else 1 if metric in ('dB','cider_x100') else 2
    group='comparison' if target is not None else 'standalone' if task in ['zebra-4way','zebra-description','t3-species-listing-open-list'] else 'additional'
    REFERENCES.append(dict(tier=tier,task=task,name=name,metric=metric,n=INPUT[task]['n'],table_n=n,target=target,
        decimals=digits,lower=metric in ['Hz','dB','count_mae','mae'],group=group,
        initial=initial,language=language,control=control))
def setup():
    add(1,'t1-caption','Acoustic caption','cider_x100',213,2.8,'meaning.glimmer','meaning.glimmer','meaning.raw')
    add(1,'t1-description-mcq','General description','accuracy',290,.979,'transfer.neural','meaning.notes','transfer.direct')
    add(1,'crow-description','Crow description','accuracy',200,.275,'crow.neural','crow.neural','crow.mel')
    add(1,'t1-snr-mcq','Signal-to-noise category','accuracy',607,.608,'snr.weighted','snr.lm_meter','snr.weighted')
    add(1,'t1-snr-regression','Signal-to-noise estimate','dB',397,10.4,'snr.weighted','snr.weighted','snr.weighted')
    for split,n,x in [('seen',2086,253),('heldout',571,125)]:
        add(1,'f0-mean-'+split+'-taxa','Mean pitch, '+('seen' if split=='seen' else 'held out'),'Hz',n,x,'pitch.tracked','pitch.glimmer','pitch.native')
    add(1,'zebra-description','Zebra description','accuracy',40,None,'transfer.neural','transfer.neural','transfer.direct')
    for t,n,x in zip(LABELS,[2000,1856,448,636],[.915,.964,.879,.934]):
        add(2,t,t.split('-')[0].capitalize()+' presence','accuracy',n,x,'presence.native','catalog.soft','presence.tta')
    for animal,n,target in [('alarm',974,.699),('flight',2000,.822),('begging',586,.746)]:
        add(2,animal+'-call-presence',animal.title()+' call','accuracy',n,target,'meaning.full','meaning.full','meaning.names')
    add(2,'call-type-fixed-vocab','Call vocabulary','macro_f1',1000,.590,'meaning.full','meaning.full','meaning.names')
    add(2,'t2-behavior','Behavior','accuracy',1169,.871,'transfer.neural','meaning.notes_names','transfer.direct')
    add(2,'t2-captioning','Biological caption','cider_x100',3000,1.2,'meaning.glimmer','meaning.glimmer','meaning.raw')
    scene=[
        ('species-count-oe','Species count','mae',1000,1.78),
        ('vocalization-count-total-oe','Total calls','mae',993,3.81),
        ('vocalization-count-per-species-oe','Calls per species','count_mae',866,1.72),
        ('vocalization-referring-mcq','Temporal reference','accuracy',893,.480),
        ('vocalization-cooccurrence-binary','Overlap','accuracy',883,.617),
        ('frequency-range-description','Frequency bands','band_iou',855,.113),
        ('ordered-species-summary','Ordered summary','cider_x100',1000,5.0),
        ('structural-captioning','Scene caption','cider_x100',1000,1.6)]
    for suffix,ns,vs in [('oe',[942,868,803,829,844],[.419,.370,.320,.332,.387]),
                         ('mcq',[832,782,594,863,873],[.472,.618,.581,.486,.511])]:
        for a,label,n,x in zip(ATTRS,['Order','Highest','Lowest','Longest','Most calls'],ns,vs):
            scene.append(('species-by-'+a+'-'+suffix,label+(' · choice' if suffix=='mcq' else ' · open'),'accuracy',n,x))
    scene.extend([('species-listing-open-list','Open species list','f1',None,None),
        ('vocalization-count-total-mcq','Flight count choice','accuracy',None,None),
        ('vocalization-presence-binary','Flight presence','accuracy',None,None)])
    for t,name,metric,n,x in scene:
        add(3,'t3-'+t,name,metric,n,x,'scenes.glimmer','scenes.glimmer','scenes.rule')
    for k,x in [('gibbon',.243),('otter',.645),('dcase',.452),('crow',.715),('unseen',.650),('zebra',None)]:
        t=T4.get(k,'zebra-4way');name={'gibbon':'Gibbons','otter':'Giant otters','dcase':'DCASE','crow':'Crows','unseen':'Unseen species','zebra':'Zebras'}[k]
        add(4,t,name,'macro_f1' if k in ('gibbon','dcase') else 'accuracy',200 if x else 40,x,
            'tier4.soft' if x else 'sequence.soft','sequence.soft','sequence.scale')
    assert set(q['task'] for q in REFERENCES)==set(INPUT)
    assert Counter(q['group'] for q in REFERENCES)=={'comparison':40,'standalone':3,'additional':2}
    path=R/'protocol.json'
    if path.exists():assert jread(path)==REFERENCES
    else:save(path,REFERENCES)
    freeze(R/'protocol.sha256',[R/'input_audit.sha256',ROOT/'docs/comparison.md',Path(__file__),path,ROOT/'sources/beans.txt'])
    print(len(REFERENCES),'tasks',sum(x['n'] for x in REFERENCES),'rows')
    print('Table 9 count differences',[(q['task'],q['n'],q['table_n']) for q in REFERENCES if q['target'] and q['n']!=q['table_n']])
if __name__=='__main__':setup()

