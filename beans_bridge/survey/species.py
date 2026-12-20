"""Lookup dictionaries built without recording-level information."""
from registry import *
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

DBDATA=jread(A/'registry.json')
INDEX=DBDATA['registry']
P=DBDATA['perch']
B=DBDATA['birdnet']
PI={n:i for i,n in enumerate(P)}
BI={n:i for i,n in enumerate(B)}
SOUNDS=[q for q in P if ' ' not in q]
assert len(SOUNDS)==198
SPECIES=sorted(n for n in set(P+B) if " " in n)
GROUP={r['name']:r['group'] for r in csv.DictReader((PERCH/'groups.csv').open())}
# Public vernacular names that differ from the current registry, including subspecies.
ALIASES={
    'American Bushtit':'Psaltriparus minimus',
    'Chukar Partridge':'Alectoris chukar',
    'American Cliff Swallow':'Petrochelidon pyrrhonota',
    'Northern Raven':'Corvus corax',
    'American Dusky Flycatcher':'Empidonax oberholseri',
    'Red Fox Sparrow':'Passerella iliaca',
    'Eurasian Teal':'Anas crecca',
    'American Grey Flycatcher':'Empidonax wrightii',
    'Western Osprey':'Pandion haliaetus',
    'Pacific-slope Flycatcher':'Empidonax difficilis',
    'Mangrove Warbler':'Setophaga petechia',
    'Myrtle Warbler':'Setophaga coronata',
    'Cricket coqui':'Eleutherodactylus gryllus',
    'Locust coqui':'Eleutherodactylus locustus',
    'White-lipped Frog':'Leptodactylus albilabris',
    "Hedrick's coqui":'Eleutherodactylus hedricki',
    'Mountain Coqui':'Eleutherodactylus portoricensis',
    'Bronze coqui':'Eleutherodactylus richmondi',
    'Red-eyed coqui':'Eleutherodactylus antillensis',
    'Dwarf coqui':'Eleutherodactylus unicolor',
    'Melodius coqui':'Eleutherodactylus wightmanae',
    'Bottlenose Dolphin':'Tursiops truncatus',
    'Beluga, White Whale':'Delphinapterus leucas',
    'Northern Right Whale':'Eubalaena glacialis',
    'Fin, Finback Whale':'Balaenoptera physalus',
    'Killer Whale':'Orcinus orca',
}
CMN=defaultdict(set)
for n in SPECIES:
    for field in ['common','bn_common']:
        if INDEX[n].get(field):
            CMN[normalize(INDEX[n][field])].add(n)
for name,species in ALIASES.items():
    if species in PI or species in BI:
        CMN[normalize(name)].add(species)


def match(task):
    return {s:sorted(CMN.get(normalize(s),())) for s in vocabulary(task)}


def sci_names(level):
    return vocabulary('unseen-'+level+'-sci')


def lineage(level):
    tax=vocabulary('unseen-'+level+'-tax')
    sci=sci_names(level)
    assert all(v.endswith(' '+n) and len(v.split())==6 for n,v in zip(sci,tax,strict=True))
    return dict(zip(sci,tax))


def parentage(name):
    meta=INDEX.get(name,{})
    cl=meta.get('classes') or GROUP.get(name)
    if cl=='other':cl=None
    return (name,name.split(' ')[0],meta.get('family'),meta.get('order'),cl)


def ancestors(record):
    phylum,cl,order,family,genus,species=record.split()
    return (genus+' '+species,genus,family,order,cl)


def external_target(level):
    # Different authorities may disagree. Remove either assignment in the conservative masks.
    return {k:ancestors(v) for k,v in lineage(level).items()}


@lru_cache(None)
def blocked(level):
    path=external_target(level)
    banned=[set() for _ in range(3)]
    for name,lin in path.items():
        for q in (lin,parentage(name)):
            for i in range(LEVELS.index(level)+1):
                if q[i]:
                    banned[i].add(q[i])
    for k in path:
        for field in ['common','bn_common']:
            if field in INDEX[k]:
                banned[0].update(CMN.get(normalize(INDEX[k][field]),()))
    banned[0].update(path)
    for k in SPECIES:
        name,genus,family,order,cl=parentage(k)
        if not family or not order or not cl or genus in banned[1] or family in banned[2]:
            banned[0].add(k)
    assert set(path).issubset(banned[0])
    return frozenset(banned[0])


def candidates(level,masked=False):
    if not masked:return list(sci_names(level))
    return [n for n in SPECIES if n not in blocked(level)]


def relation(level,proxy):
    # Compare only known attributes. No imputation of missing taxa from test labels.
    p=parentage(proxy)
    out=[]
    for n,family in external_target(level).items():
        known=parentage(n)
        closeness=0
        for i,(v,w,u) in enumerate(zip(p,family,known)):
            if v and v in (w,u):
                closeness=5-i
                break
        out.append(closeness)
    return np.asarray(out)


def registry_name(n,kind):
    meta=INDEX[n]
    if kind=='sci':return n
    if kind=='cmn':return meta.get('common') or meta.get('bn_common') or n.replace('_',' ')
    assert kind=='tax'
    cl=parentage(n)[-1]
    phylum='Arthropoda' if cl in ('Insecta','Arachnida','Malacostraca') else 'Chordata'
    return ' '.join(v for v in [phylum,cl,meta.get('order'),meta.get('family'),n] if v)


def nearest_alias(n,level):
    targets=vocabulary('unseen-'+level+'-cmn')
    meta=INDEX[n]
    choices=[normalize(meta.get(f)) for f in ('common','bn_common') if meta.get(f)] or [normalize(n)]
    def score(v):
        t=normalize(v)
        return max(SequenceMatcher(None,c,t).ratio() for c in choices),rank('alias-ambiguity',v)
    return max(targets,key=score)


def check_names():
    out={}
    print('unique source names',len(SPECIES),'audio tags',len(SOUNDS))
    for t in ('watkins','cbi','enabirds','rfcx'):
        m=match(t)
        print(t,len(m),sum(map(bool,m.values())),'missing',[k for k,v in m.items() if not v])
        out[t]=m
    for level in LEVELS:
        sci=sci_names(level)
        eligible=candidates(level,True)
        print(level,'unknown in both',sum(n not in PI and n not in BI for n in sci),
              'retained species',len(eligible),'ties in alias match',len(sci)-len(set(nearest_alias(n,level) for n in sci)))
        out[level]=dict(target=lineage(level),external={n:INDEX[n] for n in sci},
                        nearest={n:nearest_alias(n,level) for n in sci},blocked=sorted(blocked(level)))
    return out


if __name__=='__main__':
    result=check_names()
    save(A/'aliases.json',result,True)
