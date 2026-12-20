"""Turn the fixed model label vocabulary into animal classes without BEANS metadata."""
from pathlib import Path
import csv,sqlite3,zlib
from collections import Counter,defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent/'perch'
def lines(p):return (ROOT/p).read_text().splitlines()[1:]

def unpack(blob):
    raw=zlib.decompress(blob)
    assert raw[0]==2
    return np.frombuffer(raw[1:],dtype='<u4').tolist()

def build():
    labels=lines('labels.csv')
    codes=lines('perch_v2_ebird_classes.csv')
    conn=sqlite3.connect('file:'+str(ROOT/'taxonomy_database.sqlite')+'?immutable=1&mode=ro',uri=True)
    blob=conn.execute("select source_uids,target_uids from mappings where name='inat2026_species_to_classes'").fetchone()
    id_map=dict(zip(*map(unpack,blob),strict=True))
    cls_ids=set(id_map.values())
    classes={i:v for i,v in conn.execute('select uid,value from strings') if i in cls_ids}
    wanted=set(labels);genera={l.split()[0] for l in labels}
    species={};genus=defaultdict(set)
    for uid,v in conn.execute('select uid,value from strings'):
        if uid not in id_map:continue
        group=classes[id_map[uid]]
        g=v.split()[0]
        if g in genera:genus[g].add(group)
        if v in wanted:species[v]=group
    conn.close()
    # The model uses an older 2024 taxonomy. Resolve the remaining renamed genera
    # using GBIF's species matcher and ITIS for Boreorana sylvatica.
    aliases={g:c for c,gs in {
        'Amphibia':['Abavorana','Aquarana','Boreorana','Lysapsus'],
        'Mammalia':['Aonyx','Dicotyles','Lutrogale','Vicugna'],
        'Insecta':['Borneopsis','Broughtonia','Euanisous','Mitius']}.items() for g in gs}
    coarse={'Chirp_and_tweet':'Aves','Crow':'Aves','Frog':'Amphibia'}
    rows=[]
    for name,code in zip(labels,codes,strict=True):
        g=name.split()[0]
        if name in species:group,method=species[name],'exact'
        elif code!='no_ebird_code':group,method='Aves','ebird'
        elif ' ' not in name:group,method=coarse.get(name,'other'),'coarse'
        elif len(genus[g])==1:group,method=next(iter(genus[g])),'genus'
        else:group,method=aliases[g],'synonym'
        assert code=='no_ebird_code' or group=='Aves'
        rows.append((name,group,method))
    assert len(rows)==14795
    with (ROOT/'groups.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['name','group','mapping']);w.writerows(rows)
    print(Counter(r[1] for r in rows),Counter(r[2] for r in rows))
if __name__=='__main__':build()
