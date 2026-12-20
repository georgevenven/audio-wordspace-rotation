"""Join predictions to the pinned recording assignments after the blind file hashes are set."""
import csv
from collections import Counter
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from decode import check,save_csv
from prompts import read,get_text
from panel import quartets,band_panel,labels,read_csv,CLASSES,OLD,BASE


def main():
    for k in ['selection','locked','replies','blind']:
        check(k+'.sha256')
    plan=read('panels.json')
    groups, bands=quartets(),band_panel()
    assert groups==plan['groups'] and bands==plan['bands']
    answers, lookup=labels(groups,bands)
    descriptions=get_text(plan,answers)
    assert descriptions==read('descriptions.json')
    langs=[]
    for g,r,words in zip(groups,read_csv(ROOT/'language_blind.csv'),descriptions,strict=True):
        assert r['case']==g['case']
        key=''.join('ABCD'[words.index(answers[f['id']])] for f in g['files'])
        assert sorted(key)==list('ABCD')
        langs.append(dict(**r,source=g['source'],gold=key))
    prev=read_csv(OLD/'source_check.csv')
    seen={q['path'] for q in prev}
    prior_species={q['species'] for q in prev}
    prior_digests={q['digest'] for q in prev}
    clips=read('bands.json')['rows']
    langsnd={c['digest'] for g in read('relations.json') for c in g['clips']}
    assert len(langsnd)==288 and not langsnd & (prior_digests|{r['digest'] for r in clips})
    check_previous={x['path']:x for x in read_csv(OLD/'scored.csv')}
    output=[]
    for b,r,d in zip(bands,read_csv(ROOT/'bands_blind.csv'),clips,strict=True):
        p=b['path']
        assert p==r['path']==d['path']
        taxon,species,source=lookup[p]
        if b['panel']=='new':
            assert p not in seen and d['digest'] not in prior_digests
        else:
            q=check_previous[p]
            assert (taxon,species,source)==(q['taxon'],q['species'],q['source'])
        output.append(dict(**r,panel=b['panel'],source=source,species=species,
            absent_from_878=int(species not in prior_species),gold='AIM'[CLASSES.index(taxon)]))
    print('Full cross-check',len(langs),'quartets,',len(output),'band items')
    print('Cases by release source',Counter(q['source'] for q in langs))
    print('Class counts',Counter((q['panel'],q['gold']) for q in output))
    save_csv('language.csv',langs)
    save_csv('bands.csv',output)


if __name__=='__main__':
    main()
