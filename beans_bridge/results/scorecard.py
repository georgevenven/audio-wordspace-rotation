"""Build a human-readable table from the verified prediction and NatureLM version ledgers."""
from comparison import *

METRIC=dict(accuracy='Accuracy',cider_x100='CIDEr × 100',Hz='Hz ↓',dB='dB ↓',macro_f1='Macro F1',
       f1='Set F1',band_iou='Band IoU',mae='MAE ↓',count_mae='MAE ↓')
NAMES=['Acoustic perception','Biological categories','Scene understanding','In-context matching and detection']
TIMES={'accuracy','macro_f1','f1','band_iou'}


def number(r,x):
    if x is None:return '—'
    m=r['metric']
    if m in TIMES:return f'{100*x:.2f}%'
    return f'{x:.3f}' if m=='cider_x100' else f'{x:,.2f}'


def frac(n):
    return f"{100*n:.1f}%" if n<.99999 else '100%'


def baseline(r,e):
    if not e:return '—'
    return number(r,e['value'])+(' ('+frac(e['parsed'])+')' if e['parsed'] is not None else '')


def value(r,key):
    item=r[key]
    if item is None:return '…'
    val=number(r,item['value'])
    if r['lower']:val+=' ('+frac(item['scored']/r['n'])+')'
    return val


def render(x,vs):
    rows=x['rows']
    counts=vs['groups']
    lines=['# BEANS-Next scorecard','',
      'The table covers all 45 tasks and 37,718 questions in the [pinned public release](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next/tree/bef51eaa9cba023266505ccbd276f87e19c7fef1). The paper suite contains 42 tasks. Of those, 40 have published tier-specialist numbers. The two additional official tasks and three standalone tasks are listed separately.','',
      '## Published comparisons','',
      'Each cell counts tasks with a higher, tied or lower result, in that order, after rounding at the precision of the paper and orienting each metric in the preferred direction. The last two rows restrict the comparison to equal denominators and then to at least 95% numerical coverage on both sides. The models may have seen different recordings even when the counts match. Tasks share examples, and the differences do not represent statistical tests.','',
      '| Against NatureLM-audio | Initial | Glimmer-focused | Comparison |',
      '|---|---:|---:|---:|']
    for block,key,label in [('all','v1.0','General v1.0'),('all','v1.1','General v1.1'),('all','specialist','Tier specialist'),
        ('all','strongest','Highest performing NatureLM version on each task'),
        ('same_size','specialist','Specialist, equal counts'),('strict','specialist','Specialist, equal counts and high coverage')]:
        cells=[label]
        for arm in COLUMNS:
            result=counts[block][arm][key]
            cells.append(f"{result['ahead']} / {result['tie']} / {result['behind']}")
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','## Reading the task rows','',
      '* The initial, Glimmer-focused and comparison columns preserve the [specified procedures](../docs/comparison.md) in each task family. They include different acoustic tools, supervised classifiers, constrained outputs and uses of Glimmer. The comparison column also uses Glimmer in some tasks. Each procedure has a name and source path in [the machine-readable comparison](comparison.csv).',
      '* A down arrow marks an error metric. Parentheses give the fraction of parseable answers used for numerical scoring. The published v1.0 system cannot take multiple audio inputs. The specialist always corresponds to the tier shown.',
      '* Accuracy, F1 and IoU are displayed as percentages. CIDEr is on the paper’s ×100 scale. Counts are public rows, followed by paper rows when those differ. A bold Glimmer-focused value is ahead of the tier specialist at printed precision. A tie can look unequal at the additional precision shown.',
      '* See [the version audit](../docs/versions.md), [published error-count sensitivity](../docs/margins.md) and [per-question ledger](predictions.csv.gz). None of these comparisons is a single-model aggregate.']
    for t in [1,2,3,4,5]:
        subset=[r for r in rows if (r['target'] is None if t==5 else r['tier']==t and r['target'] is not None)]
        if t<5:
            page=7 if t<3 else 8
            lines+=['',f'## Tier {t} · {NAMES[t-1]}','',
                f'[Table {t+2} of the paper](https://arxiv.org/pdf/2610.10663#page={page}) supplies the published scores.']
        else:
            lines+=['','## Additional and standalone tasks','',
               'The two flight questions belong to the official suite. The two zebra tasks and the open species list are standalone.']
        lines+=['','| Task | Metric | n | v1.0 | v1.1 | Specialist | Initial | Glimmer-focused | Comparison |',
                    '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in subset:
            p=vs['benchmarks'].get(r['task'],{})
            n=f"{r['n']:,}"
            if r['table_n'] and r['n']!=r['table_n']:n+=f" / {r['table_n']:,}"
            cells=[r['name'],METRIC[r['metric']],n]
            cells+=[baseline(r,p.get(k)) for k in ('v1.0','v1.1','specialist')]
            for col in COLUMNS:
                result=value(r,col)
                if col=='language' and r[col] and r[col]['result']=='ahead':result='**'+result+'**'
                cells.append(result)
            lines.append('| '+' | '.join(cells)+' |')
    assert sum(x.startswith('| ') for x in lines)==45+5+7
    return '\n'.join(lines)+'\n'


def main(draft):
    if not draft:
        check(R/'versions.sha256')
        check(R/'predictions.sha256')
        check(R/'margins.sha256')
    folder=ROOT/'cache' if draft else R
    suffix='-draft' if draft else ''
    content=render(jread(folder/('comparison'+suffix+'.json')),jread(folder/('versions'+suffix+'.json')))
    out=folder/'SCORECARD.md'
    if not draft:assert '…' not in content
    out.write_text(content)
    if not draft:
        freeze(R/'scorecard.sha256',[out,Path(__file__),R/'versions.sha256',R/'predictions.sha256',R/'margins.sha256'])
    print(out,len(content))


if __name__=='__main__':main('--draft' in sys.argv)
