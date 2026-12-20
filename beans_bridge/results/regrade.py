"""Recalculate all primary comparisons from the task-level prediction export using the pinned BEANS-Next metrics."""
from pathlib import Path
from collections import defaultdict
from statistics import fmean
import hashlib,json,gzip,csv,sys,math,os

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent
VENDOR=BUNDLE/'vendor/beans-next'
ORIGIN=BUNDLE.parent/'beans_tier4/official'
OFFICIAL=Path(os.getenv('BEANS_EVALUATOR',VENDOR if VENDOR.is_dir() else ORIGIN))
COLUMN=('initial','language','control')
def read(p):
    with Path(p).open(encoding='utf-8') as f:return json.load(f)
def validate_library():
    hashes=read(HERE/'environment.json')['official_sha256']
    for name,digest in hashes.items():
        p=OFFICIAL/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Missing or changed BEANS-Next evaluator file '+str(p))
validate_library()
sys.path[:0]=[str(OFFICIAL),str(OFFICIAL/'scripts')]
from beans_next.api.types import DatasetExample
from beans_next.metrics import score_sample
from beans_next.metrics.captioning import cider_corpus_mean_normalized
from beans_next.metrics.regression import extract_numeric_value
from beans_next.post_process.answers import clean_answer,parse_call_types,CALL_TYPES
from beans_next.post_process.pipeline import PostProcessResult
from build_t3_results_table import _freq_gt_iou_sample

def flag(s):
    z=s.strip().lower().rstrip('.')
    if z in ['0','no']:return 'no'
    if z in ['1','yes']:return 'yes'
    return z
def label_metrics(task,prediction,gold):
    if task=='call-type-fixed-vocab':
        decode=parse_call_types
        labels=list(CALL_TYPES)
    else:
        decode=lambda x:set(x) if x!='-' else set()
        labels=list('ABC' if task.startswith('gibbon') else 'ABCD')
    truth=[decode(v) for v in gold]
    output=[decode(v) for v in prediction]
    if not all(s is not None and set(s)<=set(labels) for s in truth+output):
        raise ValueError('Out-of-vocabulary set in '+task)
    scores=[]
    for label in labels:
        tp=sum(label in y and label in p for y,p in zip(truth,output,strict=True))
        den=sum(label in s for s in truth+output)
        scores.append(2*tp/den if den else 0.)
    return fmean(scores)

def sample_metrics(task,metric,identifier,pred,gold):
    if metric in ('Hz','dB'):return abs(float(pred)-float(gold))
    if metric=='mae':return abs(extract_numeric_value(pred)-extract_numeric_value(gold))
    if metric=='band_iou':return _freq_gt_iou_sample(pred,gold)
    species=task.startswith('t3-species-by-') and task.endswith('-oe')
    if metric=='accuracy' and not species:return float(flag(pred)==flag(gold))
    family={'accuracy':'species_name','count_mae':'species_count_dict','f1':'species_set'}[metric]
    vals=score_sample(DatasetExample(sample_id=identifier,labels=gold),
        post=PostProcessResult(segments=[pred],text=pred),raw_predictions=[pred],task_type=family)
    return vals.get('top1_accuracy' if species else metric)
def score(task,metric,rows,column):
    preds=[v[column] for v in rows]
    gold=[v['gold'] for v in rows]
    if metric=='macro_f1':return label_metrics(task,preds,gold),len(rows)
    if metric=='cider_x100':
        return 100.*float(cider_corpus_mean_normalized([clean_answer(s) for s in preds],gold)),len(rows)
    samples=[sample_metrics(task,metric,r['id'],p,g) for r,p,g in zip(rows,preds,gold,strict=True)]
    valid=[v for v in samples if v is not None and math.isfinite(v)]
    return fmean(valid),len(valid)
def audit_entry(item,rows):
    task=item['task'];metric=item['metric']
    if len(rows)!=item['n'] or len({r['id'] for r in rows})!=len(rows):
        raise AssertionError('Duplicate or missing example '+task)
    by_method={}
    for column in COLUMN:
        src=item.get(column)
        if src is None:continue
        method=src['method']
        predictions=[r[column] for r in rows]
        if method not in by_method:
            value,n=score(task,metric,rows,column)
            by_method[method]=value,n,predictions
        value,n,earlier=by_method[method]
        if predictions!=earlier or n!=src['scored'] or not math.isclose(value,src['value'],rel_tol=1.e-9,abs_tol=1.e-9):
            raise AssertionError((task,column,method,value,n,src))
    return len(by_method)
def main():
    info=read(HERE/'comparison.json')
    by=defaultdict(list)
    with gzip.open(HERE/'predictions.csv.gz','rt',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            by[row['task']].append(row)
    if len(by)!=45 or sum(map(len,by.values()))!=37718:
        raise ValueError('Expected 45 tasks and 37,718 examples')
    checks=0
    for r in info['rows']:
        checks+=audit_entry(r,by[r['task']])
    print(f'Verified {checks} distinct task and method scores, {len(by)*len(COLUMN)} table entries, 37,718 questions.')
    return checks
if __name__=='__main__':main()
