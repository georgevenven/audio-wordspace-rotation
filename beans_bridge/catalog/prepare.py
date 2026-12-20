"""The only semantic inputs here are the model's own class labels and ordinary questions."""
from common import *
from choices import task,freeze_jobs
import csv
CAT=ROOT/'catalog'
WORDS=[' eagle',' frog',' cow',' bee']
ALT=[' owl',' frog',' horse',' ant']
CLASSFILE=BASE/'beans_gap/perch/labels.csv'
def class_names():
    assert hashfile(CLASSFILE)=='e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057'
    with CLASSFILE.open() as f:
        names=[x[0] for x in csv.reader(f)][1:]
    assert len(names)==len(set(names))==14795
    return names
def initial():
    names=class_names()
    prompt=("Classify this scientific species name by taxonomic class. "
       "Use E for non-species entries, generic sound labels, and any species outside the four groups. "
       "Reply with just the best letter.\nA) bird\nB) amphibian\nC) mammal\nD) insect\nE) other\nName: ")
    jobs={str(i):task(prompt+v,'ABCDE') for i,v in enumerate(names)}
    save(CAT/'names.json',names,True)
    freeze_jobs(CAT/'dictionary',jobs,['docs/catalog.md','catalog/prepare.py','catalog/names.json'])
if __name__=='__main__':initial()

