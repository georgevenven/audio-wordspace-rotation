"""Shared deterministic design utilities for the Dax / Mip diagnostic."""
import csv
from hashlib import sha256
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
TAGS=('j47','r12','h68','p31')
ARMS=('song','swap','shuffle','mel')
KEYS=('first','return','length','novel')
VALID=('DM','DMBN','DMN','YN')
ALPHA='abcefgijkpqr'
FLIP=str.maketrans('DM','MD')


def rank(tag,item):
    return sha256(('dax-mip-1/'+tag+'/'+str(item)).encode()).hexdigest()


def order(tag,items):
    return sorted(items,key=lambda x:rank(tag,x))


def read(file):
    return json.loads((ROOT/file).read_text())


def save(file,value):
    (ROOT/file).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1)+'\n')


def csvout(file,rows):
    with (ROOT/file).open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(path):
    for line in (ROOT/path).read_text().splitlines():
        dig,name=line.split('  ',1)
        assert sha256((ROOT/name).read_bytes()).hexdigest()==dig,name


def answers(transcript,stretch):
    post=set(transcript[2:])-{'X'}
    back='B' if len(post)==2 else next(iter(post),'N')
    long='N' if stretch is None or transcript[stretch]=='X' else transcript[stretch]
    return transcript[0]+back+long+('Y' if 'X' in transcript else 'N')


def canon(text,arm):
    return text.translate(FLIP) if arm=='swap' else text
