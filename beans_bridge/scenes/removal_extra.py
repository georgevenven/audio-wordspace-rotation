"""Produce any additional Perch-only targets for the independent masking check."""
import attribute as A
from removal import gaps
from common import *
import numpy as np
import torch

def main():
    A.TARGET=ROOT/'cache/removal-extra'
    A.TARGET.mkdir(exist_ok=True)
    A.BATCH=1
    trace=A.Trace(1)
    w,a,b=A.head()
    for f,ids in gaps().items():
        y,info=A.load_audio(f)
        c=torch.tensor(w[ids]*a[ids,:,None],device='cuda')
        m,e=A.localize(trace,torch.tensor(y,device='cuda'),c)
        A.save_record(f,ids,info,m.cpu().numpy(),e.cpu().numpy())
    print('additional maps done',torch.cuda.max_memory_allocated()/1e6)
if __name__=='__main__':main()
