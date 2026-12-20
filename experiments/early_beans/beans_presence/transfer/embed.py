"""Same feature extraction; right-pad the single sub-lag recording to 200 ms."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import extract
read_audio=extract.load

def read_for_transfer(path):
    y=read_audio(path)
    if len(y)<=2560 and np.any(y):
        assert path.stem=='390dd070c9b6389ff98a21de0769850cf9fb1d890369588b506eede3b08bc872'
        y=np.pad(y,(0,3200-len(y)))
    return y

if __name__=='__main__':
    extract.HERE=ROOT
    extract.load=read_for_transfer
    extract.main()
