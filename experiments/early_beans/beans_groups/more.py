"""Compute only the missing SongMAE embeddings for the remaining recordings."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'beans_gap/graph'))
import encode
if __name__=='__main__':
    encode.ROOT=ROOT
    encode.FULL=ROOT.parent/'beans_gap/four'
    encode.main()
