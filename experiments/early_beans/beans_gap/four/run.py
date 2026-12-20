from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'full'))
import infer
if __name__=='__main__':
    (ROOT/'outputs').mkdir(exist_ok=True)
    infer.ROOT=ROOT
    infer.main()
