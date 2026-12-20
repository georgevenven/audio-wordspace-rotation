"""Apply the identical frozen extraction pipeline to the separate transfer manifest."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import extract
if __name__=='__main__':
    extract.HERE=ROOT
    extract.main()
