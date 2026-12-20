"""Cache more public clips using the same fixed models and stimulus limits."""
from common import *
import sys
SCENE_EXTRAS=['t3-ordered-species-summary','t3-structural-captioning','t3-species-listing-open-list','t3-vocalization-count-total-mcq','t3-vocalization-presence-binary']
CALLS=['alarm-call-presence','flight-call-presence','begging-call-presence','call-type-fixed-vocab']
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='scenes':
        import perch
        sys.path.insert(0,str(S))
        import birdnet
        perch.process(perch.session(),'t3',SCENE_EXTRAS,30)
        birdnet.SCENES=SCENE_EXTRAS
        rt=birdnet.session()
        for m in ['main','local']:birdnet.main(rt,m)
    elif mode=='species':
        import perch
        perch.process(perch.session(),'t2',CALLS+['t2-behavior','t2-captioning'],10)
    elif mode=='general':
        import general
        general.batch(general.setup(),CALLS+['t1-caption','t2-captioning'])
    else:raise ValueError(mode)
