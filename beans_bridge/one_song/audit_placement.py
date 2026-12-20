"""Rebuild both placements with the standalone library for every recording."""
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from common import ROOT, H, jread, check, freeze
from isometry.song_frames import SongPlacement
from metrics import csvout
sys.path.insert(0,str(ROOT/'song_vocabulary'))
from scan import (PILOT, NEW, SLOTS, FRAME, COMPLETE, ORIGINAL,
                  clips, load, metadata)
from rotation import GAIN

HERE=ROOT/'one_song'


def evaluate():
    check(PILOT/'geometry.sha256')
    check(NEW/'representations.sha256')
    earlier, _, latest = metadata()
    table = []
    with np.load(FRAME) as pilot:
        for c in clips():
            if c in COMPLETE:
                frames, folder = pilot[c], ORIGINAL
                expected = earlier[c]
                digests = expected['slots']
                n = 1
            else:
                frames, folder = load(c), SLOTS
                expected = latest[c]['geometry']
                digests = latest[c]['signals']
                n = 5
            with threadpool_limits(limits=n):
                interface = SongPlacement(frames, np.load(PILOT/'words.npy'), target_norm=GAIN)
                assert interface.anchors.tolist()==expected['anchors']
                assert np.isclose(interface.map.gain,expected['gain'],rtol=0,atol=1.e-10)
                with np.load(folder/(c+'.npz')) as old:
                    for arm, flag in [('full',True),('random',False)]:
                        z = interface.transform(frames, oriented=flag)
                        original = old[arm]
                        assert H(original.tobytes())==digests[arm]
                        err = float(np.max(abs(z-original)))
                        reverse = float(np.max(abs(interface.inverse(z, oriented=flag)-frames)))
                        assert err<1.e-6 and reverse<1.e-6
                        table.append(dict(clip=c,arm=arm,threads=n,identical=err==0.,
                                          slot_error=err,recovered_error=reverse))
            if len(table)%10==0:
                print(c,len(table))
    target = HERE/'reconstruction.csv'
    csvout(target,table)
    assert len(table)==204
    print('Placement count',len(table),'byte identical',sum(r['identical'] for r in table),
          'maximum change',max(r['slot_error'] for r in table),
          'maximum round trip',max(r['recovered_error'] for r in table))
    freeze(HERE/'all-inputs.sha256',[target,HERE/'audit_placement.py',ROOT/'isometry/song_frames.py',
              ROOT/'isometry/linear.py',PILOT/'geometry.sha256',NEW/'representations.sha256',
              ROOT/'song_vocabulary/scan.py'])


if __name__=='__main__':
    evaluate()
