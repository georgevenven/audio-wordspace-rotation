"""Keep the sealed grader unchanged. Supply its missing import of common.H."""
import sys
from common import H,check,freeze
import scores

F = scores.F
manifest = F / 'grade-launcher.sha256'
scores.H = H


def self_check():
    # A pair and a singleton. The three possible unique code orders give either
    # three correct labels or two after optimal one-to-one renaming.
    times = [[0, 50], [60, 80], [110, 200]]
    types = ['a', 'a', 'b']
    ref = dict(ref=[[*t, v] for t, v in zip(times, types, strict=True)])
    entry = dict(labels=['Y', 'Y', 'Z'])
    sample = scores.random_scores('simulated', ref, entry, times, b=1000)
    assert set(sample) == {1.0, 2/3}
    assert .26 < (sample == 1).mean() < .41
    assert (sample == scores.random_scores('simulated', ref, entry, times, b=1000)).all()
    print('Synthetic permutation check passed', int((sample == 1).sum()), 'of 1000 exact')


if __name__ == '__main__':
    check(F/'grade-plan.sha256')
    if 'plan' in sys.argv:
        assert not (F/'reference.json').exists()
        self_check()
        freeze(manifest, [F/'grade-plan.sha256', F/'grade_locked.py', F.parent/'common.py'])
    else:
        check(manifest)
        self_check()
        scores.main()
        freeze(F/'grade-audit.sha256', [manifest, F/'grades.sha256'])
