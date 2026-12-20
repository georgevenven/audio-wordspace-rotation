"""Supply the missing stdlib name while preserving the sealed scoring code."""
from collections import defaultdict

from common import ROOT, check, freeze
import grade

F = ROOT / 'switch'

if __name__ == '__main__':
    for locked in [F/'inputs.sha256', F/'answers.sha256']:
        check(locked)
    freeze(F/'run-grade.sha256', [F/'inputs.sha256', F/'answers.sha256', F/'grade_locked.py'])
    grade.defaultdict = defaultdict
    grade.main()
    freeze(F/'grade-audit.sha256', [F/'run-grade.sha256', F/'scores.sha256'])
