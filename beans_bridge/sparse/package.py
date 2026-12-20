"""Assemble the 64-name CPU check and include the study protocol."""
from common import ROOT, check, freeze
from tools.packet import collect, save

here = ROOT / 'sparse'
check(here / 'sixty-grades.sha256')
files = [
    'sparse/' + rel for rel in ('GUIDE.md', 'REPORT.md', 'check64.py', 'walk_graph.npz', 'posterior.npz',
     'sixty_four.json', 'episodes.csv', 'sixty_results.npz', 'sixty_metrics.json', 'sixty_conditions.json',
     'anchors.csv', 'walk_results.json', 'walk_rates.csv', 'rates.csv', 'results.json')
] + ['docs/' + plan + '.md' for plan in ('sparse-names', 'channel-walk', 'sixty-four',
                                          'sixty-four-correction', 'catalog', 'presence')]
intro = """# Sixty-four names

Open the [research report](sparse/REPORT.md) for results and the [offline verification guide](sparse/GUIDE.md) to reconstruct the map and regrade the decisions.

    python -I sparse/check64.py

A CPU and Python 3.11 with NumPy and SciPy are sufficient. All necessary data for the replay is local.
"""
save('sixty-four-names', dict(collect(files), **{'README.md': intro.encode()}))
freeze(here / 'export.sha256', [ROOT / k for k in files] + [here / 'package.py', here / 'sixty-grades.sha256',
                           ROOT / 'release/sixty-four-names.zip', ROOT / 'tools/packet.py'])
