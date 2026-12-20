"""Render the self-contained, interactive summary, using only saved results."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
summary = json.loads((root/'summary.json').read_text())
diag = json.loads((root/'diagnostics.json').read_text())['matched_one_semitone']
data = dict(rows={k:v for k,v in summary['methods'].items() if k!='pitch'}, tasks=summary['tasks'], matched=diag)
template = (root/'comparison.tpl').read_text()
(root/'comparison.html').write_text(template.replace('%%DATA%%',json.dumps(data,separators=(',',':'))))
