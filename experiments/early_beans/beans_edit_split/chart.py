"""Build the interactive report using saved local metrics only."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
def read(f):
    return json.loads((root/f).read_text())

summary=read('summary.json')
transfer=root/'transfer_summary.json'
payload=dict(rows=summary['methods'],tasks=summary['tasks'],pairs=summary['pair_counts'],
             differences={k:v for k,v in summary['contrasts'].items() if v['primary']},
             transfer=read(transfer) if transfer.exists() else None,rule=read('rule_panel.json')['perch']['BJ'])
out=(root/'comparison.tpl').read_text().replace('%%DATA%%',json.dumps(payload,separators=(',',':')))
(root/'comparison.html').write_text(out)
