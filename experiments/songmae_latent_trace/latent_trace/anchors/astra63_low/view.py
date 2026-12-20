"""Build the offline, time-aligned viewer directly from the scored annotations."""
import base64
import csv
import json
from pathlib import Path

import numpy as np
from songmae_lab import presets

HERE = Path(__file__).resolve().parent
SOURCE = Path(presets.__file__).resolve().parents[1] / "out"
spec = np.load(SOURCE / "canary_prep.npz")["spec"]
shade = np.clip((spec[::-1] + 84) / 62, 0, 1)
pixels = base64.b64encode(np.rint(shade*255).astype("uint8").tobytes()).decode()
rows = list(csv.DictReader((HERE / "syllables.csv").open()))
data = {k: [[float(r[k+"_start"]),float(r[k+"_end"]),r[k+"_label"]] for r in rows]
        for k in ["human", "exact", "anchors", "intersection"]}
report = json.loads((HERE / "results.json").read_text())
template = (HERE / "viewer.template.html").read_text()
(HERE / "canary.html").write_text(template.replace("__PIXELS__",pixels)
    .replace("__INTERVALS__",json.dumps(data)).replace("__RESULTS__",json.dumps(report)))
