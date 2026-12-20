"""Export a high-resolution scientific figure from the measured spectrogram and spans."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from songmae_lab import presets

HERE = Path(__file__).resolve().parent
source = Path(presets.__file__).resolve().parents[1] / "out"
spec = np.load(source / "canary_prep.npz")["spec"]
rows = list(csv.DictReader((HERE / "syllables.csv").open()))
ink, muted = "#152537", "#536577"
palette = dict(A="#0c817d", B="#8656bd", C="#f2b25a", D="#326bb5")
fig = plt.figure(figsize=(13, 5.1))
fig.text(.024, .921, "Canary song   /   Human and text-only annotations", size=18, weight="bold", color=ink)
fig.text(.024, .864, "GPT-6.3 Astra Low  ·  Frozen SongMAE  ·  One 5-second recording  ·  20 syllables, 4 types", size=11, color=muted)
ax = fig.add_axes([.139,.418,.836,.395])
ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", extent=[0,5,0,128], vmin=-84, vmax=-22)
ax.set_xticks([])
ax.set_yticks([0,64,128])
ax.set_ylabel("Mel bin", labelpad=10, color=muted)
ax.tick_params(length=0, colors=muted, labelsize=9)
for spine in ax.spines.values():
    spine.set_visible(False)
tracks = fig.add_axes([.139,.162,.836,.234], xlim=(0,5), ylim=(0,3))
tracks.set_facecolor("white")
for i,(name,title) in enumerate([("human","Human"),("exact","Exact matrix"),("anchors","8 anchors")]):
    y = 2.5-i
    tracks.add_patch(Rectangle((0,y-.37),5,.74,color="#e9eef3",lw=0))
    tracks.text(-.072,y,title,va="center",ha="right",fontsize=10.5,weight="bold",color=ink)
    for r in rows:
        a,b = (float(r[name+"_"+edge])/1000 for edge in ("start","end"))
        label = r[name+"_label"]
        tracks.add_patch(Rectangle((a,y-.37),b-a,.74,fc=palette[label],ec="white",lw=.7))
        tracks.text((a+b)/2,y,label,va="center",ha="center",fontsize=8.5,weight="bold",
                    color=ink if label=="C" else "white")
tracks.set_xticks(np.arange(0,5.1,.5),[f"{e:g} s" for e in np.arange(0,5.1,.5)])
tracks.set_yticks([])
tracks.tick_params(length=0,colors=muted,labelsize=9)
for spine in tracks.spines.values():
    spine.set_visible(False)
fig.text(.024,.043,"Letters follow first appearance. Grey marks gaps. Both text prompts used the same 58 spans. The anchor prompt also included adjacent and repeat matches.",fontsize=9.2,color=muted)
fig.savefig(HERE/"canary_comparison.png",dpi=180,facecolor="white")
