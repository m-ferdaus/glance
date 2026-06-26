"""Figure-1 schematic: uniform sampling vs question-conditioned glancing on a
long stream where the answer is localizable (the needle). Pure matplotlib so it
builds anywhere. Saves paper/figs/fig1_teaser.png.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "paper/figs/fig1_teaser.png")

T = 24
needle = set(range(13, 17))          # the relevant moment (~answer lives here)
GRAY, GREEN, BLUE, RED = "#cfd3d6", "#7bbf7b", "#3b6fb0", "#c0392b"

fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.set_xlim(-0.5, T + 3.5)
ax.set_ylim(-0.2, 6.2)
ax.axis("off")

fw, fh = 0.9, 0.7

def strip(y, label):
    ax.text(-0.3, y + fh / 2, label, ha="right", va="center", fontsize=9)
    for t in range(T):
        c = GREEN if t in needle else GRAY
        ax.add_patch(FancyBboxPatch((t, y), fw, fh, boxstyle="round,pad=0.01",
                                    linewidth=0.5, edgecolor="#888", facecolor=c))

# ---- top: the incoming stream ----
strip(5.0, "stream")
ax.text(T / 2, 5.95, "long redundant stream  (answer is localizable: the "
        "green 'needle')", ha="center", fontsize=9, style="italic")

# ---- relevance curve ----
xs = np.arange(T)
rel = np.exp(-((xs - 14.5) ** 2) / (2 * 1.8 ** 2)) + 0.05 * np.random.RandomState(0).rand(T)
ax.plot(xs + fw / 2, 3.7 + rel * 0.9, color=GREEN, lw=1.8)
ax.text(-0.3, 4.1, "question\nrelevance", ha="right", va="center", fontsize=8.5)

# ---- uniform selection ----
uni = np.linspace(0, T - 1, 6).round().astype(int)
strip(2.2, "uniform")
for t in uni:
    ax.add_patch(plt.Rectangle((t, 2.2), fw, fh, fill=False, edgecolor=BLUE, lw=2.2))
hits_u = len(set(uni) & needle)
ax.text(T + 0.4, 2.2 + fh / 2, f"{hits_u} needle hits\n$\\Rightarrow$ likely wrong",
        ha="left", va="center", fontsize=8.5, color=BLUE)

# ---- glance selection (ours) ----
order = np.argsort(-rel)
gl = sorted(order[:6])
strip(0.9, "glance\n(ours)")
for t in gl:
    ax.add_patch(plt.Rectangle((t, 0.9), fw, fh, fill=False, edgecolor=RED, lw=2.2))
hits_g = len(set(gl) & needle)
ax.text(T + 0.4, 0.9 + fh / 2, f"{hits_g} needle hits\n$\\Rightarrow$ correct, cheap",
        ha="left", va="center", fontsize=8.5, color=RED)

ax.text(T / 2, -0.15, "both encode the SAME number of frames (equal budget); only "
        "the choice of frames differs", ha="center", fontsize=8.3, color="#444")

plt.tight_layout()
plt.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
