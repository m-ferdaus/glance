"""Figure 2: method pipeline schematic. stream -> cheap front-end signals ->
question-conditioned glance policy -> budgeted VLM -> answer. Pure matplotlib.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "paper/figs/fig2_pipeline.png")

fig, ax = plt.subplots(figsize=(7.4, 2.6))
ax.set_xlim(0, 16); ax.set_ylim(0, 6); ax.axis("off")

def box(x, y, w, h, text, fc, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                linewidth=1.0, edgecolor="#555", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.3, color="#333"))

# incoming frames
for i in range(6):
    c = "#7bbf7b" if i == 3 else "#cfd3d6"
    ax.add_patch(plt.Rectangle((0.2 + i * 0.55, 3.1), 0.48, 0.9, facecolor=c,
                               edgecolor="#888", lw=0.5))
ax.text(1.9, 4.3, "frame stream $f_1{:}f_T$", ha="center", fontsize=8.5)

arrow(3.7, 3.55, 4.4, 3.55)
box(4.4, 2.4, 3.0, 2.3,
    "cheap front-end\n\n motion $m_t$\n drift\n relevance $r_t=\\langle e_t,e_q\\rangle$",
    "#eaf2fb", 8)
ax.text(4.5, 0.9, "frozen CLIP\n(low-res)", ha="left", fontsize=7.5, color="#555")

arrow(7.5, 3.55, 8.2, 3.55)
box(8.2, 2.6, 3.0, 1.9,
    "glance policy\n\n top-$K$ by $r_t$\n (budget $B$)", "#fdeceb", 8.5)

arrow(11.3, 3.55, 12.0, 3.55)
box(12.0, 2.6, 2.0, 1.9, "VLM $g$\n(encodes\nonly $S$)", "#eef7ee", 8.5)
arrow(14.05, 3.55, 14.7, 3.55)
ax.text(15.3, 3.55, "answer", ha="center", va="center", fontsize=9,
        rotation=0)

# question input
box(8.2, 0.4, 3.0, 1.0, "question $q$  $\\rightarrow$  $e_q$", "#fff6df", 8.5)
arrow(9.7, 1.4, 9.7, 2.6)
ax.add_patch(FancyArrowPatch((6.0, 2.4), (9.0, 1.4), arrowstyle="-|>",
             mutation_scale=10, lw=1.0, color="#999", linestyle=":"))

ax.text(8.0, 5.5, "selection happens BEFORE the VLM: training-free, model-agnostic",
        ha="center", fontsize=8.5, style="italic", color="#444")

plt.tight_layout()
plt.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
