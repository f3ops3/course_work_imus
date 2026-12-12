"""Діаграма коефіцієнтів регресії факторного експерименту."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
F = json.load(open("results.json"))["factorial"]
names = ["x1", "x2", "x3", "x1x2", "x1x3", "x2x3", "x1x2x3"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, key, title in ((axs[0], "W3_log", "а) відгук ln W(3)"), (axs[1], "I3_log", "б) відгук ln I(3)")):
    a = F[key]
    b = np.array(a["b"][1:]); sig = np.array(a["sig"][1:])
    ax.bar(names, b, color=["#2c3e50" if s else "#d5d8dc" for s in sig], edgecolor="k", lw=0.5)
    ax.axhline(0, color="k", lw=0.8)
    lim = a["tcr"] * a["s_b"]
    ax.axhspan(-lim, lim, color="#f5b7b1", alpha=0.5, label="зона незначущості (t < t_кр)")
    ax.set_title(title); ax.set_ylabel("Коефіцієнт b"); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig("figs/fig_fact.png", dpi=150)
