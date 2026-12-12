"""Малювання мережі Петрі моделі (K = 2 класи, c каналів)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch

plt.rcParams["font.family"] = "Times New Roman"
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(-0.6, 11.6); ax.set_ylim(-1.0, 5.3); ax.axis("off"); ax.set_aspect("equal")
R = 0.38
P = {"P1": (0.4, 4), "P2": (3.2, 4), "P3": (6.6, 4), "P4": (10.2, 4),
     "P5": (0.4, 0), "P6": (3.2, 0), "P7": (6.6, 0), "P8": (10.2, 0), "P9": (8.4, 2)}
lab = {"P1": "P1\nджерело 1", "P2": "P2\nчерга 1", "P3": "P3\nобслуговування 1", "P4": "P4\nвихід 1",
       "P5": "P5\nджерело 2", "P6": "P6\nчерга 2", "P7": "P7\nобслуговування 2", "P8": "P8\nвихід 2",
       "P9": "P9\nвільні канали"}
tok = {"P1": "•", "P5": "•", "P9": "c"}
T = {"T1": (1.8, 4, 0), "T2": (4.9, 4, 1), "T3": (8.4, 4, 0),
     "T4": (1.8, 0, 0), "T5": (4.9, 0, 1), "T6": (8.4, 0, 0), "T7": (4.9, 2, 1)}
tl = {"T1": "T1  exp(λ₁)", "T2": "T2  старт 1", "T3": "T3  exp(μ₁), c-кан.",
      "T4": "T4  exp(λ₂)", "T5": "T5  старт 2", "T6": "T6  exp(μ₂), c-кан.", "T7": "T7\nвитіснення"}
for k, (x, y) in P.items():
    ax.add_patch(Circle((x, y), R, fill=False, lw=1.5))
    if k in tok:
        ax.text(x, y, tok[k], ha="center", va="center", fontsize=16 if tok[k] == "•" else 13)
    dy = -R - 0.12 if y != 2 else -R - 0.12
    if k == "P3":
        ax.text(x, y + R + 0.1, lab[k], ha="center", va="bottom", fontsize=11)
    elif k == "P9":
        ax.text(x + R + 0.12, y, lab[k], ha="left", va="center", fontsize=11)
    else:
        ax.text(x, y - R - 0.1, lab[k], ha="center", va="top", fontsize=11)
W, H = 0.16, 0.8
for k, (x, y, imm) in T.items():
    ax.add_patch(Rectangle((x - W / 2, y - H / 2), W, H, fc="black" if imm else "white", ec="black", lw=1.4))
    if k == "T7":
        ax.text(x - 0.25, y, tl[k], ha="right", va="center", fontsize=11)
    elif k == "T6":
        ax.text(x, y - H / 2 - 0.08, tl[k], ha="center", va="top", fontsize=11)
    elif k == "T3":
        ax.text(x, y + H / 2 + 0.08, tl[k], ha="center", va="bottom", fontsize=11)
    else:
        ax.text(x, y + H / 2 + 0.08, tl[k], ha="center", va="bottom", fontsize=11)


def edge_pt(name, toward):
    import math
    if name in P:
        x, y = P[name]
        dx, dy = toward[0] - x, toward[1] - y
        d = math.hypot(dx, dy)
        return (x + R * dx / d, y + R * dy / d)
    x, y, _ = T[name]
    dx, dy = toward[0] - x, toward[1] - y
    # точка на межі прямокутника
    sx = (W / 2) / abs(dx) if dx else 1e9
    sy = (H / 2) / abs(dy) if dy else 1e9
    s = min(sx, sy)
    return (x + dx * s, y + dy * s)


def center(n):
    return P[n] if n in P else T[n][:2]


def arc(a, b, rad=0.0, inhib=False):
    pa, pb = edge_pt(a, center(b)), edge_pt(b, center(a))
    if inhib:
        ar = FancyArrowPatch(pa, pb, arrowstyle="-", lw=1.3, ls="--", connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(ar)
        ax.add_patch(Circle((pb[0] + 0.09, pb[1]), 0.08, fc="white", ec="black", lw=1.3, zorder=5))
        return
    ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle="-|>", mutation_scale=13, lw=1.3, color="black",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


for a, b, r in [("P1", "T1", 0.35), ("T1", "P1", 0.35), ("T1", "P2", 0), ("P2", "T2", 0), ("T2", "P3", 0),
                ("P3", "T3", 0), ("T3", "P4", 0), ("P5", "T4", -0.35), ("T4", "P5", -0.35), ("T4", "P6", 0),
                ("P6", "T5", 0), ("T5", "P7", 0), ("P7", "T6", 0), ("T6", "P8", 0),
                ("T3", "P9", 0), ("T6", "P9", 0), ("P9", "T2", 0.25), ("P9", "T5", -0.25),
                ("P2", "T7", 0), ("P7", "T7", 0), ("T7", "P3", 0), ("T7", "P6", 0)]:
    arc(a, b, r)
arc("P9", "T7", 0, inhib=True)
fig.tight_layout()
fig.savefig("figs/fig_petri.png", dpi=200, bbox_inches="tight")
