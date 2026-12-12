"""Верифікація, факторний експеримент та дослідження моделі (результати -> results.json, figs/)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from priority_sim import (PrioritySystem, replicate, mmc, mmc_preemptive_equal_mu,
                          mg1_preemptive_resume)

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})
os.makedirs("figs", exist_ok=True)
R_ = {}

LAM = [0.1, 0.3, 0.5]
MS = [2.5, 2.5, 2.5]
C = 3
T_END, WARM, R = 60000.0, 3000.0, 10
COL = ["#c0392b", "#2471a3", "#239b56"]

# ------------------------------------------------- A. детермінована покрокова перевірка
s = PrioritySystem([1, 1, 1], [1, 1, 1], 1,
                   trace=[(0, 2, 5), (1, 1, 2), (2, 0, 1), (6, 2, 1)], log=True)
r = s.run(100)
R_["trace_log"] = s.log
R_["trace_W"] = [float(x) for x in r["W"]]
R_["trace_Wq"] = [float(x) for x in r["Wq"]]

# ------------------------------------------------- B. перехідний режим
fig, ax = plt.subplots(figsize=(8, 4))
for seed in range(5):
    m = PrioritySystem(LAM, MS, C, seed=900 + seed)
    m.run(20000, 0)
    w = np.array(m.cs[2].w)
    # момент завершення ~ момент надходження + W; для графіка беремо номер заявки
    cm = np.cumsum(w) / np.arange(1, len(w) + 1)
    ax.plot(np.arange(1, len(w) + 1) / LAM[2], cm, lw=1)
ex = mmc_preemptive_equal_mu(LAM, 1 / MS[0], C)[0]
ax.axhline(ex[2], color="k", ls="--", lw=1.2, label=f"аналітичне значення {ex[2]:.2f} с")
ax.axvline(WARM, color="gray", ls=":", lw=1.2, label="кінець перехідного періоду (3000 с)")
ax.set_xlabel("Модельний час, с")
ax.set_ylabel("Накопичене середнє W(3), с")
ax.set_ylim(3, 9)
ax.legend()
fig.tight_layout()
fig.savefig("figs/fig_warmup.png")
plt.close(fig)

# ------------------------------------------------- C. верифікація
# C1: K = 1, M/M/3
o = replicate([0.9], [2.5], 3, R=R, t_end=200000, warmup=WARM, seed0=77)
a = mmc(0.9, 0.4, 3)
R_["v_mmc"] = {"sim": [o["Wq"][0], o["W"][0], o["Lq"][0], o["L"][0], o["util"]],
               "ci": [o["Wq_ci"][0], o["W_ci"][0], o["Lq_ci"][0], o["L_ci"][0], o["util_ci"]],
               "an": [a[1], a[2], a[3], a[4], 0.75]}

# C2: базовий варіант, однакові μ -> точний розв'язок
base = replicate(LAM, MS, C, R=R, t_end=200000, warmup=WARM, seed0=77)
W_ex, Wq_ex, L_ex = mmc_preemptive_equal_mu(LAM, 0.4, C)
R_["v_base"] = {"W": base["W"].tolist(), "W_ci": base["W_ci"].tolist(), "W_ex": W_ex,
                "Wq": base["Wq"].tolist(), "Wq_ci": base["Wq_ci"].tolist(), "Wq_ex": Wq_ex,
                "L": base["L"].tolist(), "L_ci": base["L_ci"].tolist(), "L_ex": L_ex,
                "Lq": base["Lq"].tolist(), "Lq_ci": base["Lq_ci"].tolist(),
                "ints": base["ints"].tolist(), "ints_ci": base["ints_ci"].tolist(),
                "p_int": base["p_int"].tolist(),
                "util": float(base["util"]), "util_ci": float(base["util_ci"]),
                "util_cls": base["util_cls"].tolist()}
# закон Літтла: Lq = λ Wq
R_["little"] = {"Lq": base["Lq"].tolist(), "lamWq": (np.array(LAM) * base["Wq"]).tolist(),
                "L": base["L"].tolist(), "lamW": (np.array(LAM) * base["W"]).tolist()}

# C3: один канал, різні μ, M/M/1 та M/D/1 з абсолютним пріоритетом
lam3, es3 = [0.1, 0.15, 0.1], [1.0, 2.0, 3.0]
v3 = {}
for kind, es2 in (("exp", [2 * x * x for x in es3]), ("det", [x * x for x in es3])):
    o = replicate(lam3, es3, 1, R=20, t_end=400000, warmup=WARM, seed0=77, serv_kind=kind)
    v3[kind] = {"W": o["W"].tolist(), "W_ci": o["W_ci"].tolist(),
                "W_an": mg1_preemptive_resume(lam3, es3, es2)}
R_["v_mg1"] = v3

# C4: інші дисципліни (перевірка логіки диспетчера)
fifo = replicate(LAM, MS, C, R=R, t_end=T_END, warmup=WARM, discipline="fifo")
npr = replicate(LAM, MS, C, R=R, t_end=T_END, warmup=WARM, discipline="nonpreemptive")
R_["v_disc"] = {"fifo_W": fifo["W"].tolist(), "fifo_W_ci": fifo["W_ci"].tolist(),
                "fifo_an": mmc(0.9, 0.4, 3)[2],
                "np_W": npr["W"].tolist(), "np_W_ci": npr["W_ci"].tolist(),
                "np_Wq": npr["Wq"].tolist(), "np_ints": npr["ints"].tolist(),
                "fifo_Wq": fifo["Wq"].tolist()}

# C5: якісна перевірка - зміна вихідних змінних при зміні вхідних
qual = []
for lam_k in ([0.1, 0.3, 0.3], [0.1, 0.3, 0.5], [0.1, 0.3, 0.7]):
    o = replicate(lam_k, MS, C, R=5, t_end=T_END, warmup=WARM, seed0=300)
    qual.append({"lam": lam_k, "W": o["W"].tolist(), "ints": o["ints"].tolist(),
                 "util": float(o["util"])})
for cc in (3, 4):
    o = replicate(LAM, MS, cc, R=5, t_end=T_END, warmup=WARM, seed0=300)
    qual.append({"c": cc, "W": o["W"].tolist(), "ints": o["ints"].tolist(),
                 "util": float(o["util"])})
R_["v_qual"] = qual

# ------------------------------------------------- D. точність / кількість прогонів
prec = []
for Rn in (3, 5, 10, 20):
    o = replicate(LAM, MS, C, R=Rn, t_end=T_END, warmup=WARM, seed0=700)
    prec.append({"R": Rn, "W3": float(o["W"][2]), "ci": float(o["W_ci"][2]),
                 "rel": float(o["W_ci"][2] / o["W"][2] * 100)})
R_["precision"] = prec


# ------------------------------------------------- E. повний факторний експеримент 2^3
def flows(rho, p1, c, ms=2.5, p2=0.3):
    lam_tot = rho * c / ms
    return [p1 * lam_tot, p2 * lam_tot, (1 - p1 - p2) * lam_tot]


levels = {"x1": (0.60, 0.85), "x2": (0.10, 0.40), "x3": (2, 4)}
plan = []
for x3 in (-1, 1):
    for x2 in (-1, 1):
        for x1 in (-1, 1):
            plan.append((x1, x2, x3))
plan = [(x1, x2, x3) for (x1, x2, x3) in sorted(plan, key=lambda p: (p[2], p[1], p[0]))]
m_rep = 5
Y = {"W3": [], "Wq1": [], "I3": []}
runs = []
for i, (x1, x2, x3) in enumerate(plan):
    rho = levels["x1"][(x1 + 1) // 2]
    p1 = levels["x2"][(x2 + 1) // 2]
    c = levels["x3"][(x3 + 1) // 2]
    lam = flows(rho, p1, c)
    o = replicate(lam, MS, c, R=m_rep, t_end=T_END, warmup=WARM, seed0=1000 + 10 * i)
    Y["W3"].append(o["W_reps"][:, 2].tolist())
    Y["Wq1"].append(o["Wq_reps"][:, 0].tolist())
    Y["I3"].append(o["ints_reps"][:, 2].tolist())
    runs.append({"x": [x1, x2, x3], "rho": rho, "p1": p1, "c": c, "lam": lam,
                 "util": float(o["util"])})


def full_factorial_analysis(ylist, alpha=0.05):
    y = np.array(ylist)                  # N x m
    N, m = y.shape
    X = np.array([[1, x1, x2, x3, x1 * x2, x1 * x3, x2 * x3, x1 * x2 * x3]
                  for (x1, x2, x3) in plan], float)
    ybar = y.mean(1)
    s2 = y.var(1, ddof=1)
    # критерій Кохрена
    G = s2.max() / s2.sum()
    f1, f2 = m - 1, N
    Fq = stats.f.ppf(1 - alpha / f2, f1, (f2 - 1) * f1)
    Gcr = Fq / (Fq + f2 - 1)
    s2_y = s2.mean()
    b = X.T @ ybar / N
    s_b = math.sqrt(s2_y / (N * m))
    t = np.abs(b) / s_b
    f3 = N * (m - 1)
    tcr = stats.t.ppf(1 - alpha / 2, f3)
    sig = t > tcr
    b_sig = np.where(sig, b, 0.0)
    yhat = X @ b_sig
    d = int(sig.sum())
    f4 = N - d
    if f4 > 0:
        s2_ad = m / f4 * ((yhat - ybar) ** 2).sum()
        Fp = s2_ad / s2_y
        Fcr = stats.f.ppf(1 - alpha, f4, f3)
    else:
        s2_ad = Fp = Fcr = float("nan")
    return {"y": y.tolist(), "ybar": ybar.tolist(), "s2": s2.tolist(), "G": G, "Gcr": Gcr,
            "b": b.tolist(), "t": t.tolist(), "tcr": tcr, "sig": sig.tolist(),
            "yhat": yhat.tolist(), "d": d, "f4": f4, "s2_ad": s2_ad, "Fp": Fp, "Fcr": Fcr,
            "s2_y": s2_y, "s_b": s_b, "f3": f3}


fact = {"runs": runs, "levels": levels, "m": m_rep}
for name, yl in Y.items():
    fact[name] = full_factorial_analysis(yl)
    # логарифмічне перетворення відгуку (стабілізація дисперсії)
    fact[name + "_log"] = full_factorial_analysis(np.log(np.array(yl) + 1e-9).tolist())
R_["factorial"] = fact

# ------------------------------------------------- F. залежності від завантаження
rhos = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
curve = {d: {"W": [], "ci": [], "I3": []} for d in ("preemptive", "nonpreemptive", "fifo")}
for d in curve:
    for rho in rhos:
        lam_tot = rho * C / 2.5
        lam = [x / 0.9 * lam_tot for x in LAM]
        o = replicate(lam, MS, C, R=R, t_end=T_END, warmup=WARM, seed0=2000, discipline=d)
        curve[d]["W"].append(o["W"].tolist())
        curve[d]["ci"].append(o["W_ci"].tolist())
        curve[d]["I3"].append(float(o["ints"][2]))
R_["curve"] = {"rhos": rhos, **curve}

fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for k in range(3):
    w = np.array([v[k] for v in curve["preemptive"]["W"]])
    ci = np.array([v[k] for v in curve["preemptive"]["ci"]])
    axs[0].errorbar(rhos, w, yerr=ci, marker="o", color=COL[k], capsize=3,
                    label=f"клас {k + 1} (імітація)")
    lam_ex = [[x / 0.9 * r * C / 2.5 for x in LAM] for r in rhos]
    axs[0].plot(rhos, [mmc_preemptive_equal_mu(l, 0.4, C)[0][k] for l in lam_ex], ls="--",
                color=COL[k], lw=1)
axs[0].plot([], [], "k--", lw=1, label="аналітичне значення")
axs[0].set_xlabel("Сумарне завантаження ρ")
axs[0].set_ylabel("Середній час перебування W(k), с")
axs[0].set_title("а) абсолютний пріоритет")
axs[0].legend(fontsize=10)
axs[1].plot(rhos, curve["preemptive"]["I3"], "o-", color=COL[2])
axs[1].set_xlabel("Сумарне завантаження ρ")
axs[1].set_ylabel("Переривань на одну заявку класу 3")
axs[1].set_title("б) переривання заявок класу 3")
fig.tight_layout()
fig.savefig("figs/fig_rho.png")
plt.close(fig)

# порівняння дисциплін при базових параметрах
fig, ax = plt.subplots(figsize=(8, 4))
names = {"preemptive": "абсолютний", "nonpreemptive": "відносний", "fifo": "без пріоритету"}
i075 = rhos.index(0.75)
xs = np.arange(3)
for j, d in enumerate(curve):
    ax.bar(xs + (j - 1) * 0.27, curve[d]["W"][i075], 0.27, yerr=curve[d]["ci"][i075],
           capsize=3, label=names[d], color=["#2c3e50", "#7f8c8d", "#d5d8dc"][j],
           edgecolor="k", lw=0.5)
ax.set_xticks(xs, ["Клас 1", "Клас 2", "Клас 3"])
ax.set_ylabel("Середній час перебування, с")
ax.legend(title="Пріоритет")
fig.tight_layout()
fig.savefig("figs/fig_disc.png")
plt.close(fig)

# ------------------------------------------------- G. закон обслуговування та режим відновлення
modes = {}
for kind, cv in (("exp", None), ("erl2", None), ("det", None), ("hyper", 2.0)):
    for mode in ("resume", "repeat_same", "repeat_new"):
        o = replicate(LAM, MS, C, R=R, t_end=T_END, warmup=WARM, seed0=3000,
                      serv_kind=kind, serv_cv=cv, resume=mode)
        modes[f"{kind}|{mode}"] = {"W": o["W"].tolist(), "W_ci": o["W_ci"].tolist(),
                                   "util": float(o["util"]), "I3": float(o["ints"][2])}
R_["modes"] = modes

# ------------------------------------------------- H. розподіл часу перебування
fig, ax = plt.subplots(figsize=(8, 4))
q = {}
for k in range(3):
    w = np.sort(base["W_all"][k])
    ax.plot(w, np.arange(1, len(w) + 1) / len(w), color=COL[k], label=f"клас {k + 1}")
    q[k] = {"p50": float(np.percentile(w, 50)), "p90": float(np.percentile(w, 90)),
            "p95": float(np.percentile(w, 95)), "p99": float(np.percentile(w, 99)),
            "gt10": float((w > 10).mean()), "gt20": float((w > 20).mean())}
ax.set_xlim(0, 30)
ax.set_xlabel("Час перебування в системі, с")
ax.set_ylabel("Емпірична функція розподілу")
ax.legend()
fig.tight_layout()
fig.savefig("figs/fig_cdf.png")
plt.close(fig)
R_["quant"] = q

# ------------------------------------------------- I. варіанти покращення
impr = {}
cfgs = {
    "base c=3": dict(lam=LAM, c=3),
    "c=4": dict(lam=LAM, c=4),
    "nonpreemptive c=3": dict(lam=LAM, c=3, discipline="nonpreemptive"),
    "reserve: c=3, lam3 -20%": dict(lam=[0.1, 0.3, 0.4], c=3),
    "peak lam +10% c=3": dict(lam=[0.11, 0.33, 0.55], c=3),
    "peak lam +10% c=4": dict(lam=[0.11, 0.33, 0.55], c=4),
}
for nm, cfg in cfgs.items():
    lam = cfg.pop("lam")
    c = cfg.pop("c")
    o = replicate(lam, MS, c, R=R, t_end=T_END, warmup=WARM, seed0=4000, **cfg)
    w3 = o["W_all"][2]
    impr[nm] = {"W": o["W"].tolist(), "Wq": o["Wq"].tolist(), "I3": float(o["ints"][2]),
                "util": float(o["util"]), "p95_3": float(np.percentile(w3, 95)),
                "gt20_3": float((w3 > 20).mean())}
R_["impr"] = impr


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


json.dump(to_py(R_), open("results.json", "w"), ensure_ascii=False, indent=1)
print("done")
