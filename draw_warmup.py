"""Визначення тривалості перехідного періоду методом Велча (ансамблеве усереднення)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from priority_sim import PrioritySystem, mmc_preemptive_equal_mu
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
LAM, MS, C = [0.1, 0.3, 0.5], [2.5] * 3, 3
T, BIN, NREP = 12000, 200, 200
nb = T // BIN
acc = np.zeros(nb); cnt = np.zeros(nb)
for r in range(NREP):
    m = PrioritySystem(LAM, MS, C, seed=5000 + r)
    # запам'ятовуємо момент надходження кожної завершеної заявки класу 3
    arr = []
    orig = m._departure
    def dep(srv, jid, token, m=m, arr=arr):
        job = m.servers[srv]
        if job is not None and job.jid == jid and job.token == token and job.cls == 2:
            arr.append((job.t_arr, m.t - job.t_arr))
        orig(srv, jid, token)
    m._departure = dep
    m.run(T + 200, 0)
    for ta, w in arr:
        b = int(ta // BIN)
        if b < nb:
            acc[b] += w; cnt[b] += 1
mean = acc / cnt
win = 5
smooth = np.array([mean[max(0, i - win):i + win + 1].mean() for i in range(nb)])
t = (np.arange(nb) + 0.5) * BIN
ex = mmc_preemptive_equal_mu(LAM, 0.4, C)[0][2]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, mean, color="#aab7b8", lw=1, label="середнє по 200 прогонах (інтервал 200 с)")
ax.plot(t, smooth, color="#239b56", lw=2, label="ковзне середнє (вікно 11 інтервалів)")
ax.axhline(ex, color="k", ls="--", lw=1.2, label=f"стаціонарне значення {ex:.2f} с")
ax.axvline(3000, color="#c0392b", ls=":", lw=1.5, label="прийнятий кінець перехідного періоду")
ax.set_xlabel("Момент надходження заявки, с"); ax.set_ylabel("Середній час перебування W(3), с")
ax.grid(alpha=0.3); ax.legend(fontsize=10, loc="lower right")
fig.tight_layout(); fig.savefig("figs/fig_warmup.png", dpi=150)
# точка, після якої згладжена крива тримається в межах 3% від стаціонарного значення
ok = np.abs(smooth[:nb - win] - ex) / ex < 0.05
first = next(i for i in range(len(ok)) if ok[i:].all())
json.dump({"welch_first_ok_t": float(t[first]), "first_bin": float(mean[0]),
           "first_1000": float(mean[:5].mean())}, open("warmup.json", "w"))
print(t[first], mean[:8])
