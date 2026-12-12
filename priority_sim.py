"""
Імітаційна модель багатопотокової багатоканальної СМО з абсолютним пріоритетом.

Спосіб просування модельного часу - за особливими станами (подієвий, "next event"),
календар подій реалізовано бінарною купою (heapq).
Класи нумеруються з 0: клас 0 - найвищий пріоритет (у пояснювальній записці - клас 1).

Курсова робота з дисципліни «Імітаційне моделювання управляючих систем», тема №13.
"""
import heapq
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

ARRIVAL, DEPARTURE = 0, 1


# ---------------------------------------------------------------- розподіли
def make_sampler(kind, mean, rng, cv=None):
    """Повертає функцію-генератор випадкової величини із заданим середнім.
    kind: 'exp' - експоненційний, 'det' - детермінований, 'uni' - рівномірний на [0, 2*mean],
          'erl2' - Ерланга 2-го порядку, 'hyper' - гіперекспоненційний (коеф. варіації cv>1)."""
    if kind == "exp":
        return lambda: rng.exponential(mean)
    if kind == "det":
        return lambda: mean
    if kind == "uni":
        return lambda: rng.uniform(0.0, 2.0 * mean)
    if kind == "erl2":
        return lambda: rng.gamma(2.0, mean / 2.0)
    if kind == "hyper":
        cv = cv or 2.0
        # H2 зі "збалансованими" середніми: p1/m1 = p2/m2
        p = 0.5 * (1 + math.sqrt((cv ** 2 - 1) / (cv ** 2 + 1)))
        m1, m2 = mean / (2 * p), mean / (2 * (1 - p))
        return lambda: rng.exponential(m1) if rng.random() < p else rng.exponential(m2)
    raise ValueError(kind)


# ---------------------------------------------------------------- заявка
@dataclass
class Job:
    jid: int
    cls: int
    t_arr: float
    service: float          # повний (первинний) час обслуговування
    remaining: float        # залишковий час обслуговування
    t_enq: float            # момент останньої постановки в чергу
    wait: float = 0.0       # сумарний час очікування (з урахуванням очікування після переривань)
    n_int: int = 0          # кількість переривань
    t_start: float = 0.0    # момент початку поточного сеансу обслуговування
    token: int = 0          # "версія" заявки - для анулювання запланованої події завершення


@dataclass
class ClassStats:
    n: int = 0
    w: list = field(default_factory=list)       # часи перебування
    wq: list = field(default_factory=list)      # часи очікування
    ints: list = field(default_factory=list)    # кількість переривань


class PrioritySystem:
    """Параметри:
    lam      - список інтенсивностей потоків λ_k
    mean_s   - список середніх часів обслуговування 1/μ_k
    c        - кількість каналів
    discipline: 'preemptive' (абсолютний пріоритет), 'nonpreemptive' (відносний), 'fifo'
    resume   : 'resume' (дообслуговування), 'repeat_same' (повторення з тим самим часом),
               'repeat_new' (повторення з новим випадковим часом)
    serv_kind: закон розподілу часу обслуговування (див. make_sampler)
    """

    def __init__(self, lam, mean_s, c, discipline="preemptive", resume="resume",
                 serv_kind="exp", serv_cv=None, seed=1, trace=None, log=False):
        self.K = len(lam)
        self.lam, self.mean_s, self.c = list(lam), list(mean_s), c
        self.disc, self.resume = discipline, resume
        self.rng = np.random.default_rng(seed)
        self.serv = [make_sampler(serv_kind, m, self.rng, serv_cv) for m in mean_s]
        self.trace = trace          # для детермінованої перевірки: [(t, cls, service), ...]
        self.log_on, self.log = log, []

    # -------------------------------------------------------------- службові
    def _schedule(self, t, kind, data):
        self.seq += 1
        heapq.heappush(self.fel, (t, self.seq, kind, data))

    def _accumulate(self, t_new):
        """Накопичення інтегралів за часом (для Lq, L, завантаження) після warm-up."""
        a = max(self.t, self.warmup)
        b = t_new
        if b > a:
            dt = b - a
            for k in range(self.K):
                self.area_q[k] += self.qlen[k] * dt
                self.area_s[k] += self.busy_cls[k] * dt
        self.t = t_new

    def _log(self, ev, job, srv=None, extra=""):
        if self.log_on:
            q = [len(qq) for qq in self.queues] if self.disc != "fifo" else list(self.qlen)
            self.log.append((round(self.t, 4), ev, job.jid, job.cls + 1, srv,
                             round(job.remaining, 4), q, extra))

    def _start(self, srv, job):
        job.wait += self.t - job.t_enq
        job.t_start = self.t
        job.token += 1
        self.servers[srv] = job
        self.busy_cls[job.cls] += 1
        self._schedule(self.t + job.remaining, DEPARTURE, (srv, job.jid, job.token))
        self._log("старт", job, srv + 1)

    def _enqueue(self, job, front=False):
        job.t_enq = self.t
        qi = 0 if self.disc == "fifo" else job.cls
        (self.queues[qi].appendleft if front else self.queues[qi].append)(job)
        self.qlen[job.cls] += 1

    def _pop_next(self):
        for q in self.queues:
            if q:
                job = q.popleft()
                self.qlen[job.cls] -= 1
                return job
        return None

    def _preempt_victim(self, k):
        """Пошук заявки для витіснення: найнижчий клас, серед них - найпізніший початок."""
        best = None
        for i, j in enumerate(self.servers):
            if j.cls > k and (best is None or (j.cls, j.t_start) > (self.servers[best].cls,
                                                                   self.servers[best].t_start)):
                best = i
        return best

    # -------------------------------------------------------------- події
    def _arrival(self, k, service=None):
        self.jid += 1
        s = self.serv[k]() if service is None else service
        job = Job(self.jid, k, self.t, s, s, self.t)
        self._log("надходж.", job)
        if self.trace is None:
            self._schedule(self.t + self.rng.exponential(1.0 / self.lam[k]), ARRIVAL, (k, None))
        free = [i for i, j in enumerate(self.servers) if j is None]
        if free:
            self._start(free[0], job)
            return
        if self.disc == "preemptive":
            v = self._preempt_victim(k)
            if v is not None:
                old = self.servers[v]
                if self.resume == "resume":
                    old.remaining -= self.t - old.t_start
                elif self.resume == "repeat_same":
                    old.remaining = old.service
                else:                                   # repeat_new
                    old.remaining = self.serv[old.cls]()
                old.n_int += 1
                old.token += 1                          # анулюємо заплановане завершення
                self.busy_cls[old.cls] -= 1
                self.servers[v] = None
                self.n_preempt += 1
                self._log("витісн.", old, v + 1, f"класом {k + 1}")
                self._enqueue(old, front=True)
                self._start(v, job)
                return
        self._enqueue(job)
        self._log("у чергу", job)

    def _departure(self, srv, jid, token):
        job = self.servers[srv]
        if job is None or job.jid != jid or job.token != token:
            return                                      # застаріла (анульована) подія
        job.remaining = 0.0
        self.servers[srv] = None
        self.busy_cls[job.cls] -= 1
        self._log("заверш.", job, srv + 1)
        if job.t_arr >= self.warmup:
            st = self.cs[job.cls]
            st.n += 1
            st.w.append(self.t - job.t_arr)
            st.wq.append(job.wait)
            st.ints.append(job.n_int)
        nxt = self._pop_next()
        if nxt is not None:
            self._start(srv, nxt)

    # -------------------------------------------------------------- прогін
    def run(self, t_end, warmup=0.0):
        self.t, self.warmup, self.t_end = 0.0, warmup, t_end
        self.fel, self.seq, self.jid, self.n_preempt = [], 0, 0, 0
        self.servers = [None] * self.c
        self.queues = [deque() for _ in range(1 if self.disc == "fifo" else self.K)]
        self.qlen = [0] * self.K
        self.busy_cls = [0] * self.K
        self.area_q = [0.0] * self.K
        self.area_s = [0.0] * self.K
        self.cs = [ClassStats() for _ in range(self.K)]
        if self.trace is None:
            for k in range(self.K):
                self._schedule(self.rng.exponential(1.0 / self.lam[k]), ARRIVAL, (k, None))
        else:
            for (ta, k, s) in self.trace:
                self._schedule(ta, ARRIVAL, (k, s))
        while self.fel:
            t, _, kind, data = heapq.heappop(self.fel)
            if t > t_end:
                break
            self._accumulate(t)
            if kind == ARRIVAL:
                self._arrival(*data)
            else:
                self._departure(*data)
        self._accumulate(t_end)
        return self.results()

    def results(self, thr=None):
        T = self.t_end - self.warmup
        res = {"Wq": [], "W": [], "Lq": [], "L": [], "ints": [], "p_int": [], "n": [],
               "util_cls": [], "W_all": []}
        for k in range(self.K):
            st = self.cs[k]
            w, wq, it = np.array(st.w), np.array(st.wq), np.array(st.ints)
            res["W"].append(w.mean() if len(w) else np.nan)
            res["Wq"].append(wq.mean() if len(wq) else np.nan)
            res["ints"].append(it.mean() if len(it) else np.nan)
            res["p_int"].append((it > 0).mean() if len(it) else np.nan)
            res["n"].append(st.n)
            res["Lq"].append(self.area_q[k] / T)
            res["L"].append((self.area_q[k] + self.area_s[k]) / T)
            res["util_cls"].append(self.area_s[k] / T / self.c)
            res["W_all"].append(w)
        res["util"] = sum(res["util_cls"])
        res["n_preempt"] = self.n_preempt
        return res


# ---------------------------------------------------------------- серія прогонів
def replicate(lam, mean_s, c, R=10, t_end=60000.0, warmup=3000.0, seed0=100, **kw):
    """R незалежних прогонів; повертає середні та напівширини 95%-х довірчих інтервалів."""
    keys = ["Wq", "W", "Lq", "L", "ints", "p_int", "util_cls"]
    acc = {k: [] for k in keys}
    acc["util"], acc["W_all"] = [], []
    for r in range(R):
        res = PrioritySystem(lam, mean_s, c, seed=seed0 + r, **kw).run(t_end, warmup)
        for k in keys:
            acc[k].append(res[k])
        acc["util"].append(res["util"])
        acc["W_all"].append(res["W_all"])
    out = {}
    tq = stats.t.ppf(0.975, R - 1) if R > 1 else np.nan
    for k in keys + ["util"]:
        a = np.array(acc[k], dtype=float)
        out[k] = a.mean(axis=0)
        out[k + "_ci"] = tq * a.std(axis=0, ddof=1) / math.sqrt(R) if R > 1 else 0 * a.mean(0)
        out[k + "_reps"] = a
    out["W_all"] = [np.concatenate([w[k] for w in acc["W_all"]]) for k in range(len(lam))]
    return out


# ---------------------------------------------------------------- аналітика
def mmc(lam, mu, c):
    """Система M/M/c: (P_очік, Wq, W, Lq, L) за формулою Ерланга C."""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return (1.0, math.inf, math.inf, math.inf, math.inf)
    s = sum(a ** n / math.factorial(n) for n in range(c))
    last = a ** c / math.factorial(c) / (1 - rho)
    pw = last / (s + last)
    wq = pw / (c * mu - lam)
    return pw, wq, wq + 1 / mu, lam * wq, lam * (wq + 1 / mu)


def mmc_preemptive_equal_mu(lam, mu, c):
    """Абсолютний пріоритет, однакові μ, c каналів: точний розв'язок.
    Сумарна кількість заявок класів 1..k поводиться як у M/M/c з потоком Λ_k."""
    W, Wq, L = [], [], []
    L_prev, cum = 0.0, 0.0
    for lk in lam:
        cum += lk
        Lc = mmc(cum, mu, c)[4]
        Lk = Lc - L_prev
        L_prev = Lc
        W.append(Lk / lk)
        Wq.append(Lk / lk - 1 / mu)
        L.append(Lk)
    return W, Wq, L


def mg1_preemptive_resume(lam, ES, ES2):
    """M/G/1 з абсолютним пріоритетом і дообслуговуванням: середній час перебування класу k."""
    W, s_prev = [], 0.0
    for k in range(len(lam)):
        s_k = s_prev + lam[k] * ES[k]
        R_k = sum(lam[i] * ES2[i] for i in range(k + 1)) / 2
        W.append(ES[k] / (1 - s_prev) + R_k / ((1 - s_prev) * (1 - s_k)))
        s_prev = s_k
    return W
