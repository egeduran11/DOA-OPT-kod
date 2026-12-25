"""E02 Phases C, D (and relocation, Phase E): experimental extensions, kept outside src/.

lexi_greedy: the V2 behaviour_greedy objective and action set (open site / add machine; gain = DeltaQ on the
training objective = nominal MNL, ration_retry simulate, months (1,4,7,10); ratio = gain / incremental cost),
with a lexicographic selection rule:
    g* = max ratio over feasible actions;   A_eps = {a : ratio_a >= (1 - eps) g*}
    choose argmax over A_eps of  secondary(a)  then larger DeltaQ, then tertiary (site_id string order).
    secondary = 'pa_max': DeltaPA15 / cost (newly covered residents within 15 walking minutes; 0 for adding a
                machine at an open site); 'pa_min': -DeltaPA15/cost (used only to locate the LOW end of the
                accessibility range); 'order': a fixed random priority per site (tie-breaking experiment);
                'index': lowest site index (reproduces the original tie rule).
    Zero / negative gains: if g* <= 1e-9 the procedure STOPS (no purchase of capacity that adds nothing); the
    remaining budget is reported. (Same rule as the original behaviour_greedy.)
Gains are re-evaluated lazily: stored ratios of other actions are treated as estimates and every action whose
stored ratio could enter A_eps is re-evaluated before the choice (no exactness claim; objective not submodular).

relocate: second-stage search from a final network. Move a whole site configuration to an unopened eligible
site (same machines; cost re-checked against the original budget). Accept a move iff the training objective does
not fall below Q_req = (1 - delta) Q_ref and PA15 strictly increases; best-improvement passes until none.
"""
from __future__ import annotations
import numpy as np
from doa_opt.v2 import evaluate as E
from doa_opt.v2.optimize import _limits, _eligible, action_cost
from doa_opt.v2.behaviour import simulate
from doa_opt.v2.params import BehaviourParams, DemandParams, FacilityParams

TRAIN = (1, 4, 7, 10)


class Trainer:
    def __init__(self, case, fp, dp=None, bp=None, months=TRAIN):
        self.c, self.fp = case, fp
        self.bp = bp or BehaviourParams()
        self.D = case.demand(dp or DemandParams(), months)
        self.w = E.DAYS[list(months)][None, :]
        self.n_eval = 0
        t = case.travel_minutes(BehaviourParams(mode='walk'))
        m = t <= 15.0
        self.reach = [[] for _ in range(case.n_sites)]
        for s, cc in zip(case.ps[m], case.pc[m]):
            self.reach[s].append(cc)
        self.reach = [np.array(r, int) for r in self.reach]
        self.pop = case.cells['pop'].values
        self.ptot = self.pop.sum()

    def Q(self, d):
        self.n_eval += 1
        return float((simulate(self.c, d, self.D, self.bp, self.fp)['served_cell'] * self.w).sum())

    def covered(self, d):
        cov = np.zeros(self.c.n_cells, bool)
        for j in np.nonzero(np.asarray(d).sum(1) > 0)[0]:
            cov[self.reach[j]] = True
        return cov


def lexi_greedy(tr: Trainer, budget, eps=0.0, secondary='pa_max', seed=0):
    c, fp = tr.c, tr.fp
    lim, el = _limits(c, fp), _eligible(c, fp)
    d = c.incumbent().copy()
    spent, curQ = 0.0, tr.Q(d)
    cov = tr.covered(d)
    prio = np.random.default_rng(seed).permutation(c.n_sites) if secondary == 'order' else np.arange(c.n_sites)
    sid = c.sites.site_id.astype(str).values
    srank = np.empty(len(sid), int); srank[np.argsort(sid, kind='stable')] = np.arange(len(sid))
    est, fresh = {}, set()
    trace = []

    def feasible():
        out = []
        for j in np.nonzero(d.sum(1) < lim)[0]:
            for k in (0, 1):
                if el[j, k]:
                    cost = action_cost(c, d, j, k, fp)
                    if spent + cost <= budget + 1e-9:
                        out.append((j, k, cost))
        return out

    def evaluate(a, cost):
        j, k = a
        nd = d.copy(); nd[j, k] += 1
        g = tr.Q(nd) - curQ
        est[a] = (g / cost, g)
        fresh.add(a)

    while True:
        acts = feasible()
        if not acts:
            break
        costs = {(j, k): cost for j, k, cost in acts}
        for a in costs:
            if a not in est:
                est[a] = (np.inf, np.inf)
        # 1) g*: refresh the best stored estimate until the best is fresh
        while True:
            a = max(costs, key=lambda x: est[x][0])
            if a in fresh:
                break
            evaluate(a, costs[a])
        gstar = est[a][0]
        if gstar <= 1e-9 / max(costs.values()):
            break
        # 2) refresh every action whose stored ratio could reach the tolerance set
        while True:
            stale = [x for x in costs if x not in fresh and est[x][0] >= (1 - eps) * gstar - 1e-12]
            if not stale:
                break
            for x in stale:
                evaluate(x, costs[x])
            gstar = max(est[x][0] for x in costs if x in fresh)
        A = [x for x in costs if x in fresh and est[x][0] >= (1 - eps) * gstar - 1e-9 * abs(gstar)]

        def dpa(x):
            j = x[0]
            if d[j].sum() > 0:
                return 0.0
            r = tr.reach[j]
            return float(tr.pop[r[~cov[r]]].sum()) / tr.ptot
        if secondary == 'pa_max':
            key = lambda x: (dpa(x) / costs[x], est[x][1], -srank[x[0]], -x[1])
        elif secondary == 'pa_min':
            key = lambda x: (-dpa(x) / costs[x], est[x][1], -x[0], -x[1])
        else:   # 'order' / 'index': the original rule is ratio first; ties by priority
            key = lambda x: (est[x][0], -prio[x[0]], -x[1])
        j, k = max(A, key=key)
        dp_ = dpa((j, k))
        d[j, k] += 1
        spent += costs[(j, k)]
        g = est[(j, k)][1]
        curQ += g
        cov[tr.reach[j]] = True
        trace.append(dict(step=len(trace) + 1, site=int(j), type='auto' if k == 0 else 'manual', cost=costs[(j, k)], gain=g,
                          ratio=est[(j, k)][0], gstar=gstar, set_size=len(A), dPA15=dp_, spent=spent))
        fresh.clear()           # every stored gain is now an estimate
        for kk in (0, 1):       # this site's costs changed: force re-evaluation
            est.pop((j, kk), None)
    return d, dict(trace=trace, evaluations=tr.n_eval, spent=spent, Q_train=tr.Q(d), unspent=budget - spent)


def relocate(tr: Trainer, d0, budget, Q_ref, delta=0.0, max_passes=20, cand_limit=None):
    c, fp = tr.c, tr.fp
    lim, el = _limits(c, fp), _eligible(c, fp)
    d = np.asarray(d0).copy()
    q = tr.Q(d)
    Qreq = (1 - delta) * Q_ref
    pa = lambda x: float(tr.pop[tr.covered(x)].sum()) / tr.ptot
    cur_pa = pa(d)
    moves = []
    for _ in range(max_passes):
        best = None
        cov = tr.covered(d)
        opened = np.nonzero(d.sum(1) > 0)[0]
        unopened = np.nonzero(d.sum(1) == 0)[0]
        # quick accessibility screen (exact PA recomputed below)
        for j in opened:
            cfg = d[j].copy()
            dj = d.copy(); dj[j] = 0
            covj = tr.covered(dj)
            base = float(tr.pop[covj].sum()) / tr.ptot
            gains = []
            for a in unopened:
                if lim[a] < cfg.sum() or (cfg[0] and not el[a, 0]) or (cfg[1] and not el[a, 1]):
                    continue
                r = tr.reach[a]
                newpa = base + float(tr.pop[r[~covj[r]]].sum()) / tr.ptot
                if newpa > cur_pa + 1e-12:
                    gains.append((newpa, a))
            gains.sort(reverse=True)
            for newpa, a in gains[:cand_limit] if cand_limit else gains:
                if best is not None and newpa <= best[0]:
                    break
                nd = dj.copy(); nd[a] = cfg
                if E.design_cost(c, nd, fp) > budget + 1e-9:
                    continue
                qn = tr.Q(nd)
                if qn >= Qreq - 1e-6:
                    best = (newpa, j, a, qn, nd)
                    break
        if best is None:
            break
        cur_pa, j, a, q, d = best[0], best[1], best[2], best[3], best[4]
        moves.append(dict(from_site=int(j), to_site=int(a), PA15=cur_pa, Q_train=q))
    return d, dict(moves=moves, Q_train=q, PA15=cur_pa, evaluations=tr.n_eval)
