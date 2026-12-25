"""E03: scenario-aware (SAA) version of behaviour_greedy and evaluation helpers.

saa_greedy reproduces doa_opt.v2.optimize.behaviour_greedy (lazy heap keyed (-ratio, j, k), stale re-evaluation,
same feasibility and cost functions) with ONE change: the score is
    F_hat(S) = (1/n) sum_s sum_{m in M} w_m Q_m(S; theta_s),   w_m = days_m * 365 / sum_{m in M} days_m.
With a single nominal scenario and M = (1,4,7,10) the decisions are identical to behaviour_greedy (verified).
"""
from __future__ import annotations
import heapq, time, json
from dataclasses import replace
import numpy as np
from doa_opt.v2 import evaluate as E
from doa_opt.v2.optimize import feasible_actions, action_cost, _limits
from doa_opt.v2.behaviour import simulate, site_capacity
from doa_opt.v2.params import BehaviourParams, DemandParams, FacilityParams

PRE = json.load(open('results/collaboration/E03/E03_PREREGISTRATION.json'))
M4, M12 = (1, 4, 7, 10), tuple(range(12))


def nominal():
    return [dict(id='nominal', bp=BehaviourParams(), dp=DemandParams())]


def training(seed, n):
    return E.sample_scenarios(seed, 16)[:n]


def _shift(seed, key, lo, hi):
    """Same stratified draw as sample_scenarios (MNL only), with one parameter moved outside the training range."""
    base = E.sample_scenarios(seed, 32, models=('mnl',))
    rng = np.random.default_rng(seed)
    keys = list(E.RANGES)
    U = np.stack([(rng.permutation(32) + rng.random(32)) / 32 for _ in keys], axis=1)   # identical U as inside sample_scenarios
    i = keys.index(key)
    out = []
    for s, sc in enumerate(base):
        v = lo + U[s, i] * (hi - lo)
        if key == 'alpha':
            out.append(dict(id=s, bp=sc['bp'], dp=replace(sc['dp'], alpha=v)))
        else:
            out.append(dict(id=s, bp=replace(sc['bp'], beta=v), dp=sc['dp']))
    return out


def eval_sets():
    ind = E.sample_scenarios(32001, 64)
    return dict(dev_mnl=[s for s in ind if s['bp'].model == 'mnl'], dev_decay=[s for s in ind if s['bp'].model == 'decay'],
                shift_low_demand=_shift(32101, 'alpha', 0.15, 0.40), shift_high_beta=_shift(32102, 'beta', 0.20, 0.40))


class Objective:
    def __init__(self, case, fp, scen, months, annualise=True):
        self.case, self.fp, self.months = case, fp, tuple(months)
        days = E.DAYS[list(months)]
        self.w = ((days * 365.0 / days.sum()) if annualise else days)[None, :]
        self.items = [(case.demand(s['dp'], months), s['bp']) for s in scen]
        self.n_eval = 0

    def __call__(self, d):
        self.n_eval += 1
        tot = 0.0
        for D, bp in self.items:
            tot += float((simulate(self.case, d, D, bp, self.fp)['served_cell'] * self.w).sum(axis=1).sum())   # same summation order as behaviour_greedy (float ties matter)
        return tot if len(self.items) == 1 else tot / len(self.items)


def saa_greedy(case, fp, budget, obj: Objective, record_af_steps=None):
    d = case.incumbent().copy()
    spent = 0.0
    t0 = time.perf_counter()
    cur = obj(d)
    heap = []
    for j, k, c in feasible_actions(case, d, fp, budget, spent):
        nd = d.copy(); nd[j, k] += 1
        heapq.heappush(heap, (-(obj(nd) - cur) / c, j, k))
    stamp, it, trace = {}, 0, []
    lim = _limits(case, fp)
    while heap:
        negr, j, k = heapq.heappop(heap)
        if d[j].sum() >= lim[j]:
            continue
        c = action_cost(case, d, j, k, fp)
        if spent + c > budget + 1e-9:
            continue
        nd = d.copy(); nd[j, k] += 1
        s = obj(nd)
        g = s - cur
        if stamp.get((j, k)) != it:
            stamp[(j, k)] = it
            if heap and g / c < -heap[0][0] - 1e-12:
                heapq.heappush(heap, (-g / c, j, k))
                continue
        if g <= 1e-9:
            break
        new_site = d[j].sum() == 0
        d = nd
        spent += c
        cur = obj(d)
        it += 1
        trace.append(dict(step=it, site=int(j), type='auto' if k == 0 else 'manual', cost=c, ratio=g / c, new_site=bool(new_site), spent=spent))
        for kk in (0, 1):
            heapq.heappush(heap, (-np.inf, j, kk))
    return d, dict(trace=trace, evaluations=obj.n_eval, spent=spent, runtime=time.perf_counter() - t0, F=cur)


def action_fraction(case, fp, budget, obj, trace, steps, eps_list=(0.001, 0.01, 0.05)):
    """AF_eps(t): fraction of feasible positive-gain actions within (1-eps) of the best ratio, all evaluated fresh,
    at the state BEFORE step t of a recorded trajectory; new-site and expansion actions reported separately."""
    d = case.incumbent().copy(); spent = 0.0
    out = []
    T = len(trace)
    want = sorted({t for t in steps if 1 <= t <= T} | {T})
    for t in range(1, T + 1):
        if t in want:
            cur = obj(d)
            rows = []
            for j, k, c in feasible_actions(case, d, fp, budget, spent):
                nd = d.copy(); nd[j, k] += 1
                rows.append(((obj(nd) - cur) / c, bool(d[j].sum() == 0)))
            r = np.array([x[0] for x in rows]); ns = np.array([x[1] for x in rows])
            pos = r > 1e-9 / 1.0
            rec = dict(step=t, n_actions=len(r), n_positive=int(pos.sum()))
            for name, mask in (('all', pos), ('new_site', pos & ns), ('expansion', pos & ~ns)):
                if mask.sum() == 0:
                    for e in eps_list: rec[f'AF_{name}_{e}'] = None
                    continue
                gs = r[mask].max()
                for e in eps_list:
                    rec[f'AF_{name}_{e}'] = float((r[mask] >= (1 - e) * gs).mean())
                rec[f'n_{name}'] = int(mask.sum())
            out.append(rec)
        tr = trace[t - 1]
        k = 0 if tr['type'] == 'auto' else 1
        spent += action_cost(case, d, tr['site'], k, fp)
        d[tr['site'], k] += 1
    return out
