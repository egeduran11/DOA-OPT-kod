"""Configurable policy framework (V2.1).

A Policy is DATA: an objective, a set of training scenarios, constraints / operational targets and action
permissions. Any number of policies can be defined (dicts or JSON); the three reference configurations below are
research scenarios, not descriptions of actual Turkish institutional policy.

Optimiser (`policy_greedy`): lexicographic two-phase marginal-benefit greedy with lazy re-evaluation
(heuristic; no optimality certificate):
  phase 1  reduce the policy penalty  Pi(x) = sum_c pen_c(x)  (normalised constraint deficits, each in [0, 1]),
  phase 2  maximise the objective among actions that do not increase Pi.
The per-step trace records the chosen action, every objective/penalty component before and after, and the
best evaluated alternatives at selection time (their scores may be stale lazy upper estimates - flagged).

Constraint kinds
  pa              population share within `tau` walking minutes >= target           pen = max(0, target - share) / target
  district_floor  every district's served share >= floor                             pen = mean_d (max(0, floor - rate_d)/floor)^p
                  (p = 4: smooth surrogate of the max-min deficit; fixes V2.0's sum-of-deficits weakness, which spent
                  budget on large districts when the floor was infeasible)
  peak_util       peak-month load of every open site <= u_max * capacity              pen = sum_j overload_j / sum_j C_j
  every constraint has mode 'hard' (default; enters phase 1 and blocks penalty increases in phase 2) or 'report'
Objectives
  served          mean over training scenarios of containers served (training months, days-weighted)
"""
from __future__ import annotations

import copy
import heapq
import json
import time
from dataclasses import dataclass, field, asdict, replace

import numpy as np

from ..v2.behaviour import simulate, site_capacity
from ..v2.evaluate import DAYS, accessibility
from ..v2.optimize import K, _limits, action_cost, feasible_actions
from ..v2.params import BehaviourParams, DemandParams, FacilityParams

TRAIN_MONTHS = (1, 4, 7, 10)


@dataclass
class Policy:
    name: str
    description: str = ''
    origin: str = 'user'                                  # 'reference' (shipped) | 'user'
    objective: str = 'served'
    training: list = field(default_factory=lambda: [dict(year=2025, model='mnl', tourism_scale=1.0)])
    months: tuple = TRAIN_MONTHS
    constraints: list = field(default_factory=list)
    allow_types: tuple = ('auto', 'manual')
    max_new_sites: int | None = None

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d['months'] = tuple(d.get('months', TRAIN_MONTHS))
        d['allow_types'] = tuple(d.get('allow_types', ('auto', 'manual')))
        return Policy(**d)


REFERENCE_POLICIES = {
    'efficiency': Policy(
        'efficiency', 'Maximise system-wide containers served per unit budget (nominal 2025 demand, MNL training model).',
        origin='reference'),
    'accessibility': Policy(
        'accessibility', 'First reach >=50% residents within 15 walking minutes and a 10% served floor in every district '
        '(max-min surrogate), then maximise containers served.', origin='reference',
        constraints=[dict(kind='pa', tau=15, target=0.50), dict(kind='district_floor', floor=0.10, p=4)]),
    'future_readiness': Policy(
        'future_readiness', 'Maximise mean served volume over 2025/2027/2030 demand, both behaviour models and +-30% tourism, '
        'peak-month utilisation (u_max 0.9) reported, not enforced (infeasible in the capacity-bound regime). Evaluated by regret over future budgets.', origin='reference',
        training=[dict(year=y, model=m, tourism_scale=s) for y in (2025, 2030) for m in ('mnl', 'decay') for s in (0.7, 1.3)],
        constraints=[dict(kind='peak_util', u_max=0.9, mode='report')]),
}


class Scorer:
    """Evaluates objective + penalties of a design for one policy on prebuilt cases (one per demand year)."""

    def __init__(self, cases, policy: Policy, fp: FacilityParams, dp: DemandParams = None, bp: BehaviourParams = None):
        self.cases, self.policy, self.fp = cases, policy, fp
        self.dp, self.bp = dp or DemandParams(), bp or BehaviourParams()
        m = list(policy.months)
        self.w = DAYS[m][None, :]
        self.scen = []
        for tr in policy.training:
            case = cases[tr.get('year', 2025)]
            D = case.demand(replace(self.dp, tourism_scale=self.dp.tourism_scale * tr.get('tourism_scale', 1.0)), m)
            self.scen.append((case, D, replace(self.bp, model=tr.get('model', self.bp.model))))
        base = cases[policy.training[0].get('year', 2025)]
        self.base = base
        self.pop = base.cells['pop'].values
        dist = base.cells.district.values
        self.dn = sorted(set(dist))
        self.didx = np.searchsorted(self.dn, dist)
        self.n_eval = 0

    def __call__(self, design):
        self.n_eval += 1
        served_cell = np.zeros(self.base.n_cells)
        Dcell = np.zeros(self.base.n_cells)
        Q = 0.0
        peak_site = np.zeros(design.shape[0])
        cap = site_capacity(design, self.fp)
        for case, D, bp in self.scen:
            r = simulate(case, design, D, bp, self.fp)
            Q += float((r['served_cell'] * self.w).sum())
            if case is self.base:
                served_cell += (r['served_cell'] * self.w).sum(axis=1)
                Dcell += (D * self.w).sum(axis=1)
            peak_site = np.maximum(peak_site, r['served_site'].max(axis=1))   # peak training-month daily load
        n = len(self.scen)
        comp = dict(objective=Q / n)
        pen = 0.0
        for c in self.policy.constraints:
            if c['kind'] == 'pa':
                acc, _ = accessibility(self.base, design, taus=(c['tau'],))
                share = acc[f"pa_res_{c['tau']}"]
                p = max(0.0, c['target'] - share) / c['target']
                comp[f"pa{c['tau']}"] = share
            elif c['kind'] == 'district_floor':
                nb = max(sum(1 for s in self.scen if s[0] is self.base), 1)
                Qd = np.bincount(self.didx, served_cell / nb, minlength=len(self.dn))
                Dd = np.bincount(self.didx, Dcell / nb, minlength=len(self.dn))
                rate = np.divide(Qd, Dd, out=np.ones_like(Qd), where=Dd > 0)
                p = float(np.mean((np.maximum(c['floor'] - rate, 0) / c['floor']) ** c.get('p', 4)))
                comp['min_district_rate'] = float(rate[Dd > 0].min()) if (Dd > 0).any() else float('nan')
            elif c['kind'] == 'peak_util':
                # peak (max over training months and scenarios) served daily load vs u_max * capacity
                p = float(np.maximum(peak_site - c['u_max'] * cap, 0).sum()) / max(cap.sum(), 1e-9)
                comp['peak_overload_share'] = p
            else:
                raise ValueError(f"unknown constraint kind {c['kind']}")
            comp[f"pen_{c['kind']}"] = p
            if c.get('mode', 'hard') == 'hard':      # 'report': computed and shown, not optimised
                pen += p
        comp['penalty'] = pen
        return comp


def policy_greedy(cases, policy: Policy, fp: FacilityParams, budget, start=None, dp=None, bp=None, n_alternatives=3,
                  allowed_sites=None, max_eval=None, progress=None, tie_rules=('room', 'catchment')):
    """Spend `budget` (incremental, relative to `start`) under `policy`. Returns (design, info).

    Runs the lazy greedy once per tie-breaking rule and keeps the design with the best lexicographic training key
    (-penalty, objective). Ratio greedy under a budget can be trapped by indivisible costs (an unaffordable
    remainder); trying several deterministic tie rules is a cheap, documented mitigation, not a guarantee."""
    if isinstance(policy, dict):
        policy = Policy.from_dict(policy)
    best = None
    runs = []
    for tie in tie_rules:
        d, info = _policy_greedy_once(cases, policy, fp, budget, start, dp, bp, n_alternatives, allowed_sites, max_eval,
                                      progress, tie)
        runs.append(dict(tie_rule=tie, objective=info['final']['objective'], penalty=info['final']['penalty'], spent=info['spent'],
                         evaluations=info['evaluations']))
        k = (-round(info['final']['penalty'], 12), info['final']['objective'])
        if best is None or k > best[0]:
            best = (k, d, info)
    _, d, info = best
    info['tie_rule_runs'] = runs
    info['evaluations'] = sum(r['evaluations'] for r in runs)
    return d, info


def _policy_greedy_once(cases, policy, fp, budget, start, dp, bp, n_alternatives, allowed_sites, max_eval, progress, tie):
    case = cases[policy.training[0].get('year', 2025)]
    fp = replace(fp, allow_auto=fp.allow_auto and 'auto' in policy.allow_types,
                 allow_manual=fp.allow_manual and 'manual' in policy.allow_types)
    sc = Scorer(cases, policy, fp, dp, bp)
    d = (case.incumbent() if start is None else np.asarray(start)).copy()
    n_open0 = int((d.sum(axis=1) > 0).sum())
    spent = 0.0
    t0 = time.perf_counter()
    cur = sc(d)
    trace = []

    def key(c, phase):
        return -c['penalty'] if phase == 1 else c['objective']

    # deterministic tie-breaking: ratios are quantised to 9 significant digits (saturated sites yield identical
    # ratios up to float noise), ties broken by residents within 15 walking minutes of the site (heuristic).
    tw = case.travel_minutes(replace(sc.bp, mode='walk'))
    m15 = tw <= 15
    catch = np.bincount(case.ps[m15], case.cells['pop'].values[case.pc[m15]], minlength=case.n_sites)

    lim_all = _limits(case, fp)

    def q(x):
        return float(f'{x:.9g}')

    def k2(j, dd):                       # secondary (tie-breaking) key, larger is preferred
        if tie == 'room':
            return float((lim_all[j] - dd[j].sum()) * 1e9 + catch[j])
        return float(catch[j])

    phases = [1, 2] if policy.constraints else [2]
    for phase in phases:
        if phase == 1 and cur['penalty'] <= 1e-12:
            continue
        heap, cache = [], {}
        for j, k, c in feasible_actions(case, d, fp, budget, spent):
            if allowed_sites is not None and not allowed_sites[j]:
                continue
            nd = d.copy(); nd[j, k] += 1
            comp = sc(nd)
            cache[(j, k)] = comp
            heapq.heappush(heap, (-q((key(comp, phase) - key(cur, phase)) / c), -k2(j, d), j, k))
        stamp = {}
        it = 0
        while heap:
            negr, _, j, k = heapq.heappop(heap)
            if d[j].sum() >= _limits(case, fp)[j]:
                continue
            if policy.max_new_sites is not None and d[j].sum() == 0 and int((d.sum(axis=1) > 0).sum()) - n_open0 >= policy.max_new_sites:
                continue
            c = action_cost(case, d, j, k, fp)
            if spent + c > budget + 1e-9:
                continue
            if stamp.get((j, k)) != it:
                nd = d.copy(); nd[j, k] += 1
                comp = sc(nd); cache[(j, k)] = comp; stamp[(j, k)] = it
                g = key(comp, phase) - key(cur, phase)
                if phase == 2 and comp['penalty'] > cur['penalty'] + 1e-12:
                    continue                                    # would violate the policy's constraints further
                if heap and (q(g / c), k2(j, d)) < (-heap[0][0], -heap[0][1]):
                    heapq.heappush(heap, (-q(g / c), -k2(j, d), j, k))
                    continue
            comp = cache[(j, k)]
            g = key(comp, phase) - key(cur, phase)
            if g <= 1e-12:
                if phase == 1:
                    continue
                break
            alts = [dict(site=int(jj), type=K[kk], ratio_upper=float(-r), stale=stamp.get((jj, kk)) != it,
                         tie=abs(-r - q(g / c)) <= 1e-9 * max(1.0, abs(g / c)), tie_key=float(-cb))
                    for r, cb, jj, kk in heapq.nsmallest(n_alternatives, heap)]
            prev = cur
            d = d.copy(); d[j, k] += 1
            spent += c
            cur = comp
            it += 1
            trace.append(dict(step=len(trace) + 1, phase=phase, site=int(j), type=K[k], cost=float(c), spent=float(spent),
                              action='add_capacity' if d[j].sum() > 1 else 'open_site', gain=float(g), ratio=float(g / c),
                              catchment_15min=float(catch[j]),
                              before={kk: float(v) for kk, v in prev.items()}, after={kk: float(v) for kk, v in cur.items()},
                              alternatives=alts))
            if progress:
                progress(dict(step=len(trace), spent=spent, objective=cur['objective']))
            if phase == 1 and cur['penalty'] <= 1e-12:
                break
            for kk in (0, 1):
                heapq.heappush(heap, (-np.inf, -k2(j, d), j, kk))
            if max_eval and sc.n_eval > max_eval:
                break
    return d, dict(policy=asdict(policy), evaluations=sc.n_eval, runtime=time.perf_counter() - t0, spent=spent,
                   final=cur, constraints_met=cur['penalty'] <= 1e-9, trace=trace, tie_rule=tie,
                   certificate='none (heuristic lazy greedy)')
