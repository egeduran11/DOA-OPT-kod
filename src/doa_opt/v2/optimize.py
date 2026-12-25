"""V2 investment optimisation algorithms. All return a design (n_sites, 2) of machine counts that satisfies
budget, eligibility, site limits and incumbent preservation (checked by evaluate.check_feasible).

Actions: A open a new site (first machine), B add a machine at an open site, C convert manual -> auto at a
site with incumbent manual machines. Optimisers see ONLY training information (nominal or training
scenarios); the holdout set lives in evaluate.py and is never passed here.

Exactness: only `mclp_milp`, `v1_milp` and `exact_small_behaviour` can certify optimality, each for its OWN
(simplified) objective. Greedy methods carry no certificate.
"""
from __future__ import annotations

import heapq
import itertools
import time

import numpy as np

from .behaviour import simulate, site_capacity
from .evaluate import design_cost, check_feasible, DAYS
from .params import BehaviourParams, DemandParams, FacilityParams

K = ('auto', 'manual')


def _limits(case, fp):
    n0 = case.incumbent()
    lim = np.floor(case.sites.max_machines.values * fp.max_machines_scale).astype(int)
    return np.maximum(lim, n0.sum(axis=1))


def _eligible(case, fp):
    s = case.sites
    return np.c_[s.auto_eligible.values & fp.allow_auto, s.manual_eligible.values & fp.allow_manual]


def action_cost(case, design, j, k, fp):
    """Incremental cost of adding one machine of type k at site j to `design`."""
    new = design.copy()
    new[j, k] += 1
    return design_cost(case, new, fp) - design_cost(case, design, fp)


def feasible_actions(case, design, fp, budget, spent=None):
    spent = design_cost(case, design, fp) if spent is None else spent
    lim = _limits(case, fp)
    el = _eligible(case, fp)
    out = []
    room = design.sum(axis=1) < lim
    for j in np.nonzero(room)[0]:
        for k in (0, 1):
            if el[j, k]:
                c = action_cost(case, design, j, k, fp)
                if spent + c <= budget + 1e-9:
                    out.append((j, k, c))
    return out


def served_total(case, design, D, bp, fp, w):
    r = simulate(case, design, D, bp, fp)
    return float((r['served_cell'] * w).sum()), r


# ---------------------------------------------------------------------------------------------- baselines
def random_feasible(case, fp, budget, seed=0, **_):
    rng = np.random.default_rng(seed)
    d = case.incumbent().copy()
    spent = 0.0
    while True:
        acts = feasible_actions(case, d, fp, budget, spent)
        if not acts:
            return d, dict(method='random_feasible', seed=seed)
        j, k, c = acts[rng.integers(len(acts))]
        d[j, k] += 1
        spent += c


def density_placement(case, fp, budget, tau_min=15.0, **_):
    """Rank sites by resident population within tau walking minutes; one machine per site (automated if
    eligible, else manual) in rank order while affordable."""
    bp = BehaviourParams(mode='walk')
    t = case.travel_minutes(bp)
    m = t <= tau_min
    catch = np.bincount(case.ps[m], case.cells['pop'].values[case.pc[m]], minlength=case.n_sites)
    d = case.incumbent().copy()
    el = _eligible(case, fp)
    spent = 0.0
    for j in np.argsort(-catch, kind='stable'):
        if d[j].sum() > 0:
            continue
        k = 0 if el[j, 0] else (1 if el[j, 1] else None)
        if k is None:
            continue
        c = action_cost(case, d, j, k, fp)
        if spent + c <= budget + 1e-9:
            d[j, k] += 1
            spent += c
    return d, dict(method='density_placement', tau_min=tau_min)


def mclp_milp(case, fp, budget, dp=None, tau_min=15.0, time_limit=60.0, **_):
    """Classical budgeted maximal covering (Church & ReVelle 1974 family): cover a cell if an open site lies
    within tau walking minutes; weight = annual potential demand. Opening uses the cheapest eligible type.
    Exact HiGHS MILP for THIS objective (certificate reported)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix, vstack
    dp = dp or DemandParams()
    w = (case.demand(dp) * DAYS[None, :]).sum(axis=1)
    bp = BehaviourParams(mode='walk')
    t = case.travel_minutes(bp)
    el = _eligible(case, fp)
    n0 = case.incumbent()
    open0 = n0.sum(axis=1) > 0
    cost = np.full(case.n_sites, np.inf)
    ktype = np.full(case.n_sites, -1)
    for j in range(case.n_sites):
        for k in (1, 0):   # prefer cheaper manual if eligible
            if el[j, k]:
                d = n0.copy()
                d[j, k] += 1
                c = design_cost(case, d, fp)
                if c < cost[j]:
                    cost[j], ktype[j] = c, k
    cost[open0] = 0.0
    usable = np.isfinite(cost)
    m = (t <= tau_min) & usable[case.ps]
    ns, nc = case.n_sites, case.n_cells
    rows = case.pc[m]
    cols = case.ps[m]
    A1 = coo_matrix((np.r_[-np.ones(len(rows)), np.ones(nc)], (np.r_[rows, np.arange(nc)], np.r_[cols, ns + np.arange(nc)])), shape=(nc, ns + nc))
    A2 = coo_matrix((np.where(usable, cost, 0.0), (np.zeros(ns, int), np.arange(ns))), shape=(1, ns + nc))
    lb = np.zeros(ns + nc)
    ub = np.r_[usable.astype(float), np.ones(nc)]
    lb[:ns][open0] = 1.0
    t0 = time.perf_counter()
    res = milp(np.r_[np.zeros(ns), -w], constraints=LinearConstraint(vstack([A1, A2]).tocsr(), np.r_[np.full(nc, -np.inf), -np.inf], np.r_[np.zeros(nc), budget]),
               integrality=np.r_[np.ones(ns), np.zeros(nc)], bounds=Bounds(lb, ub), options=dict(time_limit=time_limit, mip_rel_gap=1e-6))
    rt = time.perf_counter() - t0
    d = n0.copy()
    info = dict(method='mclp_milp', tau_min=tau_min, runtime=rt, status={0: 'optimal', 1: 'time_limit'}.get(res.status, 'error'),
                proven_optimal=res.status == 0)
    if res.x is not None:
        x = res.x[:ns] > 0.5
        for j in np.nonzero(x & ~open0)[0]:
            d[j, ktype[j]] += 1
        obj = float(w[res.x[ns:] > 0.5].sum())
        info.update(objective=obj, bound=float(-res.mip_dual_bound), gap=float((-res.mip_dual_bound - obj) / max(obj, 1e-9)))
    return d, info


def v1_milp(case, fp, budget, dp=None, tau_min=15.0, months=(0, 3, 7, 9), time_limit=120.0, lam=0.0, **_):
    """V1 heterogeneous capacitated model (doa_opt.v1, unchanged) applied to real Antalya data: one facility
    (one machine) per site, accessibility = walking time <= tau, scenarios = representative months
    (weights = days), idealised splittable allocation. Incumbent sites are kept open by fixing x."""
    from ..v1.instance import Instance
    from ..v1 import milp as v1m
    dp = dp or DemandParams()
    D = case.demand(dp, months)
    bp = BehaviourParams(mode='walk')
    t = case.travel_minutes(bp)
    el = _eligible(case, fp)
    n0 = case.incumbent()
    open0 = n0.sum(axis=1) > 0
    a = np.zeros((case.n_cells, case.n_sites, 2), bool)
    m = t <= tau_min
    a[case.pc[m], case.ps[m], :] = True
    c = np.zeros((case.n_sites, 2))
    for k, name in enumerate(K):
        c[:, k] = fp.site_cost[name] + fp.new_machine_cost(name)
    c[open0] = 0.0
    q = np.c_[np.full(case.n_sites, fp.capacity_day('auto')), np.full(case.n_sites, fp.capacity_day('manual'))]
    e = el.copy()
    # incumbent sites: allow only their own type at zero cost (kept open via a large budget-neutral choice)
    e[open0, 1] = False
    e[open0, 0] = True
    p = DAYS[list(months)] / DAYS[list(months)].sum()
    inst = Instance(name='antalya-v1', types=K, w=D, c=c, q=q, a=a, e=e, p=p, budget=budget)
    r = v1m.solve(inst, lam, time_limit=time_limit, mip_rel_gap=1e-4)
    d = n0.copy()
    if r.assign is not None:
        for j, k in enumerate(r.assign):
            if k >= 0 and not open0[j]:
                d[j, k] += 1
    info = dict(method='v1_milp', status=r.status, proven_optimal=r.proven_optimal, objective=r.objective, bound=r.bound,
                gap=r.gap, runtime=r.runtime, n_vars=r.n_vars, months=list(months), tau_min=tau_min,
                note='objective = V1 idealised service fraction (planner allocation), not the behavioural model; '
                     'incumbent sites may be re-selected at zero cost but not removed')
    # V1 cannot force incumbents open; they are re-added here (preservation)
    return d, info


# ---------------------------------------------------------------------------------------------- greedy family
def net_decay_greedy(case, fp, budget, dp=None, bp=None, **_):
    """Network-distance marginal-benefit greedy (lazy) for the uncapacitated nearest-site decay objective
    f(S) = sum_i D_i p_max exp(-beta t_i(S)). f is a facility-location (max of weights) function, hence
    monotone submodular, so lazy evaluation reproduces plain greedy exactly. Capacity and behavioural
    competition are ignored when choosing; one machine (cheapest eligible type) per opened site."""
    dp = dp or DemandParams()
    bp = bp or BehaviourParams(model='decay')
    w = (case.demand(dp) * DAYS[None, :]).sum(axis=1)
    t = case.travel_minutes(bp)
    val = np.where(np.isfinite(t), bp.p_max * np.exp(-bp.beta * t), 0.0)
    order = np.argsort(case.ps, kind='stable')
    starts = np.searchsorted(case.ps[order], np.arange(case.n_sites + 1))
    d = case.incumbent().copy()
    best = np.zeros(case.n_cells)
    for j in np.nonzero(d.sum(axis=1) > 0)[0]:
        sl = order[starts[j]:starts[j + 1]]
        np.maximum.at(best, case.pc[sl], val[sl])
    el = _eligible(case, fp)
    spent = 0.0

    def gain(j):
        sl = order[starts[j]:starts[j + 1]]
        return float((w[case.pc[sl]] * np.maximum(val[sl] - best[case.pc[sl]], 0)).sum())

    def kc(j):
        opts = [(action_cost(case, d, j, k, fp), k) for k in (1, 0) if el[j, k]]
        return min(opts) if opts else (np.inf, None)
    heap = []
    for j in range(case.n_sites):
        if d[j].sum() == 0:
            c, k = kc(j)
            if k is not None:
                heap.append((-gain(j) / c, j))
    heapq.heapify(heap)
    steps = 0
    while heap:
        negr, j = heapq.heappop(heap)
        c, k = kc(j)
        if spent + c > budget + 1e-9:
            continue
        g = gain(j)
        if heap and g / c < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g / c, j))
            continue
        if g <= 0:
            break
        d[j, k] += 1
        spent += c
        sl = order[starts[j]:starts[j + 1]]
        np.maximum.at(best, case.pc[sl], val[sl])
        steps += 1
    return d, dict(method='net_decay_greedy', steps=steps)


def behaviour_greedy(case, fp, budget, dp=None, bp=None, months=tuple(range(12)), district_floor=0.0, max_eval=None,
                     progress=None, **_):
    """System-wide marginal-benefit greedy under the full behavioural + capacity simulation (training
    parameters): repeatedly take the action (open site / add machine) with the largest
    DeltaQ(action | S) / cost. Uses lazy re-evaluation of stale gains. Because the behavioural objective is
    NOT guaranteed submodular (capacity, cannibalisation), lazy evaluation is a heuristic acceleration, not
    an exactness-preserving one; final designs carry no optimality certificate.

    district_floor > 0: phase 1 greedily reduces the total district deficit
    sum_d max(0, floor*D_d - Q_d) per unit cost; phase 2 maximises Q. If phase 1 ends with a positive deficit
    the floor is reported INFEASIBLE under this budget (minimum achieved deficit reported; not certified)."""
    dp = dp or DemandParams()
    bp = bp or BehaviourParams()
    D = case.demand(dp, months)
    w = DAYS[list(months)][None, :]
    d = case.incumbent().copy()
    spent = 0.0
    districts = case.cells.district.values
    dn = sorted(set(districts))
    Dd = np.array([(D[districts == x] * w).sum() for x in dn])
    didx = np.searchsorted(dn, districts)
    t0 = time.perf_counter()
    n_eval = 0

    def score(design, phase):
        nonlocal n_eval
        n_eval += 1
        r = simulate(case, design, D, bp, fp)
        served = (r['served_cell'] * w).sum(axis=1)
        Q = float(served.sum())
        if phase == 1:
            Qd = np.bincount(didx, served, minlength=len(dn))
            return -float(np.maximum(district_floor * Dd - Qd, 0).sum()), Q
        return Q, Q

    trace = []
    phases = [1, 2] if district_floor > 0 else [2]
    floor_info = None
    for phase in phases:
        cur, curQ = score(d, phase)
        heap = []
        for j, k, c in feasible_actions(case, d, fp, budget, spent):
            nd = d.copy()
            nd[j, k] += 1
            s, _ = score(nd, phase)
            heapq.heappush(heap, (-(s - cur) / c, j, k))
        stamp = {}
        it = 0
        while heap:
            negr, j, k = heapq.heappop(heap)
            lim = _limits(case, fp)
            if d[j].sum() >= lim[j]:
                continue
            c = action_cost(case, d, j, k, fp)
            if spent + c > budget + 1e-9:
                continue
            if stamp.get((j, k)) != it:          # stale -> re-evaluate
                nd = d.copy()
                nd[j, k] += 1
                s, _ = score(nd, phase)
                stamp[(j, k)] = it
                g = s - cur
                if heap and g / c < -heap[0][0] - 1e-12:
                    heapq.heappush(heap, (-g / c, j, k))
                    continue
            else:
                nd = d.copy()
                nd[j, k] += 1
                s, _ = score(nd, phase)
                g = s - cur
            if g <= 1e-9:
                if phase == 1 and cur < 0:
                    continue
                break
            d = nd
            spent += c
            cur, curQ = score(d, phase)
            it += 1
            trace.append(dict(step=len(trace) + 1, phase=phase, site=int(j), type=K[k], cost=c, spent=spent, gain=g,
                              objective=cur, Q=curQ))
            if progress:
                progress(dict(step=len(trace), spent=spent, Q=curQ))
            if phase == 1 and cur >= -1e-9:
                break
            # re-insert this site's actions (machine count changed)
            for kk in (0, 1):
                heapq.heappush(heap, (-np.inf, j, kk))
            if max_eval and n_eval > max_eval:
                break
        if phase == 1:
            floor_info = dict(floor=district_floor, feasible=cur >= -1e-9, min_deficit_containers_year=-cur,
                              deficit_districts=[dn[i] for i in np.nonzero(district_floor * Dd - np.bincount(didx, (simulate(case, d, D, bp, fp)['served_cell'] * w).sum(axis=1), minlength=len(dn)) > 1e-6)[0]])
    return d, dict(method='behaviour_greedy' + ('_floor' if district_floor > 0 else ''), evaluations=n_eval,
                   runtime=time.perf_counter() - t0, steps=len(trace), trace=trace, floor=floor_info,
                   months=list(months), training_model=bp.model)


def exact_small_behaviour(case, fp, budget, dp=None, bp=None, months=tuple(range(12)), max_designs=200000, **_):
    """Exhaustive optimum of the TRAINING behavioural objective over all feasible designs - only for tiny
    cases (validation of the greedy). Certificate: exhaustive enumeration."""
    dp = dp or DemandParams()
    bp = bp or BehaviourParams()
    D = case.demand(dp, months)
    w = DAYS[list(months)][None, :]
    lim = _limits(case, fp)
    el = _eligible(case, fp)
    n0 = case.incumbent()
    opts = []
    for j in range(case.n_sites):
        o = []
        for a in range(lim[j] + 1):
            for m_ in range(lim[j] + 1 - a):
                if (a > n0[j, 0] and not el[j, 0]) or (m_ > n0[j, 1] and not el[j, 1]):
                    continue
                if a < n0[j, 0] or a + m_ < n0[j].sum():
                    continue
                o.append((a, m_))
        opts.append(o)
    total = int(np.prod([len(o) for o in opts], dtype=float))
    if total > max_designs:
        raise ValueError(f'{total} designs exceed max_designs={max_designs}')
    best, bestQ, n = None, -1.0, 0
    for combo in itertools.product(*opts):
        dd = np.array(combo)
        if design_cost(case, dd, fp) > budget + 1e-9:
            continue
        n += 1
        Q = float((simulate(case, dd, D, bp, fp)['served_cell'] * w).sum())
        if Q > bestQ + 1e-9:
            best, bestQ = dd, Q
    return best, dict(method='exact_small_behaviour', objective=bestQ, designs_evaluated=n, proven_optimal=True)


ALGORITHMS = {
    'random_feasible': random_feasible,
    'density_placement': density_placement,
    'mclp_milp': mclp_milp,
    'v1_milp': v1_milp,
    'net_decay_greedy': net_decay_greedy,
    'behaviour_greedy': behaviour_greedy,
    'behaviour_greedy_floor': lambda case, fp, budget, **kw: behaviour_greedy(case, fp, budget, **{**kw, 'district_floor': kw.get('district_floor') or 0.1}),
}
