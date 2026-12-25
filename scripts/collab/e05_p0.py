"""E05 P0 correctness items (experimental copies only; src/ is NOT modified).

(1) saa_greedy_fixed: the original behaviour_greedy logic (as in e03_saa.saa_greedy) with ONE change: an action
    (j, k) is only pushed/accepted if site j is eligible for type k (auto_eligible & allow_auto / manual_eligible &
    allow_manual). In the original, after each accepted action both (j, 0) and (j, 1) are re-pushed with -inf and
    accepted without this check.
(2) 2x2 isolation of the G1 vs G0 gap:
      tie  in {orig: exact max ratio, ties -> smaller site index j, then auto before manual (heap key (-r, j, k));
               stable: E04 rule (rel. 1e-9 band, larger dF, site_id string, fewer auto, fewer units)}
      eval in {lazy, full}
    orig+lazy  = saa_greedy_fixed with the fsum objective (the original heap logic)
    orig+full  = full recomputation of every action at every step, orig tie rule
    stable+lazy= e04_algos.greedy(lazy=True)  (= G1 of E04)
    stable+full= e04_algos.greedy(lazy=False)
    G0 (reported separately) = saa_greedy with the plain-sum objective (E04's G0).
"""
from __future__ import annotations
import heapq, time
import numpy as np
from doa_opt.v2 import evaluate as E
from doa_opt.v2.optimize import feasible_actions, action_cost, _limits as _lim_src
from e04_algos import greedy, _limits, increments


def _elig(case, fp):
    lim, ea, em = _limits(case, fp)
    return lambda j, k: bool(ea[j]) if k == 0 else bool(em[j])


def saa_greedy_fixed(case, fp, budget, obj, init=None):
    ok = _elig(case, fp)
    d = (case.incumbent().copy() if init is None else np.asarray(init).copy())
    spent = E.design_cost(case, d, fp) if init is not None else 0.0
    t0 = time.perf_counter()
    cur = obj(d)
    heap = []
    for j, k, c in feasible_actions(case, d, fp, budget, spent):
        if not ok(j, k):
            continue
        nd = d.copy(); nd[j, k] += 1
        heapq.heappush(heap, (-(obj(nd) - cur) / c, j, k))
    stamp, it, trace = {}, 0, []
    lim = _lim_src(case, fp)
    while heap:
        negr, j, k = heapq.heappop(heap)
        if d[j].sum() >= lim[j] or not ok(j, k):
            continue
        c = action_cost(case, d, j, k, fp)
        if spent + c > budget + 1e-9:
            continue
        nd = d.copy(); nd[j, k] += 1
        g = obj(nd) - cur
        if stamp.get((j, k)) != it:
            stamp[(j, k)] = it
            if heap and g / c < -heap[0][0] - 1e-12:
                heapq.heappush(heap, (-g / c, j, k))
                continue
        if g <= 1e-9:
            break
        d = nd; spent += c; cur = obj(d); it += 1
        trace.append(dict(step=it, site=int(j), da=int(k == 0), dm=int(k == 1), ratio=g / c))
        for kk in (0, 1):
            if ok(j, kk):
                heapq.heappush(heap, (-np.inf, j, kk))
    return d, dict(trace=trace, F=cur, evaluations=obj.n_eval, runtime=time.perf_counter() - t0, spent=spent)


def greedy_orig_full(case, fp, budget, obj, init=None):
    """single-machine greedy, every action re-evaluated each step, exact max, ties -> (j, auto first)."""
    t0 = time.perf_counter()
    d = (np.zeros((case.n_sites, 2), int) if init is None else np.asarray(init).copy())
    cur = obj(d); trace = []
    while True:
        spent = E.design_cost(case, d, fp)
        best = None
        for j in range(case.n_sites):
            for (da, dm) in increments(case, fp, d, j, False):
                nd = d.copy(); nd[j, 0] += da; nd[j, 1] += dm
                dc = E.design_cost(case, nd, fp) - spent
                if dc <= 0 or spent + dc > budget + 1e-9:
                    continue
                g = obj(nd) - cur
                key = (-(g / dc), j, 0 if da else 1)
                if best is None or key < best[0]:
                    best = (key, g, j, da, dm)
        if best is None or best[1] <= 1e-9:
            break
        _, g, j, da, dm = best
        d[j, 0] += da; d[j, 1] += dm; cur = obj(d)
        trace.append(dict(step=len(trace) + 1, site=int(j), da=int(da), dm=int(dm), ratio=-best[0][0]))
    return d, dict(trace=trace, F=cur, evaluations=obj.n_eval, runtime=time.perf_counter() - t0, spent=E.design_cost(case, d, fp))


def run_cell(case, fp, budget, obj, tie, lazy, init=None):
    if tie == 'orig':
        return saa_greedy_fixed(case, fp, budget, obj, init) if lazy else greedy_orig_full(case, fp, budget, obj, init)
    return greedy(case, fp, budget, obj, bundle=False, lazy=lazy, init=init)


def seq(trace):
    return [(t['site'], t['da'], t['dm']) if 'da' in t else (t['site'], int(t['type'] == 'auto'), int(t['type'] == 'manual')) for t in trace if not t.get('stopped')]


def first_divergence(a, b):
    a, b = seq(a), seq(b)
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i + 1
    return None if len(a) == len(b) else min(len(a), len(b)) + 1
