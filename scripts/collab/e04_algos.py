"""E04: numerically stabilised individual greedy (G1), site-bundle greedy (G2), local search (G3/G4 = G1/G2 + LS),
capacity-first placement (G5). Experimental module (not in src/). All rules as in E04_PREREGISTRATION.json.

Objective: F(S) = (1/n) sum_s sum_{c,m} w_m served_{c,m}(S; theta_s), w_m = days_m, rounded with math.fsum.
Tie rule: ratios within rel. 1e-9 of the best are ties; then larger DeltaF (rel. 1e-9), then site_id string,
then fewer automated units, then fewer units. Local-search acceptance: F_new > F_old (1 + 1e-7).
Greenfield only (case.incumbent() is zero); an initial design can be supplied (modularity for E05).
"""
from __future__ import annotations
import math, time
import numpy as np
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import simulate, site_capacity
from doa_opt.v2.params import DemandParams, BehaviourParams, FacilityParams

RTOL = 1e-9
LS_TOL = 1e-7


class StableObjective:
    def __init__(self, case, fp, scenarios, months=tuple(range(12))):
        self.case, self.fp = case, fp
        self.months = tuple(months)
        self.w = E.DAYS[list(months)][None, :]
        self.items = [(case.demand(s['dp'], months), s['bp']) for s in scenarios]
        self.n_eval = 0
        self.cache = {}

    def __call__(self, d):
        key = np.asarray(d, dtype=np.int16).tobytes()
        if key in self.cache:
            return self.cache[key]
        self.n_eval += 1
        tot = []
        for D, bp in self.items:
            r = simulate(self.case, d, D, bp, self.fp)
            tot.append(math.fsum((r['served_cell'] * self.w).ravel()))
        v = math.fsum(tot) / len(self.items)
        self.cache[key] = v
        return v


def _limits(case, fp):
    s = case.sites
    lim = s.max_machines.values.astype(int)
    ea = s.auto_eligible.values & fp.allow_auto
    em = s.manual_eligible.values & fp.allow_manual
    return lim, ea, em


def increments(case, fp, d, j, bundle):
    lim, ea, em = _limits(case, fp)
    r = lim[j] - d[j].sum()
    out = []
    if r <= 0:
        return out
    if not bundle:
        if ea[j]: out.append((1, 0))
        if em[j]: out.append((0, 1))
        return out
    for da in range(0, r + 1):
        for dm in range(0, r + 1 - da):
            if da + dm == 0 or (da and not ea[j]) or (dm and not em[j]):
                continue
            out.append((da, dm))
    return out


class _Chooser:
    """deterministic, permutation-invariant choice among (ratio, dF, site_id, da, dm) candidates."""
    def __init__(self, case):
        self.sid = case.sites.site_id.astype(str).values

    def pick(self, cands):
        # cands: list of (ratio, dF, j, da, dm)
        best_r = max(c[0] for c in cands)
        tie = [c for c in cands if c[0] >= best_r - RTOL * abs(best_r)]
        best_f = max(c[1] for c in tie)
        tie = [c for c in tie if c[1] >= best_f - RTOL * abs(best_f)]
        tie.sort(key=lambda c: (self.sid[c[2]], c[3], c[3] + c[4]))
        return tie[0], len(tie)


def greedy(case, fp, budget, obj, bundle=False, lazy=False, init=None, record_bar=False):
    """G1 (bundle=False) / G2 (bundle=True). Non-lazy: every feasible action evaluated at every step."""
    t0 = time.perf_counter()
    d = (np.zeros((case.n_sites, 2), int) if init is None else np.asarray(init).copy())
    base_cost = E.design_cost(case, d, fp) if init is not None else 0.0
    ch = _Chooser(case)
    cur = obj(d)
    est = {}                          # (j, da, dm) -> (ratio, dF) possibly stale
    fresh = set()
    trace = []
    while True:
        spent = E.design_cost(case, d, fp)
        acts = []
        for j in range(case.n_sites):
            for (da, dm) in increments(case, fp, d, j, bundle):
                nd = d.copy(); nd[j, 0] += da; nd[j, 1] += dm
                dc = E.design_cost(case, nd, fp) - spent
                if spent + dc <= budget + 1e-9 and dc > 0:
                    acts.append((j, da, dm, dc))
        if not acts:
            break

        def evaluate(a):
            j, da, dm, dc = a
            nd = d.copy(); nd[j, 0] += da; nd[j, 1] += dm
            g = obj(nd) - cur
            est[(j, da, dm)] = (g / dc, g)
            fresh.add((j, da, dm))

        if not lazy:
            for a in acts:
                evaluate(a)
        else:
            for a in acts:
                if (a[0], a[1], a[2]) not in est:
                    est[(a[0], a[1], a[2])] = (np.inf, np.inf)
            while True:            # refresh the best stored estimate until it is fresh
                a = max(acts, key=lambda x: est[(x[0], x[1], x[2])][0])
                if (a[0], a[1], a[2]) in fresh:
                    break
                evaluate(a)
            while True:            # make the whole tie band fresh
                top = max(est[(x[0], x[1], x[2])][0] for x in acts if (x[0], x[1], x[2]) in fresh)
                stale = [x for x in acts if (x[0], x[1], x[2]) not in fresh and est[(x[0], x[1], x[2])][0] >= top - RTOL * abs(top)]
                if not stale:
                    break
                for x in stale:
                    evaluate(x)
        cands = [(est[(a[0], a[1], a[2])][0], est[(a[0], a[1], a[2])][1], a[0], a[1], a[2]) for a in acts if (a[0], a[1], a[2]) in fresh]
        (r, g, j, da, dm), n_tie = ch.pick(cands)
        rec = dict(step=len(trace) + 1, site=int(j), da=int(da), dm=int(dm), ratio=r, dF=g, ties=n_tie, new_site=bool(d[j].sum() == 0))
        if record_bar and not lazy:
            singles = [c[0] for c in cands if c[3] + c[4] == 1]
            if bundle:
                rec['BAR'] = (max(c[0] for c in cands) / max(singles)) if singles and max(singles) > 0 else None
        trace.append(rec)
        if g <= 1e-9 * max(1.0, abs(cur)):
            trace[-1]['stopped'] = True
            break
        d[j, 0] += da; d[j, 1] += dm
        cur = obj(d)
        fresh = set()
        for k in list(est):
            if k[0] == j:
                est.pop(k)
    return d, dict(trace=trace, F=cur, evaluations=obj.n_eval, runtime=time.perf_counter() - t0,
                   spent=E.design_cost(case, d, fp))


def bar_along(case, fp, budget, obj, trace):
    """BAR(S) at every state of a recorded trajectory: max bundle ratio / max single-machine ratio (all fresh)."""
    d = np.zeros((case.n_sites, 2), int)
    out = []
    for t in trace + [None]:
        spent = E.design_cost(case, d, fp); cur = obj(d)
        rs, rb = [], []
        for j in range(case.n_sites):
            for (da, dm) in increments(case, fp, d, j, True):
                nd = d.copy(); nd[j, 0] += da; nd[j, 1] += dm
                dc = E.design_cost(case, nd, fp) - spent
                if spent + dc > budget + 1e-9 or dc <= 0:
                    continue
                r = (obj(nd) - cur) / dc
                rb.append(r)
                if da + dm == 1:
                    rs.append(r)
        if rs and max(rs) > 0:
            out.append(dict(step=len(out) + 1, BAR=max(rb) / max(rs), best_single=max(rs), best_bundle=max(rb)))
        if t is None or t.get('stopped'):
            break
        if 'da' in t:
            d[t['site'], 0] += t['da']; d[t['site'], 1] += t['dm']
        else:
            d[t['site'], 0 if t['type'] == 'auto' else 1] += 1
    return out


def feasible(case, fp, d, budget):
    lim, ea, em = _limits(case, fp)
    return (np.all(d >= 0) and np.all(d.sum(1) <= lim) and np.all((d[:, 0] == 0) | ea) and np.all((d[:, 1] == 0) | em)
            and E.design_cost(case, d, fp) <= budget + 1e-9)


def local_search(case, fp, budget, obj, d0, max_evals=None, proxy=None, top_k=5, moves=('R', 'X', 'C')):
    """best-improvement local search. proxy (callable) screens destination sites for R/X moves (real geography)."""
    t0 = time.perf_counter()
    d = np.asarray(d0).copy()
    lim, ea, em = _limits(case, fp)
    cur = obj(d)
    start_evals = obj.n_eval
    log = []
    sid = case.sites.site_id.astype(str).values

    def budget_left():
        return max_evals is None or obj.n_eval - start_evals < max_evals

    improved = True
    while improved and budget_left():
        improved = False
        best = None
        opened = [j for j in range(case.n_sites) if d[j].sum() > 0]
        closed = [j for j in range(case.n_sites) if d[j].sum() == 0]
        cand = []
        if 'R' in moves:
            for j in opened:
                cfg = d[j].copy()
                dests = [a for a in closed if lim[a] >= cfg.sum() and (cfg[0] == 0 or ea[a]) and (cfg[1] == 0 or em[a])]
                if proxy is not None and len(dests) > top_k:
                    base = d.copy(); base[j] = 0
                    pv = []
                    for a in dests:
                        nd = base.copy(); nd[a] = cfg; pv.append((proxy(nd), sid[a], a))
                    pv.sort(key=lambda x: (-x[0], x[1])); dests = [x[2] for x in pv[:top_k]]
                for a in dests:
                    nd = d.copy(); nd[j] = 0; nd[a] = cfg; cand.append(('R', j, a, nd))
        if 'X' in moves:
            for j in opened:
                for k in (0, 1):
                    if d[j, k] == 0:
                        continue
                    dests = [a for a in range(case.n_sites) if a != j and d[a].sum() < lim[a] and (ea[a] if k == 0 else em[a])]
                    if proxy is not None and len(dests) > top_k:
                        pv = []
                        for a in dests:
                            nd = d.copy(); nd[j, k] -= 1; nd[a, k] += 1; pv.append((proxy(nd), sid[a], a))
                        pv.sort(key=lambda x: (-x[0], x[1])); dests = [x[2] for x in pv[:top_k]]
                    for a in dests:
                        nd = d.copy(); nd[j, k] -= 1; nd[a, k] += 1; cand.append(('X', j, a, nd))
        if 'C' in moves:
            for j in opened:
                for na in range(lim[j] + 1):
                    for nm in range(lim[j] + 1 - na):
                        if (na and not ea[j]) or (nm and not em[j]) or (na, nm) == tuple(d[j]):
                            continue
                        nd = d.copy(); nd[j] = (na, nm); cand.append(('C', j, j, nd))
        for mv, j, a, nd in cand:
            if not budget_left():
                break
            if not feasible(case, fp, nd, budget):
                continue
            v = obj(nd)
            if v > cur * (1 + LS_TOL) and (best is None or v > best[0] * (1 + 1e-12) or (abs(v - best[0]) <= 1e-12 * abs(v) and (sid[j], sid[a]) < (sid[best[2]], sid[best[3]]))):
                best = (v, mv, j, a, nd)
        if best is not None:
            log.append(dict(move=best[1], frm=int(best[2]), to=int(best[3]), F_before=cur, F_after=best[0]))
            cur, d = best[0], best[4]
            improved = True
    return d, dict(F=cur, moves=log, ls_evaluations=obj.n_eval - start_evals, runtime=time.perf_counter() - t0,
                   stopped_by_cap=not budget_left())


def capacity_first(case, fp, budget, obj, kstar_fn, proxy=None, top_k=10):
    """G5: exact capacity-optimal configuration multiset (DP), placed sequentially by best DeltaF, largest items first."""
    t0 = time.perf_counter()
    K, plan = kstar_fn(case, fp, budget)
    s = case.sites
    items = []
    for p in plan:
        cls = (s.max_machines.values == p['max_machines']) & (s.auto_eligible.values == p['auto_eligible']) & (s.manual_eligible.values == p['manual_eligible'])
        for cfg, cnt in p['configs'].items():
            a, m = int(cfg.split('A')[0]), int(cfg.split('+')[1][:-1])
            items += [(a, m, cls)] * cnt
    items.sort(key=lambda x: -(x[0] * fp.capacity_day('auto') + x[1] * fp.capacity_day('manual')))
    d = np.zeros((case.n_sites, 2), int)
    sid = s.site_id.astype(str).values
    cur = obj(d)
    for a, m, cls in items:
        cands = [j for j in np.nonzero(cls)[0] if d[j].sum() == 0]
        if proxy is not None and len(cands) > top_k:
            pv = []
            for j in cands:
                nd = d.copy(); nd[j] = (a, m); pv.append((proxy(nd), sid[j], j))
            pv.sort(key=lambda x: (-x[0], x[1])); cands = [x[2] for x in pv[:top_k]]
        best = None
        for j in cands:
            nd = d.copy(); nd[j] = (a, m); v = obj(nd)
            if best is None or v > best[0] * (1 + RTOL) or (abs(v - best[0]) <= RTOL * abs(v) and sid[j] < sid[best[1]]):
                best = (v, j)
        d[best[1]] = (a, m); cur = best[0]
    return d, dict(F=cur, Kstar_day=K, evaluations=obj.n_eval, runtime=time.perf_counter() - t0, spent=E.design_cost(case, d, fp))
