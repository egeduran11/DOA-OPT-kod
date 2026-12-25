"""E05 policy building blocks (experimental; src/ untouched).

All budgets passed to these functions are TOTAL design_cost limits (cost of incumbent included); the policies work
with "cumulative new money" B_t and call them with C(S0) + B_t. Installed machines are never removed: every
extension search keeps d >= floor (the committed state).
"""
from __future__ import annotations
import time
import numpy as np
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import site_capacity
from e04_algos import _limits, increments, _Chooser, greedy, RTOL, LS_TOL


def feasible_floor(case, fp, d, budget, floor):
    lim, ea, em = _limits(case, fp)
    return (np.all(d >= floor) and np.all(d.sum(1) <= lim) and np.all((d[:, 0] == 0) | ea) and np.all((d[:, 1] == 0) | em)
            and E.design_cost(case, d, fp) <= budget + 1e-9)


def bundle_greedy(case, fp, budget, obj, init, cap=None, score='F', lazy=False):
    """site-bundle greedy (E04 G2 rule), optionally capped elementwise by `cap` (restricted sub-network search) and
    optionally driven by capacity (score='K': ratio = added daily capacity / cost, ties by dF). Full evaluation
    unless lazy (score='F' only). Returns (design, info)."""
    if cap is None and score == 'F':
        return greedy(case, fp, budget, obj, bundle=True, lazy=lazy, init=init)
    t0 = time.perf_counter()
    d = np.asarray(init).copy()
    ch = _Chooser(case)
    cur = obj(d)
    trace = []
    while True:
        spent = E.design_cost(case, d, fp)
        cands = []
        for j in range(case.n_sites):
            for (da, dm) in increments(case, fp, d, j, True):
                nd = d.copy(); nd[j, 0] += da; nd[j, 1] += dm
                if cap is not None and np.any(nd[j] > cap[j]):
                    continue
                dc = E.design_cost(case, nd, fp) - spent
                if dc <= 0 or spent + dc > budget + 1e-9:
                    continue
                if score == 'K':
                    dk = float(site_capacity(nd, fp).sum() - site_capacity(d, fp).sum())
                    cands.append([dk / dc, None, j, da, dm])
                else:
                    g = obj(nd) - cur
                    cands.append((g / dc, g, j, da, dm))
        if not cands:
            break
        if score == 'K':        # objective evaluated only inside the capacity tie band (dF breaks ties)
            top = max(x[0] for x in cands)
            band = [x for x in cands if x[0] >= top - RTOL * abs(top)]
            for x in band:
                nd = d.copy(); nd[x[2], 0] += x[3]; nd[x[2], 1] += x[4]; x[1] = obj(nd) - cur
            cands = [tuple(x) for x in band]
        (r, g, j, da, dm), nt = ch.pick(cands)
        if r <= 0 or (score == 'F' and g <= 1e-9 * max(1.0, abs(cur))):
            break
        d[j, 0] += da; d[j, 1] += dm; cur = obj(d)
        trace.append(dict(step=len(trace) + 1, site=int(j), da=int(da), dm=int(dm), ratio=r, dF=g, ties=nt))
    return d, dict(trace=trace, F=cur, evaluations=obj.n_eval, runtime=time.perf_counter() - t0, spent=E.design_cost(case, d, fp))


def ls_floor(case, fp, budget, obj, d0, floor, max_evals=None, proxy=None, top_k=5, moves=('R', 'X', 'C')):
    """E04 best-improvement local search restricted to d >= floor (committed machines never move)."""
    t0 = time.perf_counter()
    d = np.asarray(d0).copy(); floor = np.asarray(floor)
    lim, ea, em = _limits(case, fp)
    cur = obj(d); start = obj.n_eval; log = []
    sid = case.sites.site_id.astype(str).values
    left = lambda: max_evals is None or obj.n_eval - start < max_evals
    improved = True
    while improved and left():
        improved = False; best = None; cand = []
        new = d - floor                                  # movable (uncommitted) machines
        opened_new = [j for j in range(case.n_sites) if new[j].sum() > 0]
        if 'R' in moves:
            for j in opened_new:
                if floor[j].sum() > 0:
                    continue                             # site holds committed machines: whole-site relocation not allowed
                cfg = d[j].copy()
                dests = [a for a in range(case.n_sites) if d[a].sum() == 0 and lim[a] >= cfg.sum() and (cfg[0] == 0 or ea[a]) and (cfg[1] == 0 or em[a])]
                if proxy is not None and len(dests) > top_k:
                    base = d.copy(); base[j] = 0
                    pv = []
                    for a in dests:
                        nd = base.copy(); nd[a] = cfg; pv.append((proxy(nd), sid[a], a))
                    pv.sort(key=lambda x: (-x[0], x[1])); dests = [x[2] for x in pv[:top_k]]
                for a in dests:
                    nd = d.copy(); nd[j] = 0; nd[a] = cfg; cand.append(('R', j, a, nd))
        if 'X' in moves:
            for j in opened_new:
                for k in (0, 1):
                    if new[j, k] == 0:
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
            for j in range(case.n_sites):
                if d[j].sum() == 0:
                    continue
                for na in range(floor[j, 0], lim[j] + 1):
                    for nm in range(floor[j, 1], lim[j] + 1 - na):
                        if (na and not ea[j]) or (nm and not em[j]) or (na, nm) == tuple(d[j]):
                            continue
                        nd = d.copy(); nd[j] = (na, nm); cand.append(('C', j, j, nd))
        for mv, j, a, nd in cand:
            if not left():
                break
            if not feasible_floor(case, fp, nd, budget, floor):
                continue
            v = obj(nd)
            if v > cur * (1 + LS_TOL) and (best is None or v > best[0] * (1 + 1e-12) or (abs(v - best[0]) <= 1e-12 * abs(v) and (sid[j], sid[a]) < (sid[best[2]], sid[best[3]]))):
                best = (v, mv, j, a, nd)
        if best is not None:
            log.append(dict(move=best[1], frm=int(best[2]), to=int(best[3]), F_before=cur, F_after=best[0]))
            cur, d = best[0], best[4]; improved = True
    return d, dict(F=cur, moves=log, ls_evaluations=obj.n_eval - start, runtime=time.perf_counter() - t0)


def _no_money(case, fp, budget, S):
    return E.design_cost(case, S, fp) >= budget - 1e-9 or budget - E.design_cost(case, S, fp) < min(fp.new_machine_cost('manual'), fp.new_machine_cost('auto')) - 1e-9


def g4_ext(case, fp, budget, obj, S, lazy=False, ls_cap=None, proxy=None):
    if _no_money(case, fp, budget, S):
        return np.asarray(S).copy()
    d, i = bundle_greedy(case, fp, budget, obj, S, lazy=lazy)
    d, j = ls_floor(case, fp, budget, obj, d, S, max_evals=ls_cap, proxy=proxy)
    return d


def g1_ext(case, fp, budget, obj, S, lazy=False):
    if _no_money(case, fp, budget, S):
        return np.asarray(S).copy()
    return greedy(case, fp, budget, obj, bundle=False, lazy=lazy, init=S)[0]


def g2_ext(case, fp, budget, obj, S, lazy=False):
    if _no_money(case, fp, budget, S):
        return np.asarray(S).copy()
    return bundle_greedy(case, fp, budget, obj, S, lazy=lazy)[0]


def p6_ext(case, fp, budget, obj, S, ls_cap=None, proxy=None):
    if _no_money(case, fp, budget, S):
        return np.asarray(S).copy()
    d, _ = bundle_greedy(case, fp, budget, obj, S, score='K')
    d, _ = ls_floor(case, fp, budget, obj, d, S, max_evals=ls_cap, proxy=proxy)
    return d


def sub_of(case, fp, budget, obj, S, target):
    """best affordable sub-network of `target` containing S (capped bundle greedy + capped local search via C moves)."""
    d, _ = bundle_greedy(case, fp, budget, obj, S, cap=np.maximum(np.asarray(target), S))
    return d
