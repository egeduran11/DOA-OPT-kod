"""Staged investment under uncertain budgets: nested sequences, rolling horizon, regret (V2.1).

Notation (research/V2_1_PLANNING.md). Stages s = 1..S with demand year y_s and budget increment b_s, revealed at the
start of stage s (b_1 known; later increments uncertain, including unexpected one-off injections). x_s = design
after stage s; x_0 = incumbent (never removed). Cumulative budget B_s = sum_{t<=s} b_t; unspent budget carries over.

Approaches (identical cost accounting, operating assumptions and evaluator):
  myopic        at stage s spend b_s (+carry) maximising the stage-s objective only (demand year y_s)
  static(B)     independent optimisation for total budget B from x_0 (final-year demand)  -> benchmark F*(B);
                NOT implementable in stages (ignores x_{s-1}); best-found, uncertified unless solved exactly
  perfect_info  knows the whole path b_1..b_S: implements static(B_S) in its greedy order, stage prefixes
                (optimistic reference; violates nonanticipativity by construction)
  nested        one precomputed sequence = greedy trace for a planning budget B_plan; stage s implements the next
                affordable actions of the sequence (prefix); never re-plans (fixed nested investment sequence)
  rolling       at stage s, with b_1..b_s known and a FORECAST f_s of future increments, plan
                static(B_{s-1} spent + b_s + f_s | start x_{s-1}, final-year demand) and implement only the prefix
                affordable with b_s (+carry). Nonanticipative: uses only information available at s.
  rolling_reloc rolling + relocation actions: move one machine j -> l at cost rho (+ new-site cost if l was closed),
                only if it improves the stage objective per unit cost more than the best new purchase
Lead time L: a stage-s purchase becomes operational at stage s+L (evaluation of stage s uses x_{s-L}).
Regret for budget B: R(B) = (F*(B) - F(B)) / F*(B); undefined if F*(B) <= 0; negative values are reported (they
signal that the heuristic benchmark is not optimal - benchmarks are uncertified unless marked exact).
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from ..v2.evaluate import design_cost
from ..v2.optimize import K, action_cost, _limits, _eligible, feasible_actions
from .policy import Policy, policy_greedy, Scorer


def _with_year(policy: Policy, year):
    """Retarget a single-year policy to `year`; multi-year (future-readiness) training sets are kept as defined."""
    if len({t.get('year', 2025) for t in policy.training}) > 1:
        return policy
    return Policy.from_dict({**policy.__dict__, 'training': [dict(t, year=year) for t in policy.training]})


def _implement_prefix(case, d, trace, start_idx, budget, fp):
    """Apply trace actions from start_idx while affordable within `budget`. Returns (design, idx, spent)."""
    spent = 0.0
    i = start_idx
    lim = _limits(case, fp)
    while i < len(trace):
        a = trace[i]
        j, k = a['site'], K.index(a['type'])
        if d[j].sum() >= lim[j]:
            i += 1
            continue
        c = action_cost(case, d, j, k, fp)
        if spent + c > budget + 1e-9:
            break
        d = d.copy(); d[j, k] += 1
        spent += c
        i += 1
    return d, i, spent


def relocation_step(cases, policy, fp, d, x0, budget, rho, max_moves=3):
    """Greedy improving relocations of machines added after x0 (incumbents are not moved). Each move costs rho
    (+ site cost if the destination was closed). Returns (design, spent, moves)."""
    case = cases[policy.training[0]['year']]
    sc = Scorer(cases, policy, fp)

    def key(comp):                                        # same lexicographic key as policy_greedy
        return (-round(comp['penalty'], 12), comp['objective'])

    cur = sc(d)
    spent, moves = 0.0, []
    el, lim = _eligible(case, fp), _limits(case, fp)
    for _ in range(max_moves):
        # benchmark: best purchase ratio available now (a move must beat buying new capacity)
        best_buy = 0.0
        for j, k, c in feasible_actions(case, d, fp, budget, spent):
            nd = d.copy(); nd[j, k] += 1
            cn = sc(nd)
            gain = (cur['penalty'] - cn['penalty']) * 1e12 if cn['penalty'] < cur['penalty'] - 1e-12 else cn['objective'] - cur['objective']
            best_buy = max(best_buy, gain / c)
        best = None
        movable = [(j, k) for j in range(case.n_sites) for k in (0, 1) if d[j, k] > x0[j, k]]
        for j, k in movable:
            for l in range(case.n_sites):
                if l == j or not el[l, k] or d[l].sum() >= lim[l]:
                    continue
                nd = d.copy(); nd[j, k] -= 1; nd[l, k] += 1
                c = rho + max(design_cost(case, nd, fp) - design_cost(case, d, fp), 0.0)
                if spent + c > budget + 1e-9:
                    continue
                cn = sc(nd)
                if key(cn) <= key(cur):
                    continue
                gain = (cur['penalty'] - cn['penalty']) * 1e12 if cn['penalty'] < cur['penalty'] - 1e-12 else cn['objective'] - cur['objective']
                if gain / c > best_buy and (best is None or gain / c > best[0]):
                    best = (gain / c, nd, c, (int(j), int(l), K[k]), cn)
        if best is None:
            break
        _, d, c, mv, cn = best
        moves.append(dict(from_site=mv[0], to_site=mv[1], type=mv[2], cost=c, gain=cn['objective'] - cur['objective'],
                          penalty_change=cn['penalty'] - cur['penalty']))
        cur = cn
        spent += c
    return d, spent, moves


def run_path(cases, policy, fp, path, approach, forecast=None, plan_budget=None, nested_trace=None,
             static_cache=None, policies=None, rho=None, lead_time=0):
    """path: list of dict(year, budget). Returns list of stage records (design + metadata)."""
    final_year = path[-1]['year']
    case_f = cases[final_year]
    x0 = case_f.incumbent().copy()
    d = x0.copy()
    carry, idx = 0.0, 0
    out = []
    B = 0.0
    for s, st in enumerate(path):
        pol = (policies[s] if policies else policy)
        b = st['budget'] + carry
        B += st['budget']
        t0 = time.perf_counter()
        moves = []
        if approach == 'myopic':
            d, info = policy_greedy(cases, _with_year(pol, st['year']), fp, b, start=d)
            used = info['spent']
        elif approach == 'perfect_info':
            Btot = sum(p['budget'] for p in path)
            if static_cache is not None and ('pi', Btot) in static_cache:
                tr = static_cache[('pi', Btot)]
            else:
                _, info = policy_greedy(cases, _with_year(policy, final_year), fp, Btot, start=x0)
                tr = info['trace']
                if static_cache is not None:
                    static_cache[('pi', Btot)] = tr
            d, idx, used = _implement_prefix(case_f, d, tr, idx, b, fp)
        elif approach == 'nested':
            d, idx, used = _implement_prefix(case_f, d, nested_trace, idx, b, fp)
        elif approach in ('rolling', 'rolling_reloc'):
            if approach == 'rolling_reloc' and s > 0:
                d, used_r, moves = relocation_step(cases, _with_year(pol, final_year), fp, d, x0, b, rho)
                b -= used_r
            f = forecast(s, path[:s + 1]) if forecast else 0.0
            _, info = policy_greedy(cases, _with_year(pol, final_year), fp, b + f, start=d)
            d, _, used = _implement_prefix(case_f, d, info['trace'], 0, b, fp)
            if approach == 'rolling_reloc' and s > 0:
                used += sum(m['cost'] for m in moves)
                b += sum(m['cost'] for m in moves)
        else:
            raise ValueError(approach)
        if s == len(path) - 1 and approach in ('nested', 'perfect_info', 'rolling', 'rolling_reloc'):
            # final stage: spend any indivisible remainder greedily so that every approach uses the same budget
            rem = b - used
            if rem > 1e-9:
                d, info2 = policy_greedy(cases, _with_year(pol, final_year), fp, rem, start=d)
                used += info2['spent']
        carry = b - used
        out.append(dict(stage=s + 1, year=st['year'], budget_increment=st['budget'], cumulative_budget=B,
                        spent_total=design_cost(case_f, d, fp), carry=carry, design=d.copy(), moves=moves,
                        runtime=time.perf_counter() - t0))
    if lead_time:
        for s in range(len(out)):
            out[s]['operational_design'] = out[s - lead_time]['design'] if s - lead_time >= 0 else x0.copy()
    return out


def regret(F_star, F):
    if F_star is None or not np.isfinite(F_star) or F_star <= 0:
        return dict(regret=None, note='undefined: benchmark <= 0')
    r = (F_star - F) / F_star
    return dict(regret=float(r), note='negative: heuristic benchmark below policy (benchmark not optimal)' if r < -1e-9 else None)
