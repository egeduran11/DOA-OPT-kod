"""Independent evaluation framework (M1-M9). Optimisers never import from this module's holdout set.

All designs are evaluated under the SAME holdout scenarios: draws of demand and behavioural parameters
from documented uncertainty ranges (both behaviour formulations), over 12 calendar months.
"""
from __future__ import annotations

import calendar
import math
from dataclasses import replace, asdict

import numpy as np

from .behaviour import simulate, site_capacity
from .params import DemandParams, BehaviourParams, FacilityParams

DAYS = np.array([calendar.monthrange(2025, m)[1] for m in range(1, 13)], float)

# Predeclared FORMAL evaluation configuration (research/V2_EVALUATION_PROTOCOL.md). Do not edit after
# seeing results; exploratory thresholds are passed explicitly instead.
FORMAL = dict(holdout_seed=20261202, n_holdout=24, validation_seed=1729, n_validation=12,
              thresholds=dict(err=0.35, pa15=0.50, rsf=0.10), pa_taus=(5, 10, 15, 20, 30))

RANGES = dict(alpha=(0.3, 0.8), beta_rel=(0.9, 2.0), tourism_scale=(0.7, 1.3), beta=(0.03, 0.20), v0=(-1.0, 1.0),
              theta=(0.0, 0.6), type_gap=(0.0, 0.8), retry_share=(0.2, 0.8), p_max=(0.7, 0.95))


def sample_scenarios(seed, n, base_bp=None, base_dp=None, models=('mnl', 'decay')):
    """Latin-hypercube-like stratified draws (one stratum per scenario per parameter, shuffled)."""
    rng = np.random.default_rng(seed)
    base_bp = base_bp or BehaviourParams()
    base_dp = base_dp or DemandParams()
    keys = list(RANGES)
    U = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in keys], axis=1)
    out = []
    for s in range(n):
        v = {k: RANGES[k][0] + U[s, i] * (RANGES[k][1] - RANGES[k][0]) for i, k in enumerate(keys)}
        model = models[s % len(models)]
        bp = replace(base_bp, model=model, beta=v['beta'], v0=v['v0'], theta=v['theta'], a_manual=base_bp.a_auto - v['type_gap'],
                     retry_share=v['retry_share'], p_max=v['p_max'])
        dp = replace(base_dp, alpha=v['alpha'], beta_rel=v['beta_rel'], tourism_scale=v['tourism_scale'])
        out.append(dict(id=s, bp=bp, dp=dp))
    return out


def design_cost(case, design, fp: FacilityParams):
    """Incremental investment relative to the incumbent network (abstract units, horizon opex included)."""
    design = np.asarray(design)
    n0 = case.incumbent()
    da = design[:, 0] - n0[:, 0]
    dm = design[:, 1] - n0[:, 1]
    conv = np.minimum(np.maximum(-dm, 0), np.maximum(da, 0))          # manual -> auto conversions
    new_auto = np.maximum(da, 0) - conv
    new_manual = np.maximum(dm, 0)
    new_site = (n0.sum(axis=1) == 0) & (design.sum(axis=1) > 0)
    site_type = np.where(design[:, 0] > 0, 'auto', 'manual')
    site_cost = np.where(site_type == 'auto', fp.site_cost['auto'], fp.site_cost['manual'])
    return float((new_site * site_cost).sum() + new_auto.sum() * fp.new_machine_cost('auto')
                 + new_manual.sum() * fp.new_machine_cost('manual') + conv.sum() * fp.convert_cost)


def check_feasible(case, design, fp: FacilityParams, budget):
    """Physical / operational feasibility: integrality, eligibility, site limits, incumbent preservation, budget."""
    design = np.asarray(design)
    s = case.sites
    errs = []
    if design.shape != (case.n_sites, 2) or np.any(design < 0) or np.any(design != np.round(design)):
        return ['design must be a nonnegative integer (n_sites, 2) array']
    n0 = case.incumbent()
    if np.any(design.sum(axis=1) < n0.sum(axis=1)):
        errs.append('incumbent machines removed')
    if np.any(design[:, 0] < n0[:, 0]):
        errs.append('incumbent automated machines removed')
    lim = np.floor(s.max_machines.values * fp.max_machines_scale).astype(int)
    lim = np.maximum(lim, n0.sum(axis=1))
    if np.any(design.sum(axis=1) > lim):
        errs.append('site machine limit exceeded')
    added_auto = design[:, 0] > n0[:, 0]
    added_man = design[:, 1] > n0[:, 1]
    if np.any(added_auto & ~(s.auto_eligible.values & fp.allow_auto)):
        errs.append('automated type at ineligible site')
    if np.any(added_man & ~(s.manual_eligible.values & fp.allow_manual)):
        errs.append('manual type at ineligible site')
    if design_cost(case, design, fp) > budget + 1e-9:
        errs.append('budget exceeded')
    return errs


def accessibility(case, design, taus=(5, 10, 15, 20, 30), mode='walk', months=range(12)):
    """M2: share of residents (and of estimated overnight guests) with an open site within tau minutes.
    Purely geometric (network travel time), independent of behaviour."""
    bp = BehaviourParams(mode=mode)
    t = case.travel_minutes(bp)
    open_ = np.asarray(design).sum(axis=1) > 0
    best = np.full(case.n_cells, np.inf)
    m = open_[case.ps]
    np.minimum.at(best, case.pc[m], t[m])
    pop = case.cells['pop'].values
    tour = case.T[:, list(months)].mean(axis=1)
    out = {}
    for tau in taus:
        r = best <= tau
        out[f'pa_res_{tau}'] = float(pop[r].sum() / pop.sum())
        out[f'pa_tour_{tau}'] = float(tour[r].sum() / tour.sum()) if tour.sum() > 0 else float('nan')
    return out, best


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def evaluate(case, design, scenarios, fp: FacilityParams, budget, thresholds=None, baseline=None, detail=False):
    """Evaluate one design under every scenario (12 months each). Returns dict with scenario-level rows and
    summary metrics M1-M7, M9 (M8 lives in multiperiod.py)."""
    thresholds = thresholds or FORMAL['thresholds']
    design = np.asarray(design)
    baseline = case.incumbent() if baseline is None else np.asarray(baseline)
    feas = check_feasible(case, design, fp, budget)
    cost = design_cost(case, design, fp)
    acc, best_t = accessibility(case, design)
    cap_day = site_capacity(design, fp)
    districts = case.cells.district.values
    dnames = sorted(set(districts))
    rows = []
    agg_site = np.zeros(case.n_sites)
    agg_cell = np.zeros(case.n_cells)
    agg_D_cell = np.zeros(case.n_cells)
    for sc in scenarios:
        D = case.demand(sc['dp'])                                  # (cells, 12) per day
        cv = getattr(sc['dp'], 'demand_cv', 0.0)
        if cv > 0:                                                 # seeded cell-level demand uncertainty
            s2 = math.log(1 + cv * cv)
            D = D * np.random.default_rng(1000 + sc['id']).lognormal(-s2 / 2, math.sqrt(s2), size=D.shape[0])[:, None]
        r = simulate(case, design, D, sc['bp'], fp)
        rb = simulate(case, baseline, D, sc['bp'], fp) if baseline is not None else None
        w = DAYS[None, :]
        Dtot = float((D * w).sum())
        Q = float((r['served_cell'] * w).sum())
        Qm = (r['served_cell'] * w).sum(axis=0)
        Dm = (D * w).sum(axis=0)
        intended = float((r['intended_cell'] * w).sum())
        lost = float((r['lost_cell'] * w).sum())
        nonret = float((r['nonreturn_cell'] * w).sum())
        C = float((cap_day[:, None] * w).sum())
        Qd = {d: float((r['served_cell'][districts == d] * w).sum()) for d in dnames}
        Dd = {d: float((D[districts == d] * w).sum()) for d in dnames}
        rate_d = {d: Qd[d] / Dd[d] if Dd[d] > 0 else float('nan') for d in dnames}
        Qb = float((rb['served_cell'] * w).sum()) if rb is not None else float('nan')
        dQ = Q - Qb
        dC = cost                                                  # cost relative to incumbent
        cpar = (dC / (dQ / 1e6)) if dQ > 1e-6 else float('nan')   # units per million additional containers/yr
        site_served = (r['served_site'] * w).sum(axis=1)
        agg_site += site_served / len(scenarios)
        agg_cell += (r['served_cell'] * w).sum(axis=1) / len(scenarios)
        agg_D_cell += (D * w).sum(axis=1) / len(scenarios)
        util_m = np.divide(r['served_site'], cap_day[:, None], out=np.zeros_like(r['served_site']), where=cap_day[:, None] > 0)
        open_ = cap_day > 0
        err = Q / Dtot
        rsf = min(v for v in rate_d.values() if v == v)
        min_dc = min(Dtot, C)
        scm = (min_dc - Q) / Dtot
        row = dict(scenario=sc['id'], model=sc['bp'].model, beta=sc['bp'].beta, v0=sc['bp'].v0, theta=sc['bp'].theta,
                   alpha=sc['dp'].alpha, beta_rel=sc['dp'].beta_rel, potential=Dtot, served=Q, err=err,
                   intended=intended, behavioural_nonreturn=nonret, capacity_lost=lost,
                   conservation_residual=Dtot - Q - nonret - lost, capacity=C, cu=Q / C if C > 0 else float('nan'),
                   idle_capacity=C - Q, scm=scm, scm_identity_residual=(Dtot - Q) - (max(Dtot - C, 0) + min_dc - Q),
                   rsf=rsf, worst_district=min(rate_d, key=lambda d: rate_d[d] if rate_d[d] == rate_d[d] else 9),
                   sr=float((Qm / Dm).min()), worst_month=int(np.argmin(Qm / Dm)) + 1,
                   saturated_sites=int((open_ & (util_m.max(axis=1) >= 0.999)).sum()),
                   overload_months=int((util_m[open_] >= 0.999).any(axis=0).sum()) if open_.any() else 0,
                   served_baseline=Qb, additional=dQ, cpar=cpar)
        ok = (err >= thresholds['err'] and acc['pa_res_15'] >= thresholds['pa15'] and rsf >= thresholds['rsf']
              and not feas)
        row['success'] = bool(ok)
        if detail:
            row['monthly_err'] = (Qm / Dm).tolist()
            row['district_rate'] = rate_d
        rows.append(row)
    k = sum(r['success'] for r in rows)
    n = len(rows)
    summ = {key: float(np.nanmean([r[key] for r in rows])) for key in
            ('err', 'cu', 'scm', 'rsf', 'sr', 'served', 'potential', 'additional', 'behavioural_nonreturn', 'capacity_lost',
             'intended', 'capacity', 'saturated_sites')}
    summ['err_p10'] = float(np.quantile([r['err'] for r in rows], 0.1))
    summ['err_min'] = float(min(r['err'] for r in rows))
    cp = [r['cpar'] for r in rows if r['cpar'] == r['cpar']]
    summ['cpar_mean'] = float(np.mean(cp)) if cp else float('nan')
    summ['cpar_undefined_scenarios'] = n - len(cp)
    summ['psr'] = k / n if n else float('nan')
    summ['psr_ci95'] = wilson(k, n)
    summ['cost'] = cost
    summ['feasible'] = not feas
    summ['feasibility_errors'] = feas
    summ['n_sites_open'] = int((design.sum(axis=1) > 0).sum())
    summ['machines_auto'] = int(design[:, 0].sum())
    summ['machines_manual'] = int(design[:, 1].sum())
    summ['new_machines_auto'] = int((design[:, 0] - case.incumbent()[:, 0]).clip(min=0).sum())
    summ['new_machines_manual'] = int((design[:, 1] - case.incumbent()[:, 1]).clip(min=0).sum())
    summ.update(acc)
    # district table (scenario-averaged)
    dtab = []
    for d in dnames:
        m = districts == d
        dtab.append(dict(district=d, potential=float(agg_D_cell[m].sum()), served=float(agg_cell[m].sum()),
                         rate=float(agg_cell[m].sum() / agg_D_cell[m].sum()) if agg_D_cell[m].sum() > 0 else float('nan'),
                         residents=float(case.cells['pop'].values[m].sum()),
                         pa_res_15=float(case.cells['pop'].values[m & (best_t <= 15)].sum() / max(case.cells['pop'].values[m].sum(), 1e-9))))
    rates = np.array([x['rate'] for x in dtab])
    pops = np.array([x['residents'] for x in dtab])
    ok = np.isfinite(rates)
    summ['district_rate_popweighted_sd'] = float(np.sqrt(np.average((rates[ok] - np.average(rates[ok], weights=pops[ok])) ** 2, weights=pops[ok]))) if ok.any() else float('nan')
    summ['district_rate_unweighted_min'] = float(rates[ok].min()) if ok.any() else float('nan')
    return dict(summary=summ, scenarios=rows, districts=dtab, site_served_mean=agg_site, cell_served_mean=agg_cell,
                cell_potential_mean=agg_D_cell, best_walk_minutes=best_t)


def marginal(case, design, site, k, dp, bp, fp, months=range(12)):
    """Marginal analysis of adding one machine of type k at `site` to network `design` under (dp, bp).
    DeltaQ = Q(S+j) - Q(S); throughput q_j(S+j); transferred = q_j - DeltaQ (cannibalised volume, may be
    negative under capacity relief); NRA = DeltaQ / q_j (undefined if q_j == 0; NOT bounded to [0,1])."""
    design = np.asarray(design)
    D = case.demand(dp, months)
    w = DAYS[list(months)][None, :]
    new = design.copy()
    new[site, k] += 1
    r0 = simulate(case, design, D, bp, fp)
    r1 = simulate(case, new, D, bp, fp)
    Q0 = float((r0['served_cell'] * w).sum())
    Q1 = float((r1['served_cell'] * w).sum())
    q_before = float((r0['served_site'][site] * w).sum())
    q_after = float((r1['served_site'][site] * w).sum())
    qj = q_after - q_before if design[site].sum() > 0 else q_after
    dQ = Q1 - Q0
    others0 = (r0['served_site'] * w).sum(axis=1)
    others1 = (r1['served_site'] * w).sum(axis=1)
    delta_site = others1 - others0
    delta_site[site] = 0.0
    acc0, _ = accessibility(case, design, taus=(15,))
    acc1, _ = accessibility(case, new, taus=(15,))
    pop = case.cells['pop'].values.sum()
    return dict(delta_q=dQ, new_throughput=qj, transferred_from_incumbents=float(-delta_site[delta_site < 0].sum()),
                capacity_relief_gain=float(delta_site[delta_site > 0].sum()), transferred=qj - dQ,
                nra=(dQ / qj) if abs(qj) > 1e-9 else None, nra_note=None if abs(qj) > 1e-9 else 'undefined: zero new throughput',
                newly_accessible_residents_15min=(acc1['pa_res_15'] - acc0['pa_res_15']) * pop,
                lost_before=float((r0['lost_cell'] * w).sum()), lost_after=float((r1['lost_cell'] * w).sum()))
