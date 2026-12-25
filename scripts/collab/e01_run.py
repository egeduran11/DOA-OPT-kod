"""E01 - Capacity concentration versus geographic expansion (Muratpasa, greenfield).

Assignment: ChatGPT research coordinator, 2026-12-03 (logged in research/collaboration/RESEARCH_LOG.md).
No new optimisation algorithm is introduced. Existing V2/V2.1 code is called unchanged:
  optimisers   doa_opt.v2.optimize.{density_placement, mclp_milp, v1_milp, behaviour_greedy}
  evaluator    doa_opt.v2.evaluate.evaluate on the FORMAL 24-scenario holdout (seed 20261202), 12 months
  allocation   doa_opt.v21.allocation.{ration_retry, ration_retry_consistent, full_redistribution, ca_mnl, ideal_lp}
Configuration changes used as controlled factors (no code change): capacity multiplier (throughput and storage
scaled together, costs unchanged), training distance-decay multiplier on beta, and one constrained variant
(behaviour_greedy with at most one machine per site = forced dispersion) used for the D4 opportunity-cost question.

    PYTHONPATH=src:scripts/collab python3 scripts/collab/e01_run.py --out results/collaboration/E01/run_<tag> [--workers 2]
"""
from __future__ import annotations

import argparse, json, platform, time, traceback, hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from doa_opt.v2 import optimize as O, evaluate as E
from doa_opt.v2.behaviour import simulate, choice_probabilities, site_capacity
from doa_opt.v2.params import DemandParams, BehaviourParams, FacilityParams
from doa_opt.v21.allocation import allocate, gap_decomposition, served_total
from e01_case import build_district_case

TRAIN_MONTHS = (1, 4, 7, 10)            # same training approximation as V2 / V2.1 (documented there)
BUDGETS = (20, 40, 80)
CAP_MULTS = (0.25, 0.5, 1.0, 1.5, 2.0)
BETA_MULTS = (0.5, 1.0, 2.0)
METHODS = ('density_placement', 'mclp_milp', 'v1_milp', 'behaviour_greedy')
CACHE = 'results/collaboration/E01/cache'
_CASE = None


def case():
    global _CASE
    if _CASE is None:
        _CASE = build_district_case('Muratpaşa', 500, 2025, cache_dir=CACHE)
    return _CASE


def fp_for(cap_mult):
    fp = FacilityParams()
    return replace(fp, throughput_day={k: v * cap_mult for k, v in fp.throughput_day.items()},
                   storage_day={k: v * cap_mult for k, v in fp.storage_day.items()})


def holdout(beta_mult=1.0):
    ho = E.sample_scenarios(E.FORMAL['holdout_seed'], E.FORMAL['n_holdout'])
    if beta_mult != 1.0:
        ho = [dict(s, bp=replace(s['bp'], beta=s['bp'].beta * beta_mult)) for s in ho]
    return ho


def concentration(design, fp):
    d = np.asarray(design)
    out = {}
    for name, col in (('auto', d[:, 0]), ('manual', d[:, 1]), ('all', d.sum(axis=1))):
        N, L = int(col.sum()), int((col > 0).sum())
        out[f'N_{name}'], out[f'L_{name}'] = N, L
        out[f'CI_{name}'] = (1 - L / N) if N > 0 else None      # undefined for N = 0
    cap = site_capacity(d, fp)
    s = cap.sum()
    out['HHI_C'] = float(((cap[cap > 0] / s) ** 2).sum()) if s > 0 else None
    out['HHI_C_equal_split_reference'] = (1 / out['L_all']) if out['L_all'] else None
    out['mixed_type_sites'] = int(((d[:, 0] > 0) & (d[:, 1] > 0)).sum())
    out['machines_per_site_hist'] = {int(k): int(v) for k, v in zip(*np.unique(d.sum(axis=1)[d.sum(axis=1) > 0], return_counts=True))}
    return out


def kappa(c, design, fp, dp=None):
    dp = dp or DemandParams()
    D = c.demand(dp)                                   # containers/day, monthly average
    C = site_capacity(np.asarray(design), fp).sum()    # containers/day
    Dm = D.sum(axis=0) * E.DAYS                        # containers/month
    Cm = C * E.DAYS                                    # containers/month
    return dict(kappa_monthly=(Cm / Dm).tolist(), kappa_annual=float(Cm.sum() / Dm.sum()), C_eff_day=float(C),
                D_potential_day_monthly=D.sum(axis=0).tolist())


def utilisation(c, design, fp, ev):
    d = np.asarray(design)
    cap_year = site_capacity(d, fp) * 365.0
    open_ = cap_year > 0
    u = ev['site_served_mean'][open_] / cap_year[open_]
    # latent (intended, pre-capacity) load under nominal training parameters, all 12 months
    bp, dp = BehaviourParams(), DemandParams()
    D = c.demand(dp)
    pidx, prob, _ = choice_probabilities(c, d, bp)
    lat = np.zeros(c.n_sites)
    for m in range(12):
        np.add.at(lat, c.ps[pidx], D[c.pc[pidx], m] * prob * E.DAYS[m])
    lr = lat[open_] / cap_year[open_]
    return dict(util_min=float(u.min()), util_median=float(np.median(u)), util_p90=float(np.quantile(u, .9)),
                util_max=float(u.max()), saturated_fraction=float((u >= 0.999).mean()),
                util_capacity_weighted=float(ev['site_served_mean'][open_].sum() / cap_year[open_].sum()),
                latent_load_ratio_median=float(np.median(lr)), latent_load_ratio_min=float(lr.min()),
                latent_load_ratio_max=float(lr.max()), sites_latent_above_capacity=float((lr > 1).mean()),
                util_per_site=u.round(4).tolist(), latent_ratio_per_site=lr.round(3).tolist())


def optimise(task):
    c = case()
    fp = fp_for(task['cap'])
    bp = replace(BehaviourParams(), beta=BehaviourParams().beta * task['beta'])
    c2 = c
    if task.get('max1'):
        import copy
        c2 = copy.copy(c)
        c2.sites = c.sites.copy()
        c2.sites['max_machines'] = np.minimum(c.sites.max_machines.values, 1)
    t0 = time.perf_counter()
    m = task['method']
    kw = dict(dp=DemandParams(), bp=bp)
    if m == 'behaviour_greedy':
        d, info = O.behaviour_greedy(c2, fp, task['budget'], months=TRAIN_MONTHS, **kw)
    elif m == 'mclp_milp':
        d, info = O.mclp_milp(c2, fp, task['budget'], time_limit=300, **kw)
    elif m == 'v1_milp':
        d, info = O.v1_milp(c2, fp, task['budget'], months=TRAIN_MONTHS, time_limit=600, **kw)
    else:
        d, info = O.density_placement(c2, fp, task['budget'])
    info['wall_runtime'] = time.perf_counter() - t0
    return d, info


def run_task(task):
    try:
        c = case()
        d, info = optimise(task)
        fp = fp_for(task['cap'])
        res = dict(task=task, design=np.asarray(d).tolist(), info={k: v for k, v in info.items() if k != 'trace'},
                   trace=info.get('trace'))
        for label, bm in (('formal', 1.0), ('matched', task['beta'])):
            if label == 'matched' and task['beta'] == 1.0:
                continue
            ev = E.evaluate(c, d, holdout(bm), fp, task['budget'])
            s = ev['summary']
            res[f'eval_{label}'] = dict(summary={k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()},
                                        served_by_scenario=[x['served'] for x in ev['scenarios']],
                                        err_by_scenario=[x['err'] for x in ev['scenarios']],
                                        cell_served_mean=ev['cell_served_mean'].tolist(),
                                        cell_potential_mean=ev['cell_potential_mean'].tolist(),
                                        site_served_mean=ev['site_served_mean'].tolist())
            if label == 'formal':
                res['utilisation'] = utilisation(c, d, fp, ev)
        res['concentration'] = concentration(d, fp)
        res['kappa'] = kappa(c, d, fp)
        res['feasibility_errors'] = E.check_feasible(c, d, fp, task['budget'])
        if task.get('alloc'):
            res['allocation'] = allocation_check(c, d, fp)
        return res
    except Exception:
        return dict(task=task, error=traceback.format_exc())


def allocation_check(c, d, fp):
    """Same fixed network under alternative allocation mechanisms, MNL holdout scenarios only (ca_mnl is defined
    for MNL). Supplementary diagnostic; the formal evaluator is unchanged."""
    ho = [s for s in holdout() if s['bp'].model == 'mnl']
    out = {}
    for mech in ('ration_retry', 'ration_retry_consistent', 'full_redistribution', 'ca_mnl', 'ideal_lp'):
        vals = []
        for s in ho:
            D = c.demand(s['dp'])
            vals.append(served_total(mech, c, d, D, s['bp'], fp, w=E.DAYS))
        out[mech] = vals
    out['scenario_ids'] = [s['id'] for s in ho]
    return out


def tasks():
    T = []
    for b in BUDGETS:
        for m in METHODS:
            T.append(dict(exp='A', method=m, budget=b, cap=1.0, beta=1.0, alloc=True))
        T.append(dict(exp='A_max1', method='behaviour_greedy', budget=b, cap=1.0, beta=1.0, max1=True, alloc=True))
    for cm in CAP_MULTS:
        if cm != 1.0:
            T.append(dict(exp='B', method='behaviour_greedy', budget=40, cap=cm, beta=1.0))
    for cm in (0.5, 1.0, 2.0):
        for bm in BETA_MULTS:
            if bm != 1.0:
                T.append(dict(exp='C', method='behaviour_greedy', budget=40, cap=cm, beta=bm))
    for i, t in enumerate(T):
        t['id'] = f"{t['exp']}_{t['method']}_B{t['budget']}_cap{t['cap']}_beta{t['beta']}"
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    T = tasks()
    if a.only:
        T = [t for t in T if a.only in t['id']]
    c = case()
    src = Path('src/doa_opt')
    code_hash = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(src.rglob('*.py')))).hexdigest()
    cfg = dict(experiment='E01', created=time.strftime('%Y-%m-%dT%H:%M:%S'), tasks=T, train_months=TRAIN_MONTHS,
               formal=E.FORMAL, ranges=E.RANGES, case_info=c.info, facility_defaults=asdict(FacilityParams()),
               behaviour_defaults=asdict(BehaviourParams()), demand_defaults=asdict(DemandParams()),
               python=platform.python_version(), numpy=np.__version__, src_sha256=code_hash,
               note='Run in a cloud copy of the repository (local VM unavailable: insufficient disk space on the '
                    'researcher machine). Code staged unchanged from ~/Projects/DOA-OPT at 2026-12-03 ~21:40 TRT.')
    (out / 'config.json').write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_task, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=float))
            print(r['task']['id'], 'ERROR' if 'error' in r else 'ok', round(time.time() - t0), flush=True)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
