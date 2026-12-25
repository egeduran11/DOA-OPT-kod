"""V2 experiment suite (raw results + configs + provenance under results/v2/<name>/).

    PYTHONPATH=src .venv/bin/python -m doa_opt.v2.experiments --output results/v2/<name> [--quick] [--workers 8]

E0 validation   exhaustive behavioural optimum vs greedy on tiny real/synthetic cases
E1 algorithms   all algorithms x budgets x incumbent scenarios on the whole province (1 km)
E2 budget       budget-performance curves (holdout) for 3 algorithms
E3 conc/disp    concentration vs dispersion: synthetic grid of distance sensitivity x capacity x rural share,
                plus Antalya beta / capacity sweep
E4 marginal     marginal benefit, transfer and NRA along the behaviour-greedy sequence (Antalya)
E5 equity       district-floor frontier (behaviour_greedy_floor)
E6 multiperiod  2027 -> 2030 staged plan vs single-stage (FEC)
E7 psr          PSR sensitivity curves from E1 designs (computed in aggregation)
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..provenance import new_output_dir, environment, write_json
from . import evaluate as E
from . import optimize as O
from .case import build_case
from .params import DemandParams, BehaviourParams, FacilityParams
from .synthetic import synthetic_case, concentration_profile

TRAIN_MONTHS = (1, 4, 7, 10)      # Feb, May, Aug, Nov (0-based) - training approximation, documented


def _holdout(n=None):
    return E.sample_scenarios(E.FORMAL['holdout_seed'], n or E.FORMAL['n_holdout'])


def _validation():
    return E.sample_scenarios(E.FORMAL['validation_seed'], E.FORMAL['n_validation'])


def _summ(prefix, s):
    keep = ('err', 'err_p10', 'err_min', 'rsf', 'sr', 'cu', 'scm', 'psr', 'cpar_mean', 'cpar_undefined_scenarios', 'additional',
            'capacity_lost', 'behavioural_nonreturn', 'served', 'potential', 'cost', 'n_sites_open', 'new_machines_auto',
            'new_machines_manual', 'pa_res_5', 'pa_res_10', 'pa_res_15', 'pa_res_20', 'pa_res_30', 'pa_tour_15',
            'district_rate_popweighted_sd', 'district_rate_unweighted_min', 'feasible', 'saturated_sites')
    return {f'{prefix}{k}': s[k] for k in keep}


def run_algorithm(task):
    try:
        case = build_case(task.get('res', 1000), 2025, districts=task.get('districts'), incumbent=task['incumbent'])
        fp = FacilityParams(**task.get('fp', {}))
        bp = BehaviourParams(**task.get('bp', {}))
        dp = DemandParams()
        alg = task['algorithm']
        kw = dict(dp=dp, bp=bp, months=TRAIN_MONTHS, seed=task.get('seed', 0), time_limit=task.get('time_limit', 120))
        if alg == 'behaviour_greedy_floor':
            kw['district_floor'] = task.get('floor', 0.1)
        t0 = time.perf_counter()
        d, info = O.ALGORITHMS[alg](case, fp, task['budget'], **kw)
        rt = time.perf_counter() - t0
        feas = E.check_feasible(case, d, fp, task['budget'])
        ho = E.evaluate(case, d, _holdout(task.get('n_holdout')), fp, task['budget'], detail=True)
        va = E.evaluate(case, d, _validation(), fp, task['budget'])
        row = dict(experiment=task['experiment'], algorithm=alg, budget=task['budget'], incumbent=task['incumbent'],
                   seed=task.get('seed', 0), runtime_s=rt, feasible=not feas, feasibility_errors=';'.join(feas),
                   status=info.get('status', 'heuristic'), proven_optimal=info.get('proven_optimal', False),
                   own_objective=info.get('objective'), own_bound=info.get('bound'), own_gap=info.get('gap'),
                   evaluations=info.get('evaluations'), **{k: task[k] for k in task if k in ('tag', 'floor')},
                   **_summ('ho_', ho['summary']), **_summ('va_', va['summary']), **concentration_profile(case, d))
        row['ho_psr_ci_lo'], row['ho_psr_ci_hi'] = ho['summary']['psr_ci95']
        if info.get('floor'):
            row['floor_feasible'] = info['floor']['feasible']
            row['floor_min_deficit'] = info['floor']['min_deficit_containers_year']
        scen = [dict(experiment=task['experiment'], algorithm=alg, budget=task['budget'], incumbent=task['incumbent'],
                     seed=task.get('seed', 0), tag=task.get('tag'), **{k: v for k, v in r.items() if k not in ('district_rate', 'monthly_err')},
                     monthly_err=json.dumps(r['monthly_err']), district_rate=json.dumps(r['district_rate'], ensure_ascii=False))
                for r in ho['scenarios']]
        dist = [dict(experiment=task['experiment'], algorithm=alg, budget=task['budget'], incumbent=task['incumbent'],
                     seed=task.get('seed', 0), tag=task.get('tag'), **x) for x in ho['districts']]
        design = [dict(experiment=task['experiment'], algorithm=alg, budget=task['budget'], incumbent=task['incumbent'],
                       seed=task.get('seed', 0), tag=task.get('tag'), site_id=case.sites.site_id.values[j], auto=int(d[j, 0]),
                       manual=int(d[j, 1]), n0_auto=int(case.incumbent()[j, 0]), n0_manual=int(case.incumbent()[j, 1]))
                  for j in np.nonzero(d.sum(axis=1) > 0)[0]]
        trace = [dict(experiment=task['experiment'], algorithm=alg, budget=task['budget'], incumbent=task['incumbent'], tag=task.get('tag'), **t)
                 for t in (info.get('trace') or [])]
        return dict(rows=[row], scen=scen, dist=dist, design=design, trace=trace)
    except Exception:
        return dict(error=traceback.format_exc(), task=task)


def run_synthetic(task):
    """E3 synthetic: concentration vs dispersion under controlled parameters."""
    try:
        case = synthetic_case(seed=task['seed'], rural_pop=task['rural_pop'], urban_pop=task['urban_pop'])
        fp = FacilityParams(throughput_day={'auto': task['cap'], 'manual': task['cap'] * 2 / 3},
                            storage_day={'auto': task['cap'], 'manual': task['cap']})
        bp = BehaviourParams(model=task['model'], beta=task['beta'], mode='mixed')
        dp = DemandParams(tourism=False)
        d, info = O.behaviour_greedy(case, fp, task['budget'], dp=dp, bp=bp, months=(0,))
        sc = [dict(id=0, bp=bp, dp=dp)]
        ev = E.evaluate(case, d, sc, fp, task['budget'])['summary']
        prof = concentration_profile(case, d)
        return dict(rows=[dict(experiment='E3_synthetic', **task, err=ev['err'], rsf=ev['rsf'], cu=ev['cu'],
                               pa_res_15=ev['pa_res_15'], **prof)])
    except Exception:
        return dict(error=traceback.format_exc(), task=task)


def run_validation(task):
    """E0: exhaustive behavioural optimum vs greedy on tiny cases (exact certificate = enumeration)."""
    try:
        if task['kind'] == 'synthetic':
            case = synthetic_case(seed=task['seed'], n_villages=3, urban_sites=3, urban_radius_km=2.0, urban_pop=30000,
                                  rural_pop=8000, incumbent_urban=1, site_limit_urban=2, site_limit_rural=1)
        else:
            case = build_case(1000, 2025, districts=[task['district']], incumbent='osm')
            if case.n_sites > 6:
                return dict(rows=[])
        fp = FacilityParams()
        bp = BehaviourParams(model=task['model'])
        dp = DemandParams()
        months = (7,)
        ex, exi = O.exact_small_behaviour(case, fp, task['budget'], dp=dp, bp=bp, months=months)
        gr, gri = O.behaviour_greedy(case, fp, task['budget'], dp=dp, bp=bp, months=months)
        from .behaviour import simulate
        w = E.DAYS[list(months)][None, :]
        D = case.demand(dp, months)
        qg = float((simulate(case, gr, D, bp, fp)['served_cell'] * w).sum())
        return dict(rows=[dict(experiment='E0_validation', **task, sites=case.n_sites, designs=exi['designs_evaluated'],
                               exact=exi['objective'], greedy=qg, ratio=qg / exi['objective'] if exi['objective'] > 0 else np.nan,
                               greedy_le_exact=qg <= exi['objective'] + 1e-6)])
    except Exception:
        return dict(error=traceback.format_exc(), task=task)


def run_marginal(task):
    """E4: replay the behaviour-greedy sequence and compute DeltaQ, throughput, transfer and NRA per step
    under the nominal training model (and under the decay model for contrast)."""
    try:
        case = build_case(1000, 2025, incumbent=task['incumbent'])
        fp = FacilityParams()
        dp = DemandParams()
        bp = BehaviourParams()
        d, info = O.behaviour_greedy(case, fp, task['budget'], dp=dp, bp=bp, months=TRAIN_MONTHS)
        cur = case.incumbent().copy()
        rows = []
        for t in info['trace']:
            j, k = t['site'], O.K.index(t['type'])
            for model in ('mnl', 'decay'):
                m = E.marginal(case, cur, j, k, dp, replace(bp, model=model), fp)
                rows.append(dict(experiment='E4_marginal', incumbent=task['incumbent'], step=t['step'], site=case.sites.site_id[j],
                                 site_class=case.sites.site_class[j], district=case.sites.district[j], type=t['type'],
                                 action='add_capacity' if cur[j].sum() > 0 else 'open_site', cost=t['cost'], model=model,
                                 **{kk: v for kk, v in m.items() if kk != 'nra_note'}, nra_defined=m['nra'] is not None))
            cur[j, k] += 1
        return dict(rows=rows)
    except Exception:
        return dict(error=traceback.format_exc(), task=task)


def run_multiperiod(task):
    """E6: staged 2027 -> 2030 plan vs single-stage 2030 plan with the same total budget (FEC)."""
    try:
        from .multiperiod import staged_vs_single
        return dict(rows=[dict(experiment='E6_multiperiod', **task, **staged_vs_single(task['b1'], task['b2'], task['incumbent']))])
    except Exception:
        return dict(error=traceback.format_exc(), task=task)


def tasks(quick=False):
    budgets = (10, 25, 50) if not quick else (10, 25)
    algs = ['random_feasible', 'density_placement', 'mclp_milp', 'v1_milp', 'net_decay_greedy', 'behaviour_greedy', 'behaviour_greedy_floor']
    T = []
    for inc in ('assumed_directory', 'osm'):
        for B in budgets:
            for a in algs:
                seeds = range(3) if a == 'random_feasible' else [0]
                for s in seeds:
                    T.append(('alg', dict(experiment='E1_algorithms', algorithm=a, budget=B, incumbent=inc, seed=s, floor=0.1)))
    for B in ((5, 15, 35, 70) if not quick else (5, 35)):
        for a in ('density_placement', 'net_decay_greedy', 'behaviour_greedy'):
            T.append(('alg', dict(experiment='E2_budget', algorithm=a, budget=B, incumbent='assumed_directory')))
    for beta in (0.03, 0.08, 0.2):
        for cap in (1.0, 3.0):
            T.append(('alg', dict(experiment='E3_antalya', algorithm='behaviour_greedy', budget=25, incumbent='assumed_directory',
                                  bp=dict(beta=beta), fp=dict(throughput_day={'auto': 3000 * cap, 'manual': 2000 * cap},
                                                              storage_day={'auto': 2500 * cap, 'manual': 2500 * cap}),
                                  tag=f'beta={beta};cap_x{cap}')))
    for floor in (0.0, 0.1, 0.15, 0.2, 0.25):
        T.append(('alg', dict(experiment='E5_equity', algorithm='behaviour_greedy_floor' if floor > 0 else 'behaviour_greedy',
                              budget=25, incumbent='assumed_directory', floor=floor, tag=f'floor={floor}')))
    for seed in range(2 if quick else 3):
        for beta in (0.03, 0.08, 0.2):
            for cap in (800.0, 3000.0, 12000.0):
                for rural in (20_000, 80_000):
                    T.append(('syn', dict(seed=seed, beta=beta, cap=cap, rural_pop=rural, urban_pop=200_000, budget=12.0, model='mnl')))
    for seed in range(6):
        for model in ('mnl', 'decay'):
            T.append(('val', dict(kind='synthetic', seed=seed, model=model, budget=3.0)))
    for dname in ('İbradı', 'Akseki', 'Gündoğmuş', 'Korkuteli'):
        for model in ('mnl', 'decay'):
            T.append(('val', dict(kind='antalya', district=dname, model=model, budget=2.5, seed=0)))
    T.append(('marg', dict(incumbent='assumed_directory', budget=15)))
    for inc in ('assumed_directory',):
        T.append(('mp', dict(b1=15, b2=15, incumbent=inc)))
    return T


FN = {'alg': run_algorithm, 'syn': run_synthetic, 'val': run_validation, 'marg': run_marginal, 'mp': run_multiperiod}


def _call(t):
    return FN[t[0]](t[1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(argv)
    out = new_output_dir(a.output)
    T = tasks(a.quick)
    write_json(out / 'config.json', dict(tasks=T, formal=E.FORMAL, ranges=E.RANGES, train_months=TRAIN_MONTHS,
                                         defaults=dict(demand=asdict(DemandParams()), behaviour=asdict(BehaviourParams()),
                                                       facility=asdict(FacilityParams()))))
    write_json(out / 'environment.json', environment())
    t0 = time.time()
    for y in (2025, 2027, 2030):          # warm distance caches once (avoid concurrent cache writes)
        build_case(1000, y, incumbent='osm')
    # longest tasks first
    order = sorted(range(len(T)), key=lambda i: (T[i][0] != 'alg', -T[i][1].get('budget', 0)))
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(_call, [T[i] for i in order]))
    buckets = {}
    errs = []
    for r in res:
        if 'error' in r:
            errs.append(r)
            continue
        for k, v in r.items():
            buckets.setdefault(k, []).extend(v)
    for k, v in buckets.items():
        if v:
            pd.DataFrame(v).to_csv(out / f'raw_{k}.csv', index=False)
    if errs:
        write_json(out / 'errors.json', errs)
    print(f'{len(T)} tasks, {len(errs)} errors, {time.time() - t0:.0f} s -> {out}')
    from .aggregate import aggregate
    aggregate(out)


if __name__ == '__main__':
    main()
