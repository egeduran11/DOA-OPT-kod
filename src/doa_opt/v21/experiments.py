"""V2.1 controlled experiments (protocol: research/V2_1_EXPERIMENT_PROTOCOL.md, written before running).

    PYTHONPATH=src .venv/bin/python -m doa_opt.v21.experiments --output results/v21/<dir> [--workers 8] [--quick]

X1  tiny exact: exact F*(B), exact minimax / mean regret over all NESTED design chains ("price of nestedness"),
    and regret of the greedy nested sequence - certificates by exhaustive enumeration (training objective)
X2  policies x typology regions x incumbent scenarios: P1/P2/P3 designs, one independent holdout evaluator
X3  accessibility-efficiency Pareto sweep (epsilon-constraint on PA15) per typology region
X4  uncertain budgets: myopic / static / perfect-info / nested / rolling over budget paths incl. unexpected injection
X5  relocation flexibility and a policy change between stages (efficiency -> accessibility)
X6  machine utilisation: service-level-derived targets under hypothetical operating ranges; site overload diagnostics
X7  one-factor-at-a-time sensitivity (budget, capacity, population, tourism, walking speed, floor, injection)
"""
from __future__ import annotations

import argparse
import itertools
import json
import platform
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..v2 import evaluate as E
from ..v2.behaviour import simulate
from ..v2.case import build_case
from ..v2.optimize import _limits, _eligible
from ..v2.params import BehaviourParams, DemandParams, FacilityParams
from ..v2.synthetic import synthetic_case
from .allocation import allocate, gap_decomposition
from .machine import MachineOps
from .planning import run_path, regret, _implement_prefix
from .policy import REFERENCE_POLICIES, Policy, policy_greedy

TYPOLOGY_REGIONS = {      # selected by v21.typology rules (results/v21/<run>/typology.csv); researcher may change
    'high_density_urban': ('Muratpaşa',), 'transport_connected': ('Kepez',), 'seasonal_tourism': ('Kemer',),
    'growing_residential': ('Döşemealtı',), 'dispersed_rural': ('İbradı',)}
INCUMBENTS = ('none', 'osm', 'assumed_directory')   # none | verified-in-OSM only | HYPOTHETICAL placed network
HOLDOUT = None


def holdout():
    global HOLDOUT
    if HOLDOUT is None:
        HOLDOUT = E.sample_scenarios(E.FORMAL['holdout_seed'], E.FORMAL['n_holdout'])
    return HOLDOUT


def cases_for(districts, incumbent, years=(2025, 2030)):
    return {y: build_case(1000, y, districts=districts, incumbent=incumbent) for y in years}


def heval(case, design, fp, budget, baseline=None):
    r = E.evaluate(case, design, holdout(), fp, budget, baseline=baseline)
    s = r['summary']
    keep = ('err', 'err_p10', 'rsf', 'sr', 'cu', 'served', 'potential', 'capacity_lost', 'behavioural_nonreturn', 'cost',
            'pa_res_15', 'pa_res_10', 'n_sites_open', 'new_machines_auto', 'new_machines_manual', 'psr', 'feasible',
            'district_rate_unweighted_min', 'saturated_sites')
    out = {f'ho_{k}': s[k] for k in keep}
    out['ho_served_by_scenario'] = json.dumps([round(x['served'], 1) for x in r['scenarios']])
    return out, r


# ------------------------------------------------------------------------------------------------ X1
def _enumerate(case, fp, Bmax, bp, months=(7,)):
    dp = DemandParams()
    D = case.demand(dp, months)
    w = E.DAYS[list(months)][None, :]
    lim, el, n0 = _limits(case, fp), _eligible(case, fp), case.incumbent()
    opts = []
    for j in range(case.n_sites):
        o = [(a, m) for a in range(lim[j] + 1) for m in range(lim[j] + 1 - a)
             if not ((a > n0[j, 0] and not el[j, 0]) or (m > n0[j, 1] and not el[j, 1]) or a < n0[j, 0] or a + m < n0[j].sum())]
        opts.append(o)
    X, C, Q = [], [], []
    for combo in itertools.product(*opts):
        dd = np.array(combo)
        c = E.design_cost(case, dd, fp)
        if c > Bmax + 1e-9:
            continue
        X.append(dd.reshape(-1)); C.append(c)
        Q.append(float((simulate(case, dd, D, bp, fp)['served_cell'] * w).sum()))
    return np.array(X), np.array(C), np.array(Q)


def x1_task(t):
    case = synthetic_case(seed=t['seed'], n_villages=3, urban_sites=3, urban_radius_km=2.0, urban_pop=30000, rural_pop=8000,
                          incumbent_urban=1, site_limit_urban=2, site_limit_rural=1)
    fp = FacilityParams()
    bp = BehaviourParams(model=t['model'])
    Bs = t['budgets']
    X, C, Q = _enumerate(case, fp, max(Bs), bp)
    Fs = np.array([Q[C <= B + 1e-9].max() for B in Bs])
    R = [np.where(C <= B + 1e-9, (Fs[i] - Q) / Fs[i], np.inf) for i, B in enumerate(Bs)]
    # DP over chains x_1 <= x_2 <= ... (componentwise machine counts = irreversible additions)
    Vmax, Vsum = R[0].copy(), R[0].copy()
    for i in range(1, len(Bs)):
        feas_prev = np.isfinite(Vmax)
        nm, ns = np.full(len(X), np.inf), np.full(len(X), np.inf)
        P = X[feas_prev]
        vm, vs = Vmax[feas_prev], Vsum[feas_prev]
        for y in np.nonzero(np.isfinite(R[i]))[0]:
            ok = (P <= X[y]).all(axis=1)
            if ok.any():
                nm[y] = max(R[i][y], vm[ok].min())
                ns[y] = R[i][y] + vs[ok].min()
        Vmax, Vsum = nm, ns
    pon_max, pon_mean = float(Vmax.min()), float(Vsum.min() / len(Bs))
    # chain of exact optima nested?  (exists chain with zero regret at every level)
    # greedy nested sequence (training objective, same months)
    pol = Policy('efficiency_x1', months=(7,), training=[dict(year=2025, model=t['model'], tourism_scale=1.0)])
    _, info = policy_greedy({2025: case}, pol, fp, max(Bs))
    rows = []
    D = case.demand(DemandParams(), (7,))
    w = E.DAYS[[7]][None, :]
    for i, B in enumerate(Bs):
        dn, _, _ = _implement_prefix(case, case.incumbent().copy(), info['trace'], 0, B, fp)
        qn = float((simulate(case, dn, D, bp, fp)['served_cell'] * w).sum())
        dg, _ = policy_greedy({2025: case}, pol, fp, B)
        qg = float((simulate(case, dg, D, bp, fp)['served_cell'] * w).sum())
        rows.append(dict(experiment='X1_tiny_exact', seed=t['seed'], model=t['model'], budget=B, designs=len(X), F_star=Fs[i],
                         greedy_static=qg, regret_greedy_static=(Fs[i] - qg) / Fs[i], greedy_nested=qn,
                         regret_greedy_nested=(Fs[i] - qn) / Fs[i], price_of_nestedness_max=pon_max,
                         price_of_nestedness_mean=pon_mean, certificate='exhaustive enumeration'))
    return rows


# ------------------------------------------------------------------------------------------------ X2 / X3
def x2_task(t):
    cases = cases_for(t['districts'], t['incumbent'])
    fp = FacilityParams()
    pol = REFERENCE_POLICIES[t['policy']] if 'policy_obj' not in t else Policy.from_dict(t['policy_obj'])
    t0 = time.perf_counter()
    d, info = policy_greedy(cases, pol, fp, t['budget'])
    ev, r = heval(cases[2025], d, fp, t['budget'])
    g = gap_decomposition(allocate('ration_retry', cases[2025], d, cases[2025].demand(DemandParams()), BehaviourParams(), fp), E.DAYS)
    gc = gap_decomposition(allocate('ca_mnl', cases[2025], d, cases[2025].demand(DemandParams()), BehaviourParams(), fp), E.DAYS)
    n0 = cases[2025].incumbent()
    new_sites = int(((d.sum(axis=1) > 0) & (n0.sum(axis=1) == 0)).sum())
    added_at_existing = int((d - n0).clip(min=0)[n0.sum(axis=1) > 0].sum())
    added = int((d - n0).clip(min=0).sum())
    return [dict(experiment=t['exp'], typology=t['typology'], districts='|'.join(t['districts']), incumbent=t['incumbent'],
                 policy=pol.name, pa_target=t.get('pa_target'), budget=t['budget'], runtime_s=time.perf_counter() - t0,
                 evaluations=info['evaluations'], constraints_met=info['constraints_met'], train=json.dumps(info['final'], default=float),
                 n_cells=cases[2025].n_cells, n_sites=cases[2025].n_sites, new_sites=new_sites,
                 concentration_share=added_at_existing / added if added else np.nan,
                 nominal_gap=json.dumps({k: v / g['potential'] for k, v in g.items() if k not in ('potential', 'capacity')}),
                 nominal_gap_ca_mnl=json.dumps({k: v / gc['potential'] for k, v in gc.items() if k not in ('potential', 'capacity')}),
                 **ev)]


# ------------------------------------------------------------------------------------------------ X4 / X5
def x4_task(t):
    cases = cases_for(t['districts'], t['incumbent'])
    fp = FacilityParams()
    pol = REFERENCE_POLICIES[t['policy']]
    rows = []
    cache = {}
    _, ninfo = policy_greedy(cases, _final_year(pol), fp, t["plan_budget"])
    nested_trace = ninfo['trace']
    static = {}
    for path_b in t['paths']:
        Btot = float(sum(path_b))
        if Btot not in static:
            ds, _ = policy_greedy(cases, _final_year(pol), fp, Btot)
            static[Btot] = (ds, heval(cases[2030], ds, fp, Btot)[0])
        path = [dict(year=2025, budget=float(path_b[0]))] + [dict(year=2030, budget=float(b)) for b in path_b[1:]]
        mean_future = t['forecast_mean']
        for appr in t['approaches']:
            st = run_path(cases, pol, fp, path, appr, forecast=lambda s, h, n=len(path): mean_future * (n - 1 - s),
                          nested_trace=nested_trace, static_cache=cache, rho=t.get('rho', 0.2),
                          policies=[REFERENCE_POLICIES[p] for p in t['policy_seq']] if t.get('policy_seq') else None)
            dfin = st[-1]['design']
            ev, _ = heval(cases[2030], dfin, fp, Btot)
            Fs = static[Btot][1]['ho_served']
            rg = regret(Fs, ev['ho_served'])
            rows.append(dict(experiment=t['exp'], typology=t['typology'], incumbent=t['incumbent'], policy=pol.name,
                             policy_seq='>'.join(t.get('policy_seq') or []), path='+'.join(f'{b:g}' for b in path_b),
                             total_budget=Btot, approach=appr, rho=t.get('rho'), spent=st[-1]['spent_total'], carry=st[-1]['carry'],
                             moves=sum(len(s['moves']) for s in st), F_star_static=Fs, regret=rg['regret'], regret_note=rg['note'],
                             static_served_by_scenario=static[Btot][1]['ho_served_by_scenario'], benchmark_certified=False,
                             stage_spent=json.dumps([round(s['spent_total'], 3) for s in st]), **ev))
    return rows


def _final_year(pol):
    from .planning import _with_year
    return _with_year(pol, 2030)


# ------------------------------------------------------------------------------------------------ X6
def x6_task(t):
    rng = np.random.default_rng(t['seed'])
    rows = []
    for i in range(t['n']):
        ops = MachineOps(rate_per_min=rng.uniform(15, 60), hours_per_day=rng.uniform(10, 16), availability=rng.uniform(0.85, 0.99),
                         storage=rng.uniform(600, 3000), emptyings_per_day=rng.choice([1, 2, 3]),
                         containers_per_visit=rng.uniform(5, 30), handling_min=rng.uniform(0.2, 1.5),
                         service_cs2=rng.uniform(0.2, 1.0), peak_hour_share=rng.uniform(0.10, 0.25))
        for wq in (1.0, 3.0):
            u = ops.utilisation_target(wq_max_min=wq, rho_max=0.85)
            rows.append(dict(experiment='X6_utilisation', draw=i, wq_max=wq, target=u, c_eff=ops.c_eff(), binding=ops.binding(),
                             **{k: v for k, v in asdict(ops).items()}))
    return rows


# ------------------------------------------------------------------------------------------------ X7
def x7_task(t):
    base_cases = cases_for(t['districts'], t['incumbent'], years=(2025,))
    rows = []
    for factor, levels in t['factors'].items():
        for lv in levels:
            fp, dp, bp, B, pol = FacilityParams(), DemandParams(), BehaviourParams(), t['budget'], REFERENCE_POLICIES['efficiency']
            cases = base_cases
            if factor == 'budget':
                B = lv
            elif factor == 'capacity_x':
                fp = replace(fp, throughput_day={k: v * lv for k, v in fp.throughput_day.items()},
                             storage_day={k: v * lv for k, v in fp.storage_day.items()})
            elif factor == 'population_x':
                c = base_cases[2025]
                c2 = replace(c, cells=c.cells.assign(pop=c.cells['pop'] * lv))
                cases = {2025: c2}
            elif factor == 'tourism_x':
                dp = replace(dp, tourism_scale=lv)
            elif factor == 'walk_kmh':
                bp = replace(bp, walk_kmh=lv)
            elif factor == 'district_floor':
                pol = Policy('floor', constraints=[dict(kind='district_floor', floor=lv, p=4)]) if lv > 0 else pol
            elif factor == 'injection':
                B = t['budget'] + lv
            d, info = policy_greedy(cases, pol, fp, B, dp=dp, bp=bp)
            c = cases[2025]
            # evaluator: the formal holdout; scenario demand multipliers apply on top of the modified inputs
            hs = [dict(s, dp=replace(s['dp'], tourism_scale=s['dp'].tourism_scale * dp.tourism_scale),
                       bp=replace(s['bp'], walk_kmh=bp.walk_kmh)) for s in holdout()]
            r = E.evaluate(c, d, hs, fp, B)
            s = r['summary']
            rows.append(dict(experiment='X7_oat', typology=t['typology'], factor=factor, level=lv, budget=B,
                             err=s['err'], served=s['served'], cu=s['cu'], pa15=s['pa_res_15'], rsf=s['rsf'], cost=s['cost'],
                             new_sites=int(((d.sum(axis=1) > 0) & (c.incumbent().sum(axis=1) == 0)).sum()),
                             machines_added=int((d - c.incumbent()).clip(min=0).sum()), saturated=s['saturated_sites'],
                             steps=len(info['trace'])))
    return rows


RUNNERS = dict(x1=x1_task, x2=x2_task, x4=x4_task, x6=x6_task, x7=x7_task)


def tasks(quick=False):
    T = []
    for seed in range(4 if quick else 12):
        for model in ('mnl', 'decay'):
            T.append(('x1', dict(seed=seed, model=model, budgets=[0.85, 1.7, 2.55, 3.4, 4.25])))
    B = 6.0
    for typ, dists in TYPOLOGY_REGIONS.items():
        for inc in INCUMBENTS:
            for p in REFERENCE_POLICIES:
                T.append(('x2', dict(exp='X2_policies', typology=typ, districts=dists, incumbent=inc, policy=p, budget=B)))
        for tgt in (0.3, 0.5, 0.7, 0.9):
            po = asdict(Policy(f'eps_pa15_{tgt}', constraints=[dict(kind='pa', tau=15, target=tgt)]))
            T.append(('x2', dict(exp='X3_pareto', typology=typ, districts=dists, incumbent='none', policy='eps', policy_obj=po,
                                 pa_target=tgt, budget=B)))
        paths = [(3, 0), (3, 1.5), (3, 3), (3, 6), (3, 3, 3)] if not quick else [(3, 0), (3, 3)]
        for pol in ('efficiency', 'accessibility', 'future_readiness') if not quick else ('efficiency',):
            T.append(('x4', dict(exp='X4_budget_uncertainty', typology=typ, districts=dists, incumbent='none', policy=pol,
                                 paths=paths, plan_budget=9.0, forecast_mean=3.0,
                                 approaches=['myopic', 'nested', 'rolling', 'perfect_info'])))
        for rho in (0.05, 0.3):
            T.append(('x4', dict(exp='X5_relocation_policy_change', typology=typ, districts=dists, incumbent='none',
                                 policy='efficiency', policy_seq=['efficiency', 'accessibility'], paths=[(3, 3)], plan_budget=6.0,
                                 forecast_mean=3.0, rho=rho, approaches=['nested', 'rolling', 'rolling_reloc'])))
    T.append(('x6', dict(seed=11, n=400 if not quick else 50)))
    for typ in ('seasonal_tourism', 'high_density_urban', 'dispersed_rural'):
        T.append(('x7', dict(typology=typ, districts=TYPOLOGY_REGIONS[typ], incumbent='none', budget=B,
                             factors=dict(budget=[2, 4, 6, 8, 12], capacity_x=[0.5, 1, 2, 4], population_x=[0.8, 1, 1.2],
                                          tourism_x=[0.7, 1, 1.3], walk_kmh=[3.6, 4.8, 6.0], district_floor=[0, 0.1, 0.2],
                                          injection=[0, 2, 4]))))
    return T


def _call(t):
    kind, task = t
    try:
        return dict(kind=kind, rows=RUNNERS[kind](task))
    except Exception:
        return dict(kind=kind, error=traceback.format_exc(), task=json.dumps(task, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(argv)
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty (no overwrite)')
    out.mkdir(parents=True, exist_ok=True)
    # warm caches serially (pair matrices)
    for y in (2025, 2030):
        build_case(1000, y, incumbent='none')
    T = tasks(a.quick)
    (out / 'config.json').write_text(json.dumps(dict(tasks=T, holdout_seed=E.FORMAL['holdout_seed'], n_holdout=E.FORMAL['n_holdout'],
                                                     thresholds=E.FORMAL['thresholds'], typology_regions=TYPOLOGY_REGIONS,
                                                     reference_policies={k: asdict(v) for k, v in REFERENCE_POLICIES.items()}),
                                                default=str, indent=1, ensure_ascii=False))
    (out / 'environment.json').write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
                                                          pandas=pd.__version__, started=time.strftime('%Y-%m-%d %H:%M:%S')), indent=1))
    t0 = time.time()
    res, errs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_call, sorted(T, key=lambda t: {'x4': 0, 'x7': 1, 'x2': 2, 'x1': 3, 'x6': 4}[t[0]])):
            if 'error' in r:
                errs.append(r)
            else:
                res.extend(r['rows'])
            print(f"{time.time() - t0:7.0f}s  {r['kind']}  rows={len(res)} errors={len(errs)}", flush=True)
    df = pd.DataFrame(res)
    for e, g in df.groupby('experiment'):
        g.dropna(axis=1, how='all').to_csv(out / f'{e}.csv', index=False)
    (out / 'errors.json').write_text(json.dumps(errs, indent=1))
    (out / 'run.json').write_text(json.dumps(dict(seconds=time.time() - t0, tasks=len(T), errors=len(errs)), indent=1))
    print('done', time.time() - t0, 'errors', len(errs))


if __name__ == '__main__':
    main()
