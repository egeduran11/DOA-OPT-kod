"""V2.1 simulator API (mounted into the existing V2 FastAPI app under /api/v21).

Everything returned is computed on request from processed real data + stated assumptions; simulated outcomes are
labelled as such and are never presented as empirical DOA performance.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..v2 import evaluate as E
from ..v2.behaviour import simulate, site_capacity
from ..v2.case import build_case
from ..v2.optimize import K, action_cost
from ..v2.params import BehaviourParams, DemandParams, FacilityParams
from ..v2.paths import ROOT
from .allocation import allocate, gap_decomposition
from .machine import MachineOps
from .planning import run_path
from .policy import REFERENCE_POLICIES, Policy, Scorer, policy_greedy
from .registry import parameters
from .typology import indicators, classify, RULES

router = APIRouter(prefix='/api/v21')
EXEC = ThreadPoolExecutor(max_workers=1)
JOBS: dict = {}
RESULTS21 = ROOT / 'results' / 'v21'
RUNS21 = RESULTS21 / 'simulator_runs'
LABEL = 'SIMULATED outcome under stated assumptions - not empirical DOA performance'


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    return o


@lru_cache(maxsize=12)
def get_case(year, districts, incumbent):
    return build_case(1000, year, districts=list(districts) or None, incumbent=incumbent)


@lru_cache(maxsize=1)
def typology_table():
    c25, c30 = get_case(2025, (), 'none'), get_case(2030, (), 'none')
    df = indicators(c25, c30)
    x, sel = classify(df)
    return x, sel


@router.get('/policies')
def policies():
    return _clean({k: asdict(v) for k, v in REFERENCE_POLICIES.items()})


@router.get('/parameters')
def params(unit: str | None = None, value: float | None = None):
    mt = dict(unit=unit, value=value) if unit or value is not None else None
    return _clean(parameters(mt))


@router.get('/typology')
def typology():
    x, sel = typology_table()
    return _clean(dict(table=x.to_dict(orient='records'), selection=sel, rules=RULES,
                       note='Rules/thresholds are ASSUMED classification choices (v21/typology.py). Seasonality is identical '
                            'across districts by construction; growth uses WorldPop projections (weak).'))


class Stage(BaseModel):
    year: int = 2025
    budget: float = 3.0


class RunV21(BaseModel):
    districts: list[str] = Field(default_factory=lambda: ['Kemer'])
    incumbent: str = 'none'                       # none | osm | assumed_directory (HYPOTHETICAL)
    confirm_hypothetical: bool = False
    policy: str = 'efficiency'
    policy_json: dict | None = None
    stages: list[Stage] = Field(default_factory=lambda: [Stage(year=2025, budget=3.0), Stage(year=2030, budget=3.0)])
    approach: str = 'rolling'                     # rolling | myopic | nested | perfect_info | static
    forecast_mean: float = 3.0
    rho: float = 0.2
    holdout: str = 'formal'                       # formal (24) | quick (6)
    capacity_x: float = 1.0
    population_x: float = 1.0
    tourism_x: float = 1.0
    walk_kmh: float = 4.8
    district_floor: float = 0.0
    ops: dict = Field(default_factory=dict)
    monthly_target_value: float | None = None
    monthly_target_unit: str = 'unit pending'     # containers_per_machine_per_day | containers_per_machine_per_month | percent_of_capacity | unit pending


def _setup(cfg: RunV21):
    if cfg.incumbent == 'assumed_directory' and not cfg.confirm_hypothetical:
        raise ValueError('assumed_directory places directory COUNTS at chain supermarkets - hypothetical locations. '
                         'Set confirm_hypothetical=true to use it.')
    years = sorted({s.year for s in cfg.stages} | {2025})
    cases = {}
    for y in years:
        c = get_case(y, tuple(sorted(cfg.districts)), cfg.incumbent)
        if cfg.population_x != 1.0:
            c = replace(c, cells=c.cells.assign(pop=c.cells['pop'] * cfg.population_x))
        cases[y] = c
    fp = FacilityParams()
    if cfg.capacity_x != 1.0:
        fp = replace(fp, throughput_day={k: v * cfg.capacity_x for k, v in fp.throughput_day.items()},
                     storage_day={k: v * cfg.capacity_x for k, v in fp.storage_day.items()})
    dp = DemandParams(tourism_scale=cfg.tourism_x)
    bp = BehaviourParams(walk_kmh=cfg.walk_kmh)
    pol = Policy.from_dict(cfg.policy_json) if cfg.policy_json else REFERENCE_POLICIES[cfg.policy]
    if cfg.district_floor > 0:
        pol = Policy.from_dict({**asdict(pol), 'name': pol.name + f'+floor{cfg.district_floor}',
                                'constraints': list(pol.constraints) + [dict(kind='district_floor', floor=cfg.district_floor, p=4)]})
    return cases, fp, dp, bp, pol


def _site_category(case, d, j):
    s = case.sites.iloc[j]
    n0 = case.incumbent()[j].sum()
    if s.source == 'existing_osm':
        cat = 'osm_reported_facility'
    elif n0 > 0:
        cat = 'hypothetical_incumbent'
    elif d[j].sum() > 0:
        cat = 'proposed_new_site'
    else:
        cat = 'candidate_unverified'
    if n0 > 0 and d[j].sum() > n0:
        cat += '+capacity_expansion'
    return cat


def _explain(case, d, d_before, j, fp, dp, bp, pol, trace_by_site, D, w, scorer):
    """Computed quantities for one changed site + clearly separated heuristic interpretation."""
    tw = case.travel_minutes(replace(bp, mode='walk'))
    m = case.ps == j
    cells = case.pc[m]
    t = tw[m]
    pop = case.cells['pop'].values
    near15 = cells[t <= 15]
    r1 = simulate(case, d, D, bp, fp)
    d0 = d.copy(); d0[j] = d_before[j]
    r0 = simulate(case, d0, D, bp, fp)
    Q1, Q0 = float((r1['served_cell'] * w).sum()), float((r0['served_cell'] * w).sum())
    qj = float((r1['served_site'][j] * w).sum() - (r0['served_site'][j] * w).sum())
    cap = site_capacity(d, fp)[j]
    util = r1['served_site'][j] / cap if cap > 0 else np.zeros(r1['served_site'].shape[1])
    a1, best1 = E.accessibility(case, d, taus=(15,))
    a0, best0 = E.accessibility(case, d0, taus=(15,))
    dist = case.cells.district.values
    sd = case.sites.district.iloc[j]
    md = dist == sd
    rate1 = float((r1['served_cell'][md] * w).sum() / max((D[md] * w).sum(), 1e-9))
    rate0 = float((r0['served_cell'][md] * w).sum() / max((D[md] * w).sum(), 1e-9))
    xy = case.sites[['x', 'y']].values
    dd = np.hypot(*(xy - xy[j]).T)
    nb = [int(k) for k in np.nonzero((dd <= 1000) & (dd > 0) & (d.sum(axis=1) > 0))[0]]
    pen1, pen0 = scorer(d)['penalty'], scorer(d0)['penalty']
    computed = dict(
        residents_within_15min_walk=float(pop[near15].sum()),
        potential_demand_within_15min_per_day=float(D[near15].mean(axis=1).sum()),
        mean_walk_minutes_residents_within_10km_network=(float(np.average(t[np.isfinite(t)], weights=np.maximum(pop[cells][np.isfinite(t)], 1e-9)))
                                               if np.isfinite(t).any() else None),
        open_facilities_within_1km=[dict(site=k, category=_site_category(case, d, k), machines=int(d[k].sum())) for k in nb],
        machines=dict(auto=int(d[j, 0]), manual=int(d[j, 1]), added_auto=int(d[j, 0] - d_before[j, 0]), added_manual=int(d[j, 1] - d_before[j, 1])),
        capacity_per_day=float(cap), utilisation_by_training_month=[float(u) for u in util],
        investment_cost=float(E.design_cost(case, d, fp) - E.design_cost(case, d0, fp)),
        net_additional_system_returns=Q1 - Q0, site_throughput_gain=qj, redistributed_from_other_sites=qj - (Q1 - Q0),
        nra=(Q1 - Q0) / qj if abs(qj) > 1e-9 else None,
        newly_within_15min_residents=float((a1['pa_res_15'] - a0['pa_res_15']) * pop.sum()),
        district=sd, district_served_share_with=rate1, district_served_share_without=rate0,
        policy_penalty_without_minus_with=float(pen0 - pen1),
        nominal_model=f'{bp.model}, training months (Feb, May, Aug, Nov), leave-this-site-change-out comparison')
    tr = trace_by_site.get(j, [])
    why = [dict(step=s['step'], phase=s['phase'], type=s['type'], ratio=s['ratio'], cost=s['cost'], alternatives=s['alternatives'])
           for s in tr]
    interp = []
    if computed['nra'] is not None and computed['nra'] > 0.98:
        interp.append('Added capacity was filled almost entirely by previously rejected/unserved demand (little redistribution).')
    if computed['redistributed_from_other_sites'] > 0.2 * max(qj, 1e-9):
        interp.append('A substantial part of this site\'s throughput was taken from other sites (cannibalisation).')
    if computed['policy_penalty_without_minus_with'] > 1e-9:
        interp.append('Removing this change would worsen the policy constraint penalty: low utilisation here may be policy-justified reserve.')
    if util.max() >= 0.999:
        interp.append('Saturated in at least one training month (rejected demand remains).')
    if any(a.get('tie') for s in tr for a in s['alternatives']):
        interp.append('At selection time at least one alternative had an identical ratio (tie) - the choice among them follows the tie rule, not a computed advantage.')
    return dict(computed=computed, selection=why,
                selection_note='lazy greedy: alternatives\' ratios are upper estimates and may be stale' if why else
                'action came from a precomputed plan or final fill step (no per-step alternatives recorded for this approach)',
                heuristic_interpretation=interp)


def _run(cfg: RunV21, progress=None):
    cases, fp, dp, bp, pol = _setup(cfg)
    path = [dict(year=s.year, budget=float(s.budget)) for s in cfg.stages]
    yf = path[-1]['year']
    case = cases[yf]
    x0 = case.incumbent().copy()
    t0 = time.perf_counter()
    if cfg.approach == 'static':
        d, info = policy_greedy(cases, pol, fp, sum(p['budget'] for p in path), start=x0, dp=dp, bp=bp)
        stages = [dict(stage=1, year=yf, budget_increment=sum(p['budget'] for p in path), design=d, trace=info['trace'], moves=[])]
    else:
        nested_trace = None
        if cfg.approach == 'nested':
            _, ni = policy_greedy(cases, pol, fp, sum(p['budget'] for p in path) + cfg.forecast_mean, start=x0, dp=dp, bp=bp)
            nested_trace = ni['trace']
        stages = run_path(cases, pol, fp, path, cfg.approach, forecast=lambda s, h, n=len(path): cfg.forecast_mean * (n - 1 - s),
                          nested_trace=nested_trace, rho=cfg.rho)
    opt_rt = time.perf_counter() - t0
    d = stages[-1]['design']
    n_h = E.FORMAL['n_holdout'] if cfg.holdout == 'formal' else 6
    hs = [dict(s, dp=replace(s['dp'], tourism_scale=s['dp'].tourism_scale * cfg.tourism_x), bp=replace(s['bp'], walk_kmh=cfg.walk_kmh))
          for s in E.sample_scenarios(E.FORMAL['holdout_seed'], n_h)]
    B = sum(p['budget'] for p in path)
    ev1 = E.evaluate(case, d, hs, fp, B)
    ev0 = E.evaluate(case, x0, hs, fp, 0.0)
    months = (1, 4, 7, 10)
    D = case.demand(dp, months)
    w = E.DAYS[list(months)][None, :]
    scorer = Scorer(cases, Policy.from_dict({**asdict(pol), 'training': [dict(t, year=yf) for t in pol.training]})
                    if len({t.get('year', 2025) for t in pol.training}) == 1 else pol, fp, dp, bp)
    trace_by_site = {}
    for st in stages:
        for s in st.get('trace', []) or []:
            trace_by_site.setdefault(s['site'], []).append(s)
    changed = np.nonzero((d != x0).any(axis=1))[0]
    expl = {int(j): _explain(case, d, x0, j, fp, dp, bp, pol, trace_by_site, D, w, scorer) for j in changed[:40]}
    # nominal maps (identical cells, identical scale) before/after, August
    Dm = case.demand(dp, (7,))
    rb, ra = simulate(case, x0, Dm, bp, fp), simulate(case, d, Dm, bp, fp)
    cells = case.cells
    fb = np.divide(rb['served_cell'][:, 0], Dm[:, 0], out=np.zeros(case.n_cells), where=Dm[:, 0] > 0)
    fa = np.divide(ra['served_cell'][:, 0], Dm[:, 0], out=np.zeros(case.n_cells), where=Dm[:, 0] > 0)
    # utilisation / queue diagnostics (nominal model, 12 months)
    D12 = case.demand(dp)
    r12 = simulate(case, d, D12, bp, fp)
    cap = site_capacity(d, fp)
    ops = MachineOps(**{k: v for k, v in cfg.ops.items() if k in MachineOps.__dataclass_fields__})
    diag = []
    for j in np.nonzero(d.sum(axis=1) > 0)[0]:
        load = r12['served_site'][j]
        nm = int(d[j].sum())
        peak = float(load.max())
        q = ops.peak_queue(peak / max(nm, 1))
        util_m = load / cap[j] if cap[j] > 0 else load * 0
        rej = float(np.maximum(r12['lost_cell'][case.pc[case.ps == j]].sum(), 0)) if False else None
        row = dict(site=int(j), category=_site_category(case, d, j), machines=nm, capacity_day=float(cap[j]),
                   mean_daily_load=float(load.mean()), peak_month_daily_load=peak, peak_month=int(load.argmax()) + 1,
                   util_mean=float(util_m.mean()), util_peak=float(util_m.max()), queue_rho_peak_hour=q['rho'],
                   queue_wait_min_peak_hour=q['wq_min'], saturated_months=int((util_m >= 0.999).sum()),
                   flag=('overload (saturated, demand rejected)' if util_m.max() >= 0.999 else
                         'queue risk (peak-hour rho > 0.85)' if q['rho'] > 0.85 else
                         'low utilisation (<30 % mean)' if util_m.mean() < 0.3 else 'normal'))
        if cfg.monthly_target_value is not None:
            u = cfg.monthly_target_unit
            per_m = load / max(nm, 1)
            val = (per_m.mean() if u == 'containers_per_machine_per_day' else (per_m * E.DAYS).mean() if u == 'containers_per_machine_per_month'
                   else util_m.mean() * 100 if u == 'percent_of_capacity' else None)
            row['monthly_target'] = dict(value=cfg.monthly_target_value, unit=u, achieved=val,
                                         note=None if val is not None else 'unit pending clarification: not compared')
        diag.append(row)
    gap = {m: gap_decomposition(allocate(m, case, d, D12, replace(bp, model='mnl'), fp), E.DAYS) for m in ('ration_retry', 'ca_mnl')}
    sites = []
    n0 = x0.sum(axis=1)
    for j in np.nonzero((d.sum(axis=1) > 0) | (n0 > 0))[0]:
        s = case.sites.iloc[j]
        sites.append(dict(i=int(j), lon=float(s.lon), lat=float(s.lat), name=s.get('name'), site_class=s.site_class,
                          district=s.district, category=_site_category(case, d, j), auto=int(d[j, 0]), manual=int(d[j, 1]),
                          n0_auto=int(x0[j, 0]), n0_manual=int(x0[j, 1]), verification=s.get('verification_status')))
    keep = ('err', 'served', 'potential', 'cu', 'rsf', 'sr', 'pa_res_5', 'pa_res_10', 'pa_res_15', 'pa_res_30', 'psr', 'cost',
            'capacity_lost', 'behavioural_nonreturn', 'n_sites_open', 'saturated_sites', 'err_p10')
    stage_out = []
    prev = x0
    for st in stages:
        dd_ = st['design']
        added = [dict(site=int(j), auto=int(dd_[j, 0] - prev[j, 0]), manual=int(dd_[j, 1] - prev[j, 1]),
                      action='capacity_expansion' if prev[j].sum() > 0 else 'open_site')
                 for j in np.nonzero((dd_ > prev).any(axis=1))[0]]
        stage_out.append(dict(stage=st['stage'], year=st.get('year'), budget_increment=st.get('budget_increment'),
                              cumulative_budget=st.get('cumulative_budget'), spent_total=st.get('spent_total', E.design_cost(case, dd_, fp)),
                              carry=st.get('carry'), added=added, moves=st.get('moves', [])))
        prev = dd_
    return dict(label=LABEL, config=cfg.model_dump(), policy=asdict(pol), optimisation_seconds=opt_rt,
                certificate='none (heuristic lazy greedy, best of 2 tie rules)',
                before=dict(summary={k: ev0['summary'][k] for k in keep}, districts=ev0['districts']),
                after=dict(summary={k: ev1['summary'][k] for k in keep}, districts=ev1['districts']),
                holdout=dict(n=n_h, seed=E.FORMAL['holdout_seed'], thresholds=E.FORMAL['thresholds'],
                             note='same holdout scenarios for before and after; PSR thresholds are the predeclared V2.0 values'),
                stages=stage_out, explanations=expl, utilisation=diag, gap=gap, sites=sites,
                cells=dict(lon=cells.lon.values.round(5), lat=cells.lat.values.round(5), before=fb.round(4), after=fa.round(4),
                           demand=Dm[:, 0].round(2), district=cells.district.values.tolist()),
                map_note='August, nominal parameters (MNL); identical cells and colour scale [0, 1] in both maps')


def _job(jid, fn):
    st = JOBS[jid]
    try:
        st.update(status='running', t0=time.time())
        res = fn()
        st.update(status='done', result=_clean(res), seconds=time.time() - st['t0'])
        RUNS21.mkdir(parents=True, exist_ok=True)
        (RUNS21 / f'{jid}.json').write_text(json.dumps(st['result'], ensure_ascii=False))
    except Exception as e:
        st.update(status='error', error=f'{e}', trace=traceback.format_exc())


def _submit(fn, meta):
    jid = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    JOBS[jid] = dict(id=jid, status='queued', **meta)
    EXEC.submit(_job, jid, fn)
    return dict(id=jid)


@router.post('/run')
def run(cfg: RunV21):
    try:
        _setup(cfg)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    return _submit(lambda: _run(cfg), dict(kind='run', policy=cfg.policy, districts=cfg.districts))


class OAT(BaseModel):
    base: RunV21
    factor: str                                    # budget | capacity_x | population_x | tourism_x | walk_kmh | district_floor | injection
    level: float


@router.post('/oat')
def oat(o: OAT):
    def fn():
        b = o.base.model_copy(deep=True)
        v = o.base.model_copy(deep=True)
        if o.factor == 'budget':
            v.stages = [Stage(year=b.stages[-1].year, budget=o.level)]
            b.stages = [Stage(year=b.stages[-1].year, budget=sum(s.budget for s in b.stages))]
            b.approach = v.approach = 'static'
        elif o.factor == 'injection':
            v.stages = list(b.stages[:-1]) + [Stage(year=b.stages[-1].year, budget=b.stages[-1].budget + o.level)]
        elif o.factor in ('capacity_x', 'population_x', 'tourism_x', 'walk_kmh', 'district_floor'):
            setattr(v, o.factor, o.level)
        else:
            raise ValueError(f'unknown factor {o.factor}')
        rb, rv = _run(b), _run(v)
        sb, sv = rb['after']['summary'], rv['after']['summary']
        keys = ('err', 'served', 'pa_res_15', 'rsf', 'cu', 'saturated_sites', 'n_sites_open', 'cost')
        delta = {k: (sv[k] - sb[k]) if sv[k] is not None and sb[k] is not None else None for k in keys}
        ab = {s['i']: (s['auto'], s['manual']) for s in rb['sites']}
        av = {s['i']: (s['auto'], s['manual']) for s in rv['sites']}
        changed = [dict(site=i, base=ab.get(i, (0, 0)), varied=av.get(i, (0, 0))) for i in sorted(set(ab) | set(av)) if ab.get(i) != av.get(i)]
        improved = [k for k in ('err', 'served', 'pa_res_15', 'rsf') if delta[k] is not None and delta[k] > 1e-9]
        worse = [k for k in ('err', 'served', 'pa_res_15', 'rsf') if delta[k] is not None and delta[k] < -1e-9]
        return dict(label=LABEL, factor=o.factor, level=o.level, base=dict(summary=sb, config=rb['config']),
                    varied=dict(summary=sv, config=rv['config']), delta=delta, sites_changed=changed,
                    what_changed=f'only {o.factor} -> {o.level}; all other inputs, the policy and the holdout scenarios held fixed',
                    why_solution_changed=f'{len(changed)} site(s) received a different machine allocation; '
                                         f'see sites_changed and the per-site explanations of each run',
                    improved=improved, deteriorated=worse, base_run=rb, varied_run=rv)
    return _submit(fn, dict(kind='oat', factor=o.factor, level=o.level))


@router.get('/job/{jid}')
def job(jid: str):
    if jid not in JOBS:
        p = RUNS21 / f'{jid}.json'
        if p.exists():
            return dict(id=jid, status='done', result=json.loads(p.read_text()))
        raise HTTPException(404, 'unknown job')
    st = JOBS[jid]
    return _clean({k: v for k, v in st.items() if k != 'trace' or st['status'] == 'error'})


@router.get('/experiments')
def experiments():
    """Aggregated tables from completed V2.1 experiment runs (results/v21/*_main)."""
    out = []
    for d in sorted(RESULTS21.glob('*_main')):
        item = dict(name=d.name)
        f = d / 'X4_budget_uncertainty.csv'
        if f.exists():
            x = pd.read_csv(f)
            item['regret'] = (x.groupby(['typology', 'policy', 'approach', 'total_budget'])['regret'].mean().reset_index()
                              .to_dict(orient='records'))
        f = d / 'X2_policies.csv'
        if f.exists():
            x = pd.read_csv(f)
            item['policies'] = x[['typology', 'incumbent', 'policy', 'ho_served', 'ho_err', 'ho_pa_res_15', 'ho_rsf',
                                  'constraints_met', 'new_sites', 'concentration_share']].to_dict(orient='records')
        f = d / 'X3_pareto.csv'
        if f.exists():
            x = pd.read_csv(f)
            item['pareto'] = x[['typology', 'pa_target', 'ho_served', 'ho_pa_res_15', 'constraints_met']].to_dict(orient='records')
        f = d / 'X1_tiny_exact.csv'
        if f.exists():
            x = pd.read_csv(f)
            item['tiny_exact'] = (x.groupby(['model', 'budget'])[['regret_greedy_static', 'regret_greedy_nested',
                                                                 'price_of_nestedness_max']].agg(['mean', 'max'])
                                  .round(4).reset_index().to_dict(orient='split'))
        f = d / 'X6_utilisation.csv'
        if f.exists():
            x = pd.read_csv(f)
            item['utilisation_targets'] = x.groupby('wq_max').target.describe(percentiles=[.1, .5, .9]).reset_index().to_dict(orient='records')
        out.append(item)
    return _clean(out)
