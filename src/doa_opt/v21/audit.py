"""V2.1 independent audit computations (research/V2_1_MATH_AUDIT.md).

    PYTHONPATH=src .venv/bin/python -m doa_opt.v21.audit --out results/v21/<dir> [--n-random 3000]

A1  re-derive the V2.0 headline claims from the stored raw outputs (results/v2/2026-12-02_main)
A2  random tiny-instance monotonicity study: P[served(S + one machine) < served(S)] per mechanism/model
A3  replay of the V2.0 E4 greedy sequence on Antalya under every allocation mechanism
A4  gap decomposition of the V2.0 E1 B=50 designs (behavioural non-return vs aggregate shortage vs spatial loss)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..v2.params import BehaviourParams, DemandParams, FacilityParams
from ..v2.paths import ROOT
from .allocation import TinyCase, allocate, served_total, gap_decomposition

V2 = ROOT / 'results/v2/2026-12-02_main'
MECH_DECAY = ('ration_retry', 'ration_retry_consistent', 'full_redistribution', 'ideal_lp')
MECH_MNL = ('ration_retry', 'ration_retry_consistent', 'full_redistribution', 'ca_mnl', 'ideal_lp')


# ---------------------------------------------------------------- A1
def reproduce_v2_claims():
    rows = pd.read_csv(V2 / 'raw_rows.csv', low_memory=False)
    e1 = pd.read_csv(V2 / 'summary_E1.csv')
    out = []

    def add(claim, reported, recomputed, source, status):
        out.append(dict(claim=claim, reported=reported, recomputed=recomputed, source=source, status=status))

    b50 = e1[(e1.budget == 50) & (e1.incumbent == 'assumed_directory')].set_index('algorithm')
    add('B=50 assumed: ERR mclp_milp vs behaviour_greedy', '16.46% vs 16.51%',
        f"{b50.loc['mclp_milp','ho_err']:.4%} vs {b50.loc['behaviour_greedy','ho_err']:.4%}", 'summary_E1.csv', 'recomputed from stored output')
    add('B=50 assumed: PA15 mclp_milp vs behaviour_greedy', '59.4% vs 26.7%',
        f"{b50.loc['mclp_milp','ho_pa_res_15']:.2%} vs {b50.loc['behaviour_greedy','ho_pa_res_15']:.2%}", 'summary_E1.csv', 'recomputed from stored output')
    add('PSR = 0 for every E1 design', 'all 0', f"max PSR = {e1.ho_psr.max():.3f} over {len(e1)} rows", 'summary_E1.csv', 'recomputed from stored output')
    add('PA15 >= 0.50 reached by', 'MCLP only (B=50)',
        ', '.join(f"{r.algorithm}/B{int(r.budget)}/{r.incumbent[:3]}" for r in e1[e1.ho_pa_res_15 >= 0.5].itertuples()) or 'none',
        'summary_E1.csv', 'recomputed')
    add('RSF >= 0.10 reached by', '(floor variant only)',
        ', '.join(f"{r.algorithm}/B{int(r.budget)}/{r.incumbent[:3]}" for r in e1[e1.ho_rsf >= 0.10].itertuples()) or 'none',
        'summary_E1.csv', 'recomputed')
    bg = e1[e1.algorithm == 'behaviour_greedy']
    add('Antalya behaviour_greedy concentration share', '1.0', f"{bg.concentration_share.min():.3f}-{bg.concentration_share.max():.3f}",
        'summary_E1.csv', 'recomputed')
    e4 = pd.read_csv(V2 / 'summary_E4.csv')
    add('E4 NRA (decay) min / (mnl) mean', '-0.032 / 1.000',
        ' / '.join(f"{r.model}: min {r.nra_min:.4f} mean {r.nra_mean:.4f}" for r in e4.itertuples()), 'summary_E4.csv', 'recomputed')
    e6 = rows[rows.experiment == 'E6_multiperiod']
    if len(e6) and 'fec' in e6:
        add('E6 FEC', '0.9943', ', '.join(f'{v:.4f}' for v in e6.fec.dropna()), 'raw_rows.csv', 'recomputed; both plans heuristic -> uncertified')
    vm = rows[(rows.experiment == 'E1_algorithms') & (rows.algorithm == 'v1_milp')]
    add('v1_milp non-optimal statuses', 'one limit_feasible', ', '.join(f"B{int(r.budget)}/{r.incumbent}:{r.status}" for r in vm.itertuples()),
        'raw_rows.csv', 'recomputed')
    return pd.DataFrame(out)


# ---------------------------------------------------------------- A2
def random_instance(rng, n_cells=None, n_sites=None):
    n_cells = n_cells or int(rng.integers(1, 6))
    n_sites = n_sites or int(rng.integers(2, 5))
    xy_c, xy_s = rng.random((n_cells, 2)) * 3000, rng.random((n_sites, 2)) * 3000
    pc, ps, t = [], [], []
    for i in range(n_cells):
        for j in range(n_sites):
            pc.append(i); ps.append(j); t.append(np.hypot(*(xy_c[i] - xy_s[j])) / 80.0)   # 80 m/min
    D = rng.uniform(50, 400, size=(n_cells, 1))
    design = np.zeros((n_sites, 2), int)
    for j in range(n_sites):
        if rng.random() < 0.6:
            design[j, int(rng.integers(0, 2))] = int(rng.integers(1, 4))
    if design.sum() == 0:
        design[0, 0] = 1
    return TinyCase(pc, ps, t, n_cells, n_sites), D, design


def monotonicity_study(n=3000, seed=20261203):
    rng = np.random.default_rng(seed)
    rec = []
    for it in range(n):
        case, D, design = random_instance(rng)
        capm = float(rng.choice([20.0, 60.0, 150.0]))
        fp = FacilityParams(throughput_day={'auto': capm, 'manual': capm * 0.7}, storage_day={'auto': 1e12, 'manual': 1e12},
                            availability={'auto': 1.0, 'manual': 1.0})
        j = int(rng.integers(0, case.n_sites)); k = int(rng.integers(0, 2))
        new = design.copy(); new[j, k] += 1
        action = 'add_capacity' if design[j].sum() > 0 else 'open_site'
        share = float(rng.uniform(0.2, 0.8)); beta = float(rng.uniform(0.03, 0.2))
        for model, mechs in (('decay', MECH_DECAY), ('mnl', MECH_MNL)):
            for theta, gap in ((0.0, 0.0), (0.3, 0.4)):
                if model == 'decay' and theta > 0:
                    continue
                bp = BehaviourParams(model=model, beta=beta, retry_share=share, v0=float(rng.uniform(-1, 1)), theta=theta,
                                     a_auto=1.0, a_manual=1.0 - gap, p_max=0.85)
                for mech in mechs:
                    q0 = served_total(mech, case, design, D, bp, fp)
                    q1 = served_total(mech, case, new, D, bp, fp)
                    rec.append(dict(it=it, model=model, utility_spec='homogeneous' if theta == 0 else 'theta0.3_gap0.4',
                                    mechanism=mech, action=action, added_type=('auto', 'manual')[k],
                                    mixes_type=bool(design[j, 1 - k] > 0), q0=q0, q1=q1, dq=q1 - q0, rel=(q1 - q0) / max(q0, 1e-9)))
    df = pd.DataFrame(rec)
    tol = 1e-7
    summ = (df.assign(viol=df.rel < -tol).groupby(['model', 'utility_spec', 'mechanism', 'action', 'mixes_type'])
            .agg(n=('viol', 'size'), violations=('viol', 'sum'), worst_rel=('rel', 'min')).reset_index())
    summ['violation_rate'] = summ.violations / summ.n
    return df, summ


# ---------------------------------------------------------------- A3
def replay_e4(incumbent='assumed_directory'):
    from ..v2.case import build_case
    from ..v2.evaluate import DAYS
    rows = pd.read_csv(V2 / 'raw_rows.csv', low_memory=False)
    e4 = rows[(rows.experiment == 'E4_marginal') & (rows.model == 'mnl') & (rows.incumbent == incumbent)].sort_values('step')
    case = build_case(1000, 2025, incumbent=incumbent)
    fp, dp, bp0 = FacilityParams(), DemandParams(), BehaviourParams()
    D = case.demand(dp)                          # containers per DAY per month (capacities are per day); weighted by DAYS
    sid = {s: i for i, s in enumerate(case.sites.site_id)}
    cur = case.incumbent().copy()
    out = []
    for r in e4.itertuples():
        j, k = sid[r.site], (0 if r.type == 'auto' else 1)
        new = cur.copy(); new[j, k] += 1
        for model, mechs in (('decay', MECH_DECAY), ('mnl', MECH_MNL)):
            bp = replace(bp0, model=model)
            for mech in mechs:
                if mech == 'ideal_lp':
                    continue                      # province LP x 12 months x 23 steps: omitted (monotone by construction)
                q0 = served_total(mech, case, cur, D, bp, fp, DAYS); q1 = served_total(mech, case, new, D, bp, fp, DAYS)
                out.append(dict(step=int(r.step), site=r.site, district=r.district, type=r.type, action=r.action,
                                model=model, mechanism=mech, q0=q0, q1=q1, delta_q=q1 - q0))
        cur = new
    return pd.DataFrame(out)


# ---------------------------------------------------------------- A4
def decompose_e1(budget=50, incumbent='assumed_directory'):
    from ..v2.case import build_case
    from ..v2.evaluate import DAYS
    des = pd.read_csv(V2 / 'raw_design.csv')
    case = build_case(1000, 2025, incumbent=incumbent)
    sid = {s: i for i, s in enumerate(case.sites.site_id)}
    fp, dp = FacilityParams(), DemandParams()
    D = case.demand(dp)
    out = []
    for alg in ('mclp_milp', 'behaviour_greedy', 'density_placement', 'net_decay_greedy'):
        d = des[(des.experiment == 'E1_algorithms') & (des.algorithm == alg) & (des.budget == budget)
                & (des.incumbent == incumbent) & (des.seed == 0)]
        if d.empty:
            continue
        x = case.incumbent().copy()                  # raw_design lists the designed sites; others keep the incumbent
        for r in d.itertuples():
            x[sid[r.site_id]] = (r.auto, r.manual)
        for model, mechs in (('decay', ('ration_retry', 'full_redistribution')), ('mnl', ('ration_retry', 'full_redistribution', 'ca_mnl'))):
            for mech in mechs:
                g = gap_decomposition(allocate(mech, case, x, D, BehaviourParams(model=model), fp), DAYS)
                out.append(dict(algorithm=alg, model=model, mechanism=mech, **{k: v / g['potential'] if k not in ('potential', 'capacity') else v for k, v in g.items()}))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-random', type=int, default=3000)
    ap.add_argument('--skip-antalya', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty (no overwrite)')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = {}
    reproduce_v2_claims().to_csv(out / 'A1_v2_claims.csv', index=False)
    df, s = monotonicity_study(a.n_random)
    df.to_csv(out / 'A2_monotonicity_raw.csv', index=False); s.to_csv(out / 'A2_monotonicity_summary.csv', index=False)
    log['A2_s'] = round(time.time() - t0, 1)
    if not a.skip_antalya:
        decompose_e1().to_csv(out / 'A4_gap_decomposition_E1_B50.csv', index=False); log['A4_s'] = round(time.time() - t0, 1)
        replay_e4().to_csv(out / 'A3_e4_replay.csv', index=False); log['A3_s'] = round(time.time() - t0, 1)
    (out / 'run.json').write_text(json.dumps(dict(args=vars(a), timing=log, seed=20261203), indent=1))
    print(json.dumps(log))


if __name__ == '__main__':
    main()
