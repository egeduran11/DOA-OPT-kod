"""E03 main runs (Phases A, B, D, E, G). Configuration fixed in results/collaboration/E03/E03_PREREGISTRATION.json.
    PYTHONPATH=src:scripts/collab python3 scripts/collab/e03_run.py OUT [workers]
"""
import json, sys, time, copy, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from e01_case import build_district_case
from e03_saa import Objective, saa_greedy, nominal, training, eval_sets, action_fraction, M4, M12
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import simulate, site_capacity
from doa_opt.v2.params import FacilityParams

_C = {}


def case(dist):
    if dist not in _C:
        _C[dist] = build_district_case(dist, cache_dir='results/collaboration/E01/cache')
    return _C[dist]


def permuted(c, seed):
    p = np.random.default_rng(seed).permutation(c.n_sites)
    inv = np.empty_like(p); inv[p] = np.arange(len(p))
    c2 = copy.copy(c)
    c2.sites = c.sites.iloc[p].reset_index(drop=True)
    c2.ps = inv[c.ps].astype(np.int32)
    return c2, p


def evaluate_sets(c, d, fp):
    K_year = float(site_capacity(d, fp).sum() * 365.0)
    out = {}
    for name, sc in eval_sets().items():
        q, pot = [], []
        for s in sc:
            D = c.demand(s['dp'])
            r = simulate(c, d, D, s['bp'], fp)
            q.append(float((r['served_cell'] * E.DAYS[None, :]).sum(axis=1).sum()))
            pot.append(float((D * E.DAYS[None, :]).sum()))
        q = np.array(q)
        ratio = q / K_year if K_year > 0 else np.zeros_like(q)
        out[name] = dict(served=q.tolist(), potential=pot, mean=float(q.mean()), p10=float(np.quantile(q, 0.1)),
                         min=float(q.min()), CSF={str(e): float((ratio >= 1 - e).mean()) for e in (0.01, 0.05, 0.10)},
                         r_mean=float(ratio.mean()))
    return out, K_year


def describe(c, d, fp, B):
    n = d.sum(1)
    return dict(design=d.tolist(), cost=E.design_cost(c, d, fp), feasible=not E.check_feasible(c, d, fp, B), sites=int((n > 0).sum()),
                machines=int(n.sum()), auto=int(d[:, 0].sum()), CI=float(1 - (n > 0).sum() / n.sum()) if n.sum() else None,
                PA15=E.accessibility(c, d, taus=(15,))[0]['pa_res_15'], site_ids=sorted(c.sites.site_id.astype(str).values[n > 0].tolist()),
                cap_by_site={str(k): float(v) for k, v in zip(c.sites.site_id.values[n > 0], site_capacity(d, fp)[n > 0])})


def scen_for(t):
    return nominal() if t['obj'][0] == 'N' else training(t['seed'], t['n'])


def run(t):
    try:
        fp = FacilityParams()
        c0 = case(t['district'])
        months = M4 if t['obj'].endswith('4') else M12
        c, p = (permuted(c0, t['perm']) if t.get('perm') else (c0, np.arange(c0.n_sites)))
        obj = Objective(c, fp, scen_for(t), months, annualise=t.get('annualise', True))
        d2, info = saa_greedy(c, fp, t['B'], obj)
        d = np.zeros_like(d2); d[p] = d2
        res = dict(task=t, info={k: v for k, v in info.items() if k != 'trace'}, trace=info['trace'], **describe(c0, d, fp, t['B']))
        res['F_train'] = Objective(c0, fp, scen_for(t), months, annualise=t.get('annualise', True))(d)
        res['eval'], res['K_year'] = evaluate_sets(c0, d, fp)
        if t.get('af'):
            o2 = Objective(c, fp, scen_for(t), months, annualise=t.get('annualise', True))
            res['AF'] = action_fraction(c, fp, t['B'], o2, info['trace'], PRE_STEPS)
        return res
    except Exception:
        return dict(task=t, error=traceback.format_exc())


PRE_STEPS = (1, 5, 15, 30)


def tasks():
    T = []
    M = 'Muratpaşa'
    # Phase A/B: Muratpasa B40
    for obj in ('N4', 'N12'):
        T.append(dict(district=M, B=40, obj=obj, seed=None, n=1, af=True))
        for perm in range(1, 6):
            T.append(dict(district=M, B=40, obj=obj, seed=None, n=1, perm=perm))
    T.append(dict(district=M, B=40, obj='N4', seed=None, n=1, annualise=False, note='E01 reproduction (days weights)'))
    for seed in (31001, 31002, 31003):
        for obj in ('S12', 'S4'):
            for n in (16, 8, 4):
                T.append(dict(district=M, B=40, obj=obj, seed=seed, n=n, af=(seed == 31001 and obj == 'S12' and n == 8)))
    for perm in range(1, 6):
        T.append(dict(district=M, B=40, obj='S12', seed=31001, n=8, perm=perm))
    # Phase G
    for dist, B in (('Kemer', None), ('İbradı', None)):
        for obj, seed, n in (('N4', None, 1), ('N12', None, 1), ('S12', 31001, 8)):
            T.append(dict(district=dist, B=B, obj=obj, seed=seed, n=n))
    for t in T:
        t['id'] = f"{t['district']}_B{t['B']}_{t['obj']}_seed{t['seed']}_n{t['n']}_perm{t.get('perm', 0)}" + ('_days' if t.get('annualise') is False else '')
    return T


def regional_budget(dist):
    from doa_opt.v2.params import DemandParams
    ann = lambda c: float((c.demand(DemandParams()).sum(0) * E.DAYS).sum())
    return max(40 * ann(case(dist)) / ann(case('Muratpaşa')), 1.7)


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    T = tasks()
    for t in T:
        if t['B'] is None:
            t['B'] = round(regional_budget(t['district']), 2)
            t['id'] = t['id'].replace('_BNone_', f"_B{t['B']}_")
    T = [t for t in T if not (out / f"{t['id']}.json").exists()]
    (out / 'tasks.json').write_text(json.dumps(T, indent=1, default=str))
    # heavy first
    T.sort(key=lambda t: -(t['n'] * (12 if t['obj'].endswith('12') else 4) * (3 if t.get('af') else 1)))
    t0 = time.time()
    with ProcessPoolExecutor(w) as ex:
        for r in ex.map(run, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=float))
            print(r['task']['id'], 'ERR' if 'error' in r else f"F={r['F_train']:.4g} PA={r['PA15']:.3f} m={r['machines']} sites={r['sites']} dev_mnl={r['eval']['dev_mnl']['mean']:.4g}", round(time.time() - t0), flush=True)
