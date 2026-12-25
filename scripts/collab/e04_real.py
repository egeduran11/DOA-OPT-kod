"""E04 real-geography runs (Phases E, F, G). Configuration in E04_PREREGISTRATION.json.
    PYTHONPATH=src:scripts/collab python3 scripts/collab/e04_real.py OUT [workers]
"""
import json, sys, time, copy, traceback
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from e01_case import build_district_case
from e03_audit import configured
from e03_saa import Objective, saa_greedy, M4, M12
import e02_kstar_dp as KD
from e04_algos import StableObjective, greedy, local_search, capacity_first
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import simulate, site_capacity
from doa_opt.v2.params import FacilityParams, BehaviourParams, DemandParams
from doa_opt.v21.allocation import served_total

_C = {}


def case(dist, cfg):
    k = (dist, cfg)
    if k not in _C:
        c = build_district_case(dist, cache_dir='results/collaboration/E01/cache')
        _C[k] = configured(c, cfg) if cfg in ('C1', 'C2') else c
    return _C[k]


def training(n, model=None):
    sc = E.sample_scenarios(31001, 16)[:n]
    if model == 'nominal':
        return [dict(id='nominal', bp=BehaviourParams(), dp=DemandParams())]
    if model in ('mnl', 'decay'):
        return [dict(s, bp=replace(s['bp'], model=model)) for s in sc]
    return sc


# ---------------- evaluation banks ----------------
def _strat_u(seed, n, k):
    rng = np.random.default_rng(seed + 7)
    return np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(k)], axis=1)


def banks():
    ind = E.sample_scenarios(34001, 64)
    ca = E.sample_scenarios(34002, 32, models=('mnl',))
    lg = E.sample_scenarios(34003, 32)
    U = _strat_u(34003, 32, 2)
    for s, u in zip(lg, U):
        s['tau'] = 5 + 15 * u[0]; s['h'] = 1 + 4 * u[1]
    return dict(mnl=[s for s in ind if s['bp'].model == 'mnl'], decay=[s for s in ind if s['bp'].model == 'decay'], ca_mnl=ca, logistic=lg)


def logistic_served(c, d, D, tau, h, fp, retries=2):
    """structural sensitivity model (see preregistration). D (cells, months) per day; returns served per cell-month/day."""
    t = c.travel_minutes(BehaviourParams(mode='walk'))
    open_ = np.asarray(d).sum(1) > 0
    cap = site_capacity(np.asarray(d), fp)
    nc, M = D.shape
    # per cell: open sites sorted by time
    m = open_[c.ps] & np.isfinite(t)
    lists = [[] for _ in range(nc)]
    for s_, cc, tt in sorted(zip(c.ps[m], c.pc[m], t[m]), key=lambda x: x[2]):
        lists[cc].append((s_, tt))
    served = np.zeros((nc, M))
    p = lambda x: 1.0 / (1.0 + np.exp((x - tau) / h))
    for mo in range(M):
        rem = cap.astype(float).copy()
        pending = np.array([D[i, mo] * (p(lists[i][0][1]) if lists[i] else 0.0) for i in range(nc)])
        for rnd in range(retries + 1):
            load = np.zeros(c.n_sites)
            tgt = np.full(nc, -1)
            for i in range(nc):
                if pending[i] > 0 and rnd < len(lists[i]):
                    tgt[i] = lists[i][rnd][0]; load[tgt[i]] += pending[i]
            frac = np.where(load > 0, np.minimum(1.0, rem / np.maximum(load, 1e-12)), 0.0)
            nxt = np.zeros(nc)
            for i in range(nc):
                if tgt[i] >= 0:
                    sv = pending[i] * frac[tgt[i]]
                    served[i, mo] += sv
                    rej = pending[i] - sv
                    if rej > 0 and rnd + 1 < len(lists[i]):
                        nxt[i] = rej * p(lists[i][rnd + 1][1])
            rem = np.maximum(rem - load * frac, 0.0)
            pending = nxt
    return served


def evaluate_banks(c, d, fp):
    out = {}
    for name, sc in banks().items():
        vals = []
        for s in sc:
            D = c.demand(s['dp'])
            if name == 'ca_mnl':
                vals.append(served_total('ca_mnl', c, d, D, s['bp'], fp, w=E.DAYS))
            elif name == 'logistic':
                vals.append(float((logistic_served(c, d, D, s['tau'], s['h'], fp) * E.DAYS[None, :]).sum()))
            else:
                r = simulate(c, d, D, s['bp'], fp)
                vals.append(float((r['served_cell'] * E.DAYS[None, :]).sum()))
        out[name] = dict(served=vals, mean=float(np.mean(vals)), p10=float(np.quantile(vals, 0.1)))
    return out


def describe(c, d, fp, B):
    n = d.sum(1)
    return dict(design=d.tolist(), cost=E.design_cost(c, d, fp), feasible=not E.check_feasible(c, d, fp, B), sites=int((n > 0).sum()),
                machines=int(n.sum()), auto=int(d[:, 0].sum()), CI=float(1 - (n > 0).sum() / n.sum()) if n.sum() else None,
                PA15=E.accessibility(c, d, taus=(15,))[0]['pa_res_15'], K_day=float(site_capacity(d, fp).sum()),
                site_ids=sorted(c.sites.site_id.astype(str).values[n > 0].tolist()),
                hist={int(k): int(v) for k, v in zip(*np.unique(n[n > 0], return_counts=True))})


def run(t):
    try:
        fp = FacilityParams()
        c = case(t['district'], t['cfg'])
        sc = training(t['n'], t.get('model'))
        obj = StableObjective(c, fp, sc, M12)
        proxy = StableObjective(c, fp, training(1, 'nominal'), M4)
        t0 = time.time()
        m = t['method']
        info = {}
        if m == 'G0':
            o = Objective(c, fp, sc, M12, annualise=False)
            d, info = saa_greedy(c, fp, t['B'], o); info = dict(evaluations=o.n_eval, runtime=info['runtime'])
        elif m in ('G1', 'G2'):
            d, info = greedy(c, fp, t['B'], obj, bundle=(m == 'G2'), lazy=True)
        elif m in ('G3', 'G4'):
            d1, i1 = greedy(c, fp, t['B'], obj, bundle=(m == 'G4'), lazy=True)
            d, info = local_search(c, fp, t['B'], obj, d1, max_evals=1500, proxy=proxy)
            info['F_before_LS'] = i1['F']; info['evaluations'] = obj.n_eval
            info['design_before_LS'] = d1.tolist()
        elif m == 'G5':
            d5, i5 = capacity_first(c, fp, t['B'], obj, KD.kstar, proxy=proxy)
            d, info = local_search(c, fp, t['B'], obj, d5, max_evals=1500, proxy=proxy)
            info['F_before_LS'] = i5['F']; info['evaluations'] = obj.n_eval; info['Kstar_day'] = i5['Kstar_day']
            info['design_before_LS'] = d5.tolist()
        d = np.asarray(d)
        res = dict(task=t, runtime=time.time() - t0, info={k: v for k, v in info.items() if k not in ('trace',)},
                   trace=info.get('trace'), F_train=StableObjective(c, fp, sc, M12)(d), **describe(c, d, fp, t['B']))
        res['eval'] = evaluate_banks(c, d, fp)
        return res
    except Exception:
        return dict(task=t, error=traceback.format_exc())


def tasks():
    T = []
    M = 'Muratpaşa'
    for cfg in ('C2', 'C1'):
        for m in ('G1', 'G2', 'G4', 'G5', 'G0'):
            T.append(dict(district=M, cfg=cfg, B=40, method=m, n=8, prio=1))
    T.append(dict(district=M, cfg='C2', B=40, method='G3', n=8, prio=1))
    for model in ('nominal', 'mnl', 'decay'):
        T.append(dict(district=M, cfg='C2', B=40, method='G1', n=8, model=model, prio=2))
    for B in (20, 80):
        for m in ('G1', 'G2', 'G4'):
            T.append(dict(district=M, cfg='C2', B=B, method=m, n=4, prio=3))
    for m in ('G1', 'G2', 'G4'):
        T.append(dict(district='Kemer', cfg='C1', B=7.8, method=m, n=4, prio=3))
    for t in T:
        t['id'] = f"{t['district']}_{t['cfg']}_B{t['B']}_{t['method']}_n{t['n']}" + (f"_{t['model']}" if t.get('model') else '')
    return T


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    T = [t for t in tasks() if not (out / f"{t['id']}.json").exists()]
    if len(sys.argv) > 3:
        T = [t for t in T if t['prio'] <= int(sys.argv[3])]
    (out / 'tasks.json').write_text(json.dumps(T, indent=1))
    t0 = time.time()
    with ProcessPoolExecutor(w) as ex:
        for r in ex.map(run, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            print(r['task']['id'], 'ERR ' + r['error'][-300:] if 'error' in r else
                  f"F={r['F_train']:.5g} m={r['machines']} sites={r['sites']} PA={r['PA15']:.3f} mnl={r['eval']['mnl']['mean']:.4g} decay={r['eval']['decay']['mean']:.4g} ca={r['eval']['ca_mnl']['mean']:.4g} lg={r['eval']['logistic']['mean']:.4g} ev={r['info'].get('evaluations')}",
                  round(time.time() - t0), flush=True)
