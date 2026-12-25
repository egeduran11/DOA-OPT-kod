"""E02 Phases C, D, E (real Muratpasa instance). Fresh evaluation set declared here BEFORE any E02 result was seen:
FRESH = sample_scenarios(seed 20261204, 24) - same generator and ranges as the formal reference set (seed 20261202).

    PYTHONPATH=src:scripts/collab python3 scripts/collab/e02_run.py OUT [workers]
"""
import json, sys, time, copy, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from e01_case import build_district_case
from e02_greedy import Trainer, lexi_greedy, relocate
from doa_opt.v2 import evaluate as E, optimize as O
from doa_opt.v2.params import FacilityParams, DemandParams, BehaviourParams

FRESH_SEED = 20261204
_C = None


def case():
    global _C
    if _C is None:
        _C = build_district_case(cache_dir='results/collaboration/E01/cache')
    return _C


def permuted_case(c, seed):
    """Same instance with site indices permuted (changes only the order in which equal gains are met)."""
    p = np.random.default_rng(seed).permutation(c.n_sites)
    inv = np.empty_like(p); inv[p] = np.arange(len(p))
    c2 = copy.copy(c)
    c2.sites = c.sites.iloc[p].reset_index(drop=True)
    c2.ps = inv[c.ps].astype(np.int32)
    return c2, p


def ev(c, d, fp, B):
    out = {}
    for name, seed in (('formal', E.FORMAL['holdout_seed']), ('fresh', FRESH_SEED)):
        r = E.evaluate(c, d, E.sample_scenarios(seed, 24), fp, B)
        s = r['summary']
        out[name] = dict(served=s['served'], err=s['err'], cu=s['cu'], psr=s['psr'],
                         served_by_scenario=[x['served'] for x in r['scenarios']])
    return out


def describe(c, d, fp, B, tr):
    d = np.asarray(d)
    n = d.sum(1)
    return dict(design=d.tolist(), cost=E.design_cost(c, d, fp), feasible=not E.check_feasible(c, d, fp, B),
                sites=int((n > 0).sum()), machines=int(n.sum()), auto=int(d[:, 0].sum()),
                K_day=float(d[:, 0].sum() * fp.capacity_day('auto') + d[:, 1].sum() * fp.capacity_day('manual')),
                CI=float(1 - (n > 0).sum() / n.sum()) if n.sum() else None,
                PA15=E.accessibility(c, d, taus=(15,))[0]['pa_res_15'], Q_train=tr.Q(d),
                site_ids=sorted(c.sites.site_id.astype(str).values[n > 0].tolist()),
                cap_by_site={str(k): float(v) for k, v in zip(c.sites.site_id.values[n > 0],
                             d[n > 0, 0] * fp.capacity_day('auto') + d[n > 0, 1] * fp.capacity_day('manual'))},
                hist={int(k): int(v) for k, v in zip(*np.unique(n[n > 0], return_counts=True))})


def run(t):
    try:
        c, fp = case(), FacilityParams()
        t0 = time.time()
        if t['kind'] == 'orig_perm':
            c2, p = permuted_case(c, t['seed']) if t['seed'] else (c, np.arange(c.n_sites))
            d2, info = O.behaviour_greedy(c2, fp, t['B'], months=(1, 4, 7, 10))
            d = np.zeros_like(d2); d[p] = d2                       # back to the original site order
            info = {k: v for k, v in info.items() if k != 'trace'}
        elif t['kind'] == 'lexi':
            tr0 = Trainer(c, fp)
            d, info = lexi_greedy(tr0, t['B'], t['eps'], t['secondary'], t.get('seed', 0))
        elif t['kind'] == 'reloc':
            g = json.load(open(f"results/collaboration/E01/run_2026-12-03_main/A_behaviour_greedy_B{t['B']}_cap1.0_beta1.0.json"))
            tr0 = Trainer(c, fp)
            d0 = np.array(g['design'])
            d, info = relocate(tr0, d0, t['B'], tr0.Q(d0), delta=t['delta'])
        tr = Trainer(c, fp)
        res = dict(task=t, runtime=time.time() - t0, info=info, **describe(c, d, fp, t['B'], tr), eval=ev(c, d, fp, t['B']))
        return res
    except Exception:
        return dict(task=t, error=traceback.format_exc())


def tasks():
    T = []
    for B in (20, 40, 80):
        for s in range(10):
            T.append(dict(kind='orig_perm', B=B, seed=s))
        for eps in (0, 0.005, 0.01, 0.025, 0.05):
            T.append(dict(kind='lexi', B=B, eps=eps, secondary='pa_max'))
        T.append(dict(kind='lexi', B=B, eps=0, secondary='pa_min'))
        T.append(dict(kind='lexi', B=B, eps=0, secondary='index'))
        for delta in (0, 0.01, 0.025, 0.05, 0.10):
            T.append(dict(kind='reloc', B=B, delta=delta))
    for t in T:
        t['id'] = '_'.join(f'{k}{v}' for k, v in t.items())
    return T


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    T = tasks()
    (out / 'config.json').write_text(json.dumps(dict(tasks=T, fresh_seed=FRESH_SEED, formal=E.FORMAL, note=__doc__), indent=1, default=str))
    t0 = time.time()
    with ProcessPoolExecutor(w) as ex:
        for r in ex.map(run, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=float))
            print(r['task']['id'], 'ERR' if 'error' in r else f"Q={r['Q_train']:.0f} PA={r['PA15']:.3f} sites={r['sites']} m={r['machines']}", round(time.time() - t0), flush=True)
