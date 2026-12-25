"""E04 Phase D (+H): certified synthetic benchmark. Every feasible design is enumerated, F* is exact for the
finite-scenario SAA-mixed objective (n = 8 training scenarios, 12 months). Instances and budgets per the
preregistration (seeds 40001-40072; budget chosen from kappa_target before any optimisation).
"""
import itertools, json, sys, time, traceback
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import e02_kstar_dp as KD
from doa_opt.v2.synthetic import synthetic_case
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import FacilityParams, DemandParams
from e03_saa import Objective, saa_greedy, M12
from e04_algos import StableObjective, greedy, local_search, capacity_first, bar_along, feasible

KD.UNIT = 0.005
FC = (0.0, 0.1, 0.3, 0.6, 1.0)
REG = {'scarcity': (0.25, 80_000, 24_000), 'transition': (0.70, 30_000, 9_000), 'access': (1.60, 12_000, 4_000)}
TRAIN = E.sample_scenarios(31001, 16)[:8]
EVAL = E.sample_scenarios(34001, 64)[:16]


GEN_BASE, GEN_CYCLE = 40001, None   # F04 pre-check: confirmation runs set base/cycle; defaults reproduce E04 exactly


def make(seed):
    i = seed - GEN_BASE
    if GEN_CYCLE:
        i %= GEN_CYCLE
    rng = np.random.default_rng(seed)
    if i < 60:
        regime = list(REG)[i // 20]; stratum = 'manual'
    else:
        regime = list(REG)[(i - 60) // 4]; stratum = 'type'
    kappa, up, rp = REG[regime]
    fc = FC[i % 5]
    nv = int(rng.integers(1, 3))
    us = 7 if stratum == 'manual' else 5
    c = synthetic_case(seed=seed, urban_pop=up, rural_pop=rp, n_villages=nv, urban_radius_km=float(rng.uniform(1, 3)), region_km=12.0,
                       urban_sites=us, village_sites=1, incumbent_urban=0, site_limit_urban=3, site_limit_rural=1)
    s = c.sites.copy()
    s['max_machines'] = rng.integers(1, 4 if stratum == 'manual' else 3, len(s))
    s['auto_eligible'] = (stratum == 'type')        # manual stratum: no automated units anywhere (also for the capacity DP)
    c.sites = s
    f = round(fc * 0.65, 3)
    fp = replace(FacilityParams(allow_auto=(stratum == 'type')), site_cost={'auto': round(f + 0.3, 3), 'manual': f})
    D = float(c.demand(DemandParams()).sum(axis=0).mean())
    B = 0.05
    while True:
        K, _ = KD.kstar(c, fp, B)
        if K >= kappa * D - 1e-9 or B > 40:
            break
        B = round(B + 0.05, 2)
    return c, fp, B, dict(seed=seed, regime=regime, stratum=stratum, kappa_target=kappa, fc=fc, f=f, budget=B, D_day=D,
                          Kstar_day=K, kappa_achieved=K / D, n_sites=c.n_sites, limits=s.max_machines.tolist())


class Table:
    def __init__(self, obj):
        self.obj, self.v = obj, {}

    def get(self, d):
        k = np.asarray(d, dtype=np.int16).tobytes()
        if k not in self.v:
            self.v[k] = self.obj(d)
        return self.v[k]


class View:
    """counts the distinct designs a method requests; values from the shared exact table."""
    def __init__(self, table):
        self.t, self.seen = table, set()

    def __call__(self, d):
        self.seen.add(np.asarray(d, dtype=np.int16).tobytes())
        return self.t.get(d)

    @property
    def n_eval(self):
        return len(self.seen)


def run(seed):
    try:
        t0 = time.time()
        c, fp, B, meta = make(seed)
        base = StableObjective(c, fp, TRAIN, M12)
        T = Table(base)
        n = c.n_sites
        lim = c.sites.max_machines.values
        if meta['stratum'] == 'manual':
            designs = (np.c_[np.zeros(n, int), np.array(x)] for x in itertools.product(*[range(l + 1) for l in lim]))
        else:
            per = [[(a, m) for a in range(l + 1) for m in range(l + 1 - a)] for l in lim]
            designs = (np.array(x) for x in itertools.product(*per))
        best, n_feas, allv = (-1, None), 0, []
        for d in designs:
            if E.design_cost(c, d, fp) <= B + 1e-9:
                v = T.get(d); n_feas += 1; allv.append(v)
                if v > best[0]:
                    best = (v, d.copy())
        Fstar = best[0]
        n_opt = int(sum(v >= Fstar * (1 - 1e-9) for v in allv))
        res = dict(meta=meta, Fstar=Fstar, n_feasible=n_feas, n_optima=n_opt, design_star=best[1].tolist(), methods={})
        evo = StableObjective(c, fp, EVAL, M12)

        def rec(name, d, info, nev):
            v = T.get(d)
            res['methods'][name] = dict(F=v, gap=(Fstar - v) / Fstar, exact=bool(v >= Fstar * (1 - 1e-9)), feasible=bool(feasible(c, fp, np.asarray(d), B)),
                                        evaluations=nev, runtime=info.get('runtime'), design=np.asarray(d).tolist(), F_eval=evo(np.asarray(d)))
        # G0: original behaviour_greedy logic (lazy heap, plain sums)
        o0 = Objective(c, fp, TRAIN, M12, annualise=False)
        d0, i0 = saa_greedy(c, fp, B, o0); rec('G0', d0, i0, o0.n_eval)
        V = {}
        for name, bundle, lazy in (('G1', False, False), ('G1L', False, True), ('G2', True, False), ('G2L', True, True)):
            V[name] = View(T)
            d, inf = greedy(c, fp, B, V[name], bundle=bundle, lazy=lazy, record_bar=(name == 'G2'))
            rec(name, d, inf, V[name].n_eval)
            res['methods'][name]['trace'] = inf['trace']
            res['methods'][name]['_d'] = d
        for name, src in (('G3', 'G1'), ('G4', 'G2')):
            v = View(T); v.seen = set(V[src].seen)
            d, inf = local_search(c, fp, B, v, res['methods'][src]['_d'])
            rec(name, d, inf, v.n_eval); res['methods'][name]['moves'] = len(inf['moves'])
        cap = res['methods']['G4']['evaluations'] - res['methods']['G1']['evaluations']
        v = View(T); v.seen = set(V['G1'].seen)
        d, inf = local_search(c, fp, B, v, res['methods']['G1']['_d'], max_evals=max(cap, 0))
        rec('G3m', d, inf, v.n_eval)
        v = View(T)
        d5, i5 = capacity_first(c, fp, B, v, KD.kstar)
        d, inf = local_search(c, fp, B, v, d5)
        rec('G5', d, dict(runtime=i5['runtime'] + inf['runtime']), v.n_eval)
        res['methods']['G5']['F_before_LS'] = T.get(d5)
        vb = View(T)
        res['BAR_G1_path'] = bar_along(c, fp, B, vb, res['methods']['G1']['trace'])
        for m in res['methods'].values():
            m.pop('_d', None)
        res['runtime'] = time.time() - t0
        return res
    except Exception:
        return dict(seed=seed, error=traceback.format_exc())


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    seeds = [s for s in range(40001, 40073) if not (out / f'inst_{s}.json').exists()]
    with ProcessPoolExecutor(w) as ex:
        for r in ex.map(run, seeds):
            sd = r.get('seed', r.get('meta', {}).get('seed'))
            (out / f'inst_{sd}.json').write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            if 'error' in r:
                print(sd, 'ERROR', r['error'][-400:], flush=True)
            else:
                print(sd, r['meta']['regime'], r['meta']['stratum'], 'fc', r['meta']['fc'], 'B', r['meta']['budget'], 'feas', r['n_feasible'], 'opt', r['n_optima'],
                      {k: round(v['gap'], 4) for k, v in r['methods'].items()}, round(r['runtime']), flush=True)
