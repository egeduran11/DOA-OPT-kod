"""E02 Phase E (exact): tiny SYNTHETIC instances (doa_opt.v2.synthetic, nothing here is Antalya data).
Manual machines only, <= 2 per site, so every feasible design can be enumerated. For each instance and budget:
  Q*(B) exact (enumeration of the training objective), PA15 of every feasible design,
  exact accessibility frontier A_max(delta) = max {PA15(S) : C(S) <= B, Q(S) >= (1-delta) Q*}, A_min(delta), W_A,
  and the same quantities for original behaviour_greedy and lexicographic greedy (eps = 0 and 0.025).
"""
import itertools, json, sys
import numpy as np
from doa_opt.v2.synthetic import synthetic_case
from doa_opt.v2 import evaluate as E, optimize as O
from doa_opt.v2.params import FacilityParams, DemandParams, BehaviourParams
from e02_greedy import Trainer, lexi_greedy

DELTAS = (0, 0.01, 0.025, 0.05, 0.10)


def instance(seed):
    c = synthetic_case(seed=seed, urban_pop=40_000, rural_pop=12_000, n_villages=2, urban_radius_km=2.0, region_km=12.0,
                       urban_sites=6, village_sites=1, incumbent_urban=0, site_limit_urban=2, site_limit_rural=2)
    return c


def main(out, seeds=range(12), budgets=(2.5, 5.5, 9.0)):
    fp = FacilityParams(allow_auto=False)
    rows = []
    for seed in seeds:
        c = instance(seed)
        tr = Trainer(c, fp)
        n = c.n_sites
        designs = []
        for combo in itertools.product(range(3), repeat=n):
            d = np.c_[np.zeros(n, int), np.array(combo)]
            designs.append((d, E.design_cost(c, d, fp)))
        Qs = np.array([tr.Q(d) for d, _ in designs])
        PAs = np.array([E.accessibility(c, d, taus=(15,))[0]['pa_res_15'] for d, _ in designs])
        costs = np.array([x for _, x in designs])
        for B in budgets:
            f = costs <= B + 1e-9
            Qstar = Qs[f].max()
            row = dict(seed=seed, budget=B, n_sites=n, n_feasible=int(f.sum()), Qstar=float(Qstar))
            for dl in DELTAS:
                s = f & (Qs >= (1 - dl) * Qstar - 1e-6)
                row[f'Amax_{dl}'] = float(PAs[s].max()); row[f'Amin_{dl}'] = float(PAs[s].min())
                row[f'WA_{dl}'] = row[f'Amax_{dl}'] - row[f'Amin_{dl}']; row[f'n_opt_{dl}'] = int(s.sum())
            for name, fn in (('orig', lambda: O.behaviour_greedy(c, fp, B, months=(1, 4, 7, 10))[0]),
                             ('lexi0', lambda: lexi_greedy(Trainer(c, fp), B, 0.0, 'pa_max')[0]),
                             ('lexi025', lambda: lexi_greedy(Trainer(c, fp), B, 0.025, 'pa_max')[0])):
                d = fn()
                q = tr.Q(d); pa = E.accessibility(c, d, taus=(15,))[0]['pa_res_15']
                row[f'{name}_regret'] = 1 - q / Qstar; row[f'{name}_PA'] = pa
                row[f'{name}_PA_gap_to_Amax0'] = row['Amax_0'] - pa
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
