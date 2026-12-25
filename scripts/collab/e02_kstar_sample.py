"""E02: empirical accessibility range among VERIFIED capacity-optimal designs (Q = K* x days on the training
objective). Random designs with the DP-optimal configuration counts, sites drawn uniformly per class; each is
simulated, kept only if fully saturated. Gives an observed range (not an exact W_A)."""
import json, sys
import numpy as np
from e01_case import build_district_case
from e02_kstar_dp import kstar
from e02_greedy import Trainer
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import FacilityParams
c = build_district_case(cache_dir='results/collaboration/E01/cache'); fp = FacilityParams(); tr = Trainer(c, fp)
rng = np.random.default_rng(20261203)
out = {}
for B, n in ((20, 300), (40, 300), (80, 300)):
    K, plan = kstar(c, fp, B)
    full = K * float(tr.w.sum())
    keep = []
    for _ in range(n):
        d = np.zeros((c.n_sites, 2), int)
        for p in plan:
            idx = np.nonzero((c.sites.max_machines.values == p['max_machines']) & (c.sites.auto_eligible.values == p['auto_eligible'])
                             & (c.sites.manual_eligible.values == p['manual_eligible']))[0]
            idx = rng.permutation(idx)
            i = 0
            for cfg, cnt in p['configs'].items():
                a, m = int(cfg.split('A')[0]), int(cfg.split('+')[1][:-1])
                for _ in range(cnt):
                    d[idx[i]] = (a, m); i += 1
        q = tr.Q(d)
        keep.append(dict(sat=q >= full * (1 - 1e-9), q_ratio=q / full, PA15=E.accessibility(c, d, taus=(15,))[0]['pa_res_15'],
                         cost=E.design_cost(c, d, fp), design=d.tolist() if q >= full * (1 - 1e-9) else None))
    s = [k for k in keep if k['sat']]
    out[B] = dict(K=K, plan=plan, n=n, n_saturated=len(s), PA_min=min((k['PA15'] for k in s), default=None),
                  PA_max=max((k['PA15'] for k in s), default=None), q_ratio_range=[min(k['q_ratio'] for k in keep), max(k['q_ratio'] for k in keep)],
                  best=max(s, key=lambda k: k['PA15']) if s else None, worst=min(s, key=lambda k: k['PA15']) if s else None)
    print(B, {k: v for k, v in out[B].items() if k not in ('best', 'worst', 'plan')}, flush=True)
json.dump(out, open(sys.argv[1], 'w'), default=float)
