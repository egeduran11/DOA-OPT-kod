"""E04: Ibradi (4 candidate sites, B = 1.7, C0 limits): exact enumeration vs G1/G2/G4 on the SAA-mixed (n=4) objective."""
import itertools, json, sys
import numpy as np
from e04_real import case, training, evaluate_banks, describe
from e04_algos import StableObjective, greedy, local_search
from e03_saa import M12
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import FacilityParams
c = case('İbradı', 'C0'); fp = FacilityParams(); B = 1.7
obj = StableObjective(c, fp, training(4), M12)
per = [[(a, m) for a in range(l + 1) for m in range(l + 1 - a) if (a == 0 or c.sites.auto_eligible[j]) and (m == 0 or c.sites.manual_eligible[j])]
       for j, l in enumerate(c.sites.max_machines.values)]
best, feas = (-1, None), 0
for x in itertools.product(*per):
    d = np.array(x)
    if E.design_cost(c, d, fp) <= B + 1e-9:
        feas += 1; v = obj(d)
        if v > best[0]: best = (v, d)
out = dict(n_sites=c.n_sites, limits=c.sites.max_machines.tolist(), classes=c.sites.site_class.tolist(), n_feasible=feas, Fstar=best[0], design_star=best[1].tolist(), methods={})
for name, bundle in (('G1', False), ('G2', True)):
    d, i = greedy(c, fp, B, obj, bundle=bundle, lazy=False)
    out['methods'][name] = dict(F=obj(d), gap=1 - obj(d) / best[0], design=d.tolist())
    if bundle:
        d4, _ = local_search(c, fp, B, obj, d)
        out['methods']['G4'] = dict(F=obj(d4), gap=1 - obj(d4) / best[0], design=d4.tolist())
out['eval_star'] = {k: v['mean'] for k, v in evaluate_banks(c, best[1], fp).items()}
out['describe_star'] = describe(c, best[1], fp, B)
print(json.dumps(out, indent=1, default=float)); open(sys.argv[1], 'w').write(json.dumps(out, default=float))
