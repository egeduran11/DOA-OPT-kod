"""E02 Phase A + exact part of Phase E on the real Muratpasa instance (training objective = V2 behaviour_greedy's:
nominal MNL parameters, ration_retry simulate, months (1,4,7,10)).
Certificates: K*(B) exact (DP, cross-checked by MILP at B=20). Q*(B) = K*(B) is CERTIFIED iff some design with
K = K* is verified by simulation to be fully saturated (Q = K x days). Accessibility extremes: see e02_milp docstring."""
import json, sys, time
from pathlib import Path
import numpy as np
from e01_case import build_district_case
from e02_milp import solve_access
from e02_kstar_dp import kstar
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import *
from doa_opt.v2.behaviour import simulate

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
c = build_district_case(cache_dir='results/collaboration/E01/cache'); fp = FacilityParams(); bp = BehaviourParams()
M = (1, 4, 7, 10); D = c.demand(DemandParams(), M); w = E.DAYS[list(M)][None, :]; days = float(w.sum())
def Q(d): return float((simulate(c, d, D, bp, fp)['served_cell'] * w).sum())
def K(d): return float((np.asarray(d) @ np.array([fp.capacity_day('auto'), fp.capacity_day('manual')])).sum())
def PA(d): return E.accessibility(c, d, taus=(15,))[0]['pa_res_15']
res = []
BUDGETS = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else (20, 40, 80)
DELTAS = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else (0, 0.01, 0.025, 0.05, 0.10)
for B in BUDGETS:
    Ks, plan = kstar(c, fp, B)
    g = json.load(open(f'results/collaboration/E01/run_2026-12-03_main/A_behaviour_greedy_B{B}_cap1.0_beta1.0.json'))
    gd = np.array(g['design'])
    row = dict(budget=B, Kstar_day=Ks, Kstar_train=Ks * days, plan=plan, greedy_Q=Q(gd), greedy_K=K(gd), greedy_PA15=PA(gd))
    row['gK'] = 1 - row['greedy_Q'] / row['Kstar_train']
    for delta in DELTAS:
        Kmin = (1 - delta) * Ks
        for sense in ('max', 'min'):
            tries = []
            for sep in (0,):
                t = time.time()
                r = solve_access(c, fp, B, Kmin, sense=sense, time_limit=300, mip_gap=1e-4, sep_m=sep)
                if r['design'] is None:
                    tries.append(dict(sep=sep, status=r['status'], infeasible=True)); continue
                d = r['design']; q = Q(d)
                tries.append(dict(sep=sep, status=int(r['status']), proven=bool(r['proven']), PA_milp=r['PA_milp'], PA_bound=r['PA_bound'],
                                  PA_eval=PA(d), K=K(d), Q=q, Q_over_Kstar=q / (Ks * days), cost=E.design_cost(c, d, fp),
                                  attains=q >= (1 - delta) * Ks * days * (1 - 1e-9), runtime=time.time() - t, design=d.tolist()))
                if tries[-1]['attains']:
                    break
            row[f'{sense}_delta{delta}'] = tries
            last = tries[-1]
            print(B, delta, sense, [(x.get('sep'), round(x.get('PA_eval', -1), 4), round(x.get('Q_over_Kstar', -1), 4), x.get('attains')) for x in tries], flush=True)
    res.append(row)
    (out / f'exact_B{B}.json').write_text(json.dumps(row, default=float))
