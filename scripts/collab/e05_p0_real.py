"""E05 P0 on real geography (Muratpasa C2): G0 with trace, G0fix, 2x2 (tie x lazy/full).
Full 2x2 at B=20 (n=4 training scenarios); lazy cells + G0 at B=40 (n=8, the E04 setting). Full recomputation at
B=40 would need ~43k objective evaluations per run (~2.6 h each on this machine) and was not run (declared here)."""
import json, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from e04_real import case, training, describe
from e03_saa import Objective, saa_greedy, M12
from e04_algos import StableObjective
from e05_p0 import saa_greedy_fixed, run_cell, seq
from doa_opt.v2.params import FacilityParams


def tasks():
    T = []
    for B, n in ((40, 8), (20, 4)):
        for m in ('G0', 'G0fix', 'orig_lazy', 'stable_lazy'):
            T.append(dict(B=B, n=n, m=m))
    T += [dict(B=20, n=4, m='orig_full'), dict(B=20, n=4, m='stable_full')]
    for t in T:
        t['id'] = f"C2_B{t['B']}_n{t['n']}_{t['m']}"
    return T


def run(t):
    try:
        fp = FacilityParams(); c = case('Muratpaşa', 'C2'); sc = training(t['n'])
        t0 = time.time()
        if t['m'] in ('G0', 'G0fix'):
            o = Objective(c, fp, sc, M12, annualise=False)
            d, i = (saa_greedy if t['m'] == 'G0' else saa_greedy_fixed)(c, fp, t['B'], o)
            tr = i['trace']; nev = o.n_eval
        else:
            o = StableObjective(c, fp, sc, M12)
            tie, ev = t['m'].split('_')
            d, i = run_cell(c, fp, t['B'], o, tie, ev == 'lazy'); tr = i['trace']; nev = o.n_eval
        d = np.asarray(d)
        F = StableObjective(c, fp, sc, M12)(d)
        return dict(task=t, F=F, evaluations=nev, runtime=time.time() - t0, seq=seq(tr),
                    ratios=[x.get('ratio') for x in tr], ties=[x.get('ties') for x in tr], **describe(c, d, fp, t['B']))
    except Exception:
        return dict(task=t, error=traceback.format_exc())


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    T = [t for t in tasks() if not (out / f"{t['id']}.json").exists()]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(run, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            print(r['task']['id'], 'ERR ' + r['error'][-300:] if 'error' in r else f"F={r['F']:.6g} m={r['machines']} s={r['sites']} feas={r['feasible']} ev={r['evaluations']} t={r['runtime']:.0f}", flush=True)
