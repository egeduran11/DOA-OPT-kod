"""F04 block 3 (H4, H5): scenario generalisation of FIXED networks on the reserved bank.
Networks (Muratpasa C2 B=40, from E04 run_real, unchanged): G1 (SAA-8), G4/SABIO (SAA-8), G5 (descriptive),
G1 nominal-trained (H5). Bank: sample_scenarios(33001, 64); each scenario evaluated under 4 behaviour models:
mnl, decay (model forced, other parameters of the scenario kept), ca_mnl (scenario parameters, mnl utility,
capacity-adjusted equilibrium) and logistic (tau, h stratified from seed 33001+7 as in E04).
Native = the scenario's own sampled model (mnl or decay) -> primary series for H5.
Usage: python f04_scen.py OUTDIR WORKERS   (blocked until approval)"""
import json, sys
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from f04_gate import require_approval
from e04_real import case, logistic_served, _strat_u
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import simulate
from doa_opt.v2.params import FacilityParams
from doa_opt.v21.allocation import served_total

BANK_SEED, N = 33001, 64
SRC = Path('results/collaboration/E04/run_real')
NETS = {'G1': 'Muratpaşa_C2_B40_G1_n8.json', 'G4': 'Muratpaşa_C2_B40_G4_n8.json', 'G5': 'Muratpaşa_C2_B40_G5_n8.json',
        'G1_nominal': 'Muratpaşa_C2_B40_G1_n8_nominal.json'}


def bank():
    sc = E.sample_scenarios(BANK_SEED, N)
    U = _strat_u(BANK_SEED, N, 2)
    for s, u in zip(sc, U):
        s['tau'] = 5 + 15 * u[0]; s['h'] = 1 + 4 * u[1]
    return sc


def job(args):
    net, k = args
    c = case('Muratpaşa', 'C2'); fp = FacilityParams()
    d = np.asarray(json.loads((SRC / NETS[net]).read_text())['design'])
    s = bank()[k]
    D = c.demand(s['dp'])
    tot = lambda r: float((r['served_cell'] * E.DAYS[None, :]).sum())
    out = dict(net=net, k=k, native_model=s['bp'].model)
    out['mnl'] = tot(simulate(c, d, D, replace(s['bp'], model='mnl'), fp))
    out['decay'] = tot(simulate(c, d, D, replace(s['bp'], model='decay'), fp))
    out['native'] = out[s['bp'].model]
    out['ca_mnl'] = float(served_total('ca_mnl', c, d, D, replace(s['bp'], model='mnl'), fp, w=E.DAYS))
    out['logistic'] = float((logistic_served(c, d, D, s['tau'], s['h'], fp) * E.DAYS[None, :]).sum())
    return out


if __name__ == '__main__':
    require_approval()
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    todo = [(n, k) for n in NETS for k in range(N) if not (out / f'{n}_{k:02d}.json').exists()]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(job, todo):
            (out / f"{r['net']}_{r['k']:02d}.json").write_text(json.dumps(r))
            print(r['net'], r['k'], {m: round(r[m]) for m in ('mnl', 'decay', 'ca_mnl', 'logistic')}, flush=True)
