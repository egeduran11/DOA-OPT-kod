"""E05 P0 on the 72 certified E04 synthetic instances: fixed G0, 2x2 (tie rule x lazy/full), first divergence."""
import json, sys, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from e04_synth import make, Table, View, TRAIN
from e03_saa import Objective, saa_greedy, M12
from e04_algos import StableObjective, feasible
from e05_p0 import saa_greedy_fixed, run_cell, first_divergence, seq

SRC = Path('results/collaboration/E04/run_synth')


def run(seed):
    try:
        c, fp, B, meta = make(seed)
        ref = json.load(open(SRC / f'inst_{seed}.json'))
        Fs = ref['Fstar']
        T = Table(StableObjective(c, fp, TRAIN, M12))
        out = dict(seed=seed, meta=meta, Fstar=Fs, cells={})

        def rec(name, d, info, nev):
            v = T.get(d)
            out['cells'][name] = dict(F=v, gap=(Fs - v) / Fs, feasible=bool(feasible(c, fp, np.asarray(d), B)), evaluations=nev,
                                      seq=seq(info['trace']), design=np.asarray(d).tolist())
        o = Objective(c, fp, TRAIN, M12, annualise=False); d, i = saa_greedy(c, fp, B, o); rec('G0', d, i, o.n_eval)
        o = Objective(c, fp, TRAIN, M12, annualise=False); d, i = saa_greedy_fixed(c, fp, B, o); rec('G0fix', d, i, o.n_eval)
        for tie in ('orig', 'stable'):
            for lazy in (True, False):
                v = View(T); d, i = run_cell(c, fp, B, v, tie, lazy); rec(f'{tie}_{"lazy" if lazy else "full"}', d, i, v.n_eval)
        cl = out['cells']
        tr = lambda n: [dict(site=s, da=a, dm=m) for s, a, m in cl[n]['seq']]
        out['div'] = {f'{a}|{b}': first_divergence(tr(a), tr(b)) for a, b in
                      (('G0fix', 'orig_lazy'), ('orig_lazy', 'orig_full'), ('stable_lazy', 'stable_full'), ('orig_full', 'stable_full'), ('orig_lazy', 'stable_lazy'))}
        return out
    except Exception:
        return dict(seed=seed, error=traceback.format_exc())


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(run, range(40001, 40073)):
            (out / f"inst_{r['seed']}.json").write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            print(r['seed'], 'ERR' + r['error'][-300:] if 'error' in r else {k: (round(v['gap'], 4), v['feasible']) for k, v in r['cells'].items()}, flush=True)
