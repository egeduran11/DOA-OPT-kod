"""E03 Phase F: objective quality vs optimisation quality on tiny SYNTHETIC instances (full enumeration).
Objectives: N12 (nominal, 12 months) and S12 (training seed 31001, n = 8, 12 months), annualised weights.
Optimisers: exact (enumeration), ordinary greedy (saa_greedy = behaviour_greedy logic), accessibility-aware
lexicographic greedy (E02 lexi_greedy, eps = 0.025). Evaluation: the first 16 scenarios of the development bank
(seed 32001; 8 MNL + 8 decay), 12 months; 'oracle' = best feasible design on that evaluation objective.
(This 16-scenario evaluation subset is fixed here, before any Phase F result.)
"""
import itertools, json, sys
import numpy as np
from e02_tiny import instance
from e02_greedy import Trainer, lexi_greedy
from e03_saa import Objective, saa_greedy, nominal, training, M12
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import FacilityParams


class ObjTrainer(Trainer):
    def __init__(self, case, fp, obj):
        super().__init__(case, fp)
        self.obj = obj

    def Q(self, d):
        self.n_eval += 1
        return self.obj(d)


def main(out, seeds=range(12), budgets=(2.5, 5.5, 9.0)):
    fp = FacilityParams(allow_auto=False)
    ev_sc = E.sample_scenarios(32001, 64)[:16]
    rows = []
    for seed in seeds:
        c = instance(seed)
        n = c.n_sites
        objs = dict(N=Objective(c, fp, nominal(), M12), S=Objective(c, fp, training(31001, 8), M12), EV=Objective(c, fp, ev_sc, M12))
        designs = [np.c_[np.zeros(n, int), np.array(cb)] for cb in itertools.product(range(3), repeat=n)]
        cost = np.array([E.design_cost(c, d, fp) for d in designs])
        val = {k: np.array([o(d) for d in designs]) for k, o in objs.items()}
        key = {tuple(d[:, 1]): i for i, d in enumerate(designs)}
        for B in budgets:
            f = cost <= B + 1e-9
            oracle = val['EV'][f].max()
            row = dict(seed=seed, budget=B, oracle_eval=float(oracle))
            for o in ('N', 'S'):
                best = np.nonzero(f & (val[o] >= val[o][f].max() - 1e-6))[0]           # all exact optima (ties!)
                evs = val['EV'][best]
                row[f'exact_{o}_n_optima'] = int(len(best))
                row[f'exact_{o}_eval_regret_best'] = float(1 - evs.max() / oracle)
                row[f'exact_{o}_eval_regret_worst'] = float(1 - evs.min() / oracle)
                g, _ = saa_greedy(c, fp, B, Objective(c, fp, nominal() if o == 'N' else training(31001, 8), M12))
                i = key[tuple(g[:, 1])]
                row[f'greedy_{o}_train_gap'] = float(1 - val[o][i] / val[o][f].max())
                row[f'greedy_{o}_eval_regret'] = float(1 - val['EV'][i] / oracle)
                tr = ObjTrainer(c, fp, Objective(c, fp, nominal() if o == 'N' else training(31001, 8), M12))
                l, _ = lexi_greedy(tr, B, 0.025, 'pa_max')
                i = key[tuple(l[:, 1])]
                row[f'lexi_{o}_train_gap'] = float(1 - val[o][i] / val[o][f].max())
                row[f'lexi_{o}_eval_regret'] = float(1 - val['EV'][i] / oracle)
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
