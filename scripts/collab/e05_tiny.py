"""E05 E3: minimal hand-built counterexamples in an abstract fixed-charge model, verified by exhaustive enumeration.
Model: sites j with fixed charge f_j (paid once when the site first receives a machine), machine cost c_j, slots M_j,
value per machine v_j and demand cap D_j:  F(S) = sum_j v_j * min(k_j, D_j);  cost(S) = sum_j [k_j>0] f_j + c_j k_j.
Irreversible: an extension keeps every installed machine.  ER(S,B) = (F*(B) - F*_ext(S,B)) / F*(B)."""
import itertools, json
from pathlib import Path


def designs(I):
    return list(itertools.product(*[range(s['M'] + 1) for s in I]))


def F(I, k): return sum(s['v'] * min(x, s['D']) for s, x in zip(I, k))
def C(I, k): return sum((s['f'] if x > 0 else 0) + s['c'] * x for s, x in zip(I, k))
def opt(I, B, floor=None):
    best = None
    for k in designs(I):
        if C(I, k) <= B + 1e-9 and (floor is None or all(a >= b for a, b in zip(k, floor))):
            key = (F(I, k), -C(I, k))
            if best is None or key > best[0]:
                best = (key, k)
    return best[1], best[0][0]
def ER(I, S, B):
    _, fs = opt(I, B); _, fe = opt(I, B, S); return (fs - fe) / fs


ex = {}
# (1) present-optimal network with a poor future; (4) future-compatible network sacrifices present service
I1 = [dict(name='A', f=0.5, c=1, M=1, v=1.2, D=1), dict(name='B', f=1, c=1, M=3, v=0.9, D=3)]
S, f0 = opt(I1, 2)
ex['1_present_optimal_poor_future'] = dict(sites=I1, B0=2, present_opt=S, F0=f0, ER_at_4=ER(I1, S, 4), Fstar_4=opt(I1, 4)[1],
                                           alternative=(0, 1), F_alt=F(I1, (0, 1)), present_loss_alt=1 - F(I1, (0, 1)) / f0, ER_alt_at_4=ER(I1, (0, 1), 4))
# (2) maximum present capacity restricts future accessibility-weighted collection
I2 = [dict(name='R(remote)', f=0, c=1, M=3, v=0.3, D=3), dict(name='U(urban)', f=1, c=1, M=2, v=1.0, D=2)]
cap_max = max((k for k in designs(I2) if C(I2, k) <= 2), key=lambda k: (sum(k), F(I2, k)))
ex['2_max_capacity_restricts_access'] = dict(sites=I2, B0=2, capacity_max=cap_max, F_capmax=F(I2, cap_max), value_opt=opt(I2, 2)[0], F_opt=opt(I2, 2)[1],
                                             ER_capmax_at_3=ER(I2, cap_max, 3), ER_valueopt_at_3=ER(I2, opt(I2, 2)[0], 3))
# (3) a large bundle now is worse than a smaller expandable configuration; (5) best initial network depends on the budget set
I3 = [dict(name='X', f=0, c=1, M=3, v=1.0, D=3), dict(name='W', f=3, c=1, M=3, v=1.5, D=3)]
S3, f3 = opt(I3, 3)
cands = [k for k in designs(I3) if C(I3, k) <= 3]
best_for = {}
for name, Bs in (('{4}', [4]), ('{6}', [6]), ('{7}', [7]), ('{4,7}', [4, 7])):
    best_for[name] = min(cands, key=lambda k: (max(ER(I3, k, b) for b in Bs), -F(I3, k)))
ex['3_large_bundle_vs_expandable'] = dict(sites=I3, B0=3, present_opt=S3, F0=f3, ER_opt_at_6=ER(I3, S3, 6), ER_opt_at_7=ER(I3, S3, 7),
                                          smaller=(1, 0), F_smaller=F(I3, (1, 0)), ER_smaller_at_6=ER(I3, (1, 0), 6), ER_smaller_at_7=ER(I3, (1, 0), 7),
                                          best_initial_by_budget_set={k: dict(design=v, F=F(I3, v)) for k, v in best_for.items()})
# (6) counterexample to the minimax-ER rule: it ignores how likely extra money is
p_none = 0.8
v_myo = f0 * 3 * p_none + (1 - p_none) * (f0 + 2 * opt(I1, 4, S)[1])
alt = (0, 1)
v_flex = F(I1, alt) * 3 * p_none + (1 - p_none) * (F(I1, alt) + 2 * opt(I1, 4, alt)[1])
ex['6_minimax_ER_ignores_probabilities'] = dict(instance='as (1); paths: none (prob 0.8): 2+0+0; boost (prob 0.2): 2+2+0; w_t=1',
                                                 myopic_expected=v_myo, minimax_ER_expected=v_flex, minimax_choice=alt,
                                                 minimax_better=v_flex > v_myo)
Path('results/collaboration/E05/run_tiny').mkdir(parents=True, exist_ok=True)
json.dump(ex, open('results/collaboration/E05/run_tiny/tiny_counterexamples.json', 'w'), indent=1)
print(json.dumps(ex, indent=1))
