import json, glob, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from doa_opt.v21.aggregate import paired
root = Path('results/collaboration/E02'); out = root / 'tables'; out.mkdir(exist_ok=True)
G = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(root / 'run_greedy' / 'kind*.json'))}
assert not [k for k, v in G.items() if 'error' in v], [k for k, v in G.items() if 'error' in v]
KS = json.load(open(root / 'run_kstar_sample' / 'kstar_sample.json'))
EX = {B: json.load(open(root / 'run_exact' / f'exact_B{B}.json')) for B in (20, 40, 80)}
days = 120.0
rows = []
for k, r in G.items():
    t = r['task']; B = t['B']; Qs = KS[str(B)]['K'] * days
    rows.append(dict(id=k, kind=t['kind'], B=B, seed=t.get('seed'), eps=t.get('eps'), secondary=t.get('secondary'), delta=t.get('delta'),
                     Q_train=r['Q_train'], regret_vs_Qstar=1 - r['Q_train'] / Qs, PA15=r['PA15'], sites=r['sites'], machines=r['machines'],
                     CI=r['CI'], cost=r['cost'], feasible=r['feasible'], served_formal=r['eval']['formal']['served'],
                     served_fresh=r['eval']['fresh']['served'], runtime=r['runtime'], hist=json.dumps(r['hist'])))
df = pd.DataFrame(rows).sort_values(['B', 'kind', 'seed', 'eps', 'secondary', 'delta'])
df.to_csv(out / 'E02_all_designs.csv', index=False)

# Phase A
A = []
for B in (20, 40, 80):
    o = G[f'kindorig_perm_B{B}_seed0']
    K = KS[str(B)]['K']; Qs = K * days
    A.append(dict(B=B, Kstar_day=K, Qstar_train=Qs, Qstar_certified=KS[str(B)]['n_saturated'] > 0 or EX[B]['max_delta0'][-1]['attains'],
                  greedy_Q=o['Q_train'], g_K=1 - o['Q_train'] / Qs, greedy_machines=o['machines'], Kstar_machines_equiv=K / 1700,
                  best_found_greedy_family=df[df.B == B].Q_train.max(), plan=json.dumps(EX[B]['plan'])))
pd.DataFrame(A).to_csv(out / 'E02_phaseA.csv', index=False)

# Phase C: tie-breaking
def jac(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)
def wjac(a, b):
    ks = set(a) | set(b); return sum(min(a.get(k, 0), b.get(k, 0)) for k in ks) / sum(max(a.get(k, 0), b.get(k, 0)) for k in ks)
C = []
for B in (20, 40, 80):
    rs = [G[f'kindorig_perm_B{B}_seed{s}'] for s in range(10)]
    J = [jac(a['site_ids'], b['site_ids']) for a, b in itertools.combinations(rs, 2)]
    W = [wjac(a['cap_by_site'], b['cap_by_site']) for a, b in itertools.combinations(rs, 2)]
    q = np.array([r['Q_train'] for r in rs]); pa = np.array([r['PA15'] for r in rs]); f = np.array([r['eval']['fresh']['served'] for r in rs])
    C.append(dict(B=B, Q_train_min=q.min(), Q_train_max=q.max(), Q_rel_range=(q.max() - q.min()) / q.max(), PA_min=pa.min(), PA_max=pa.max(),
                  fresh_min=f.min(), fresh_max=f.max(), fresh_rel_range=(f.max() - f.min()) / f.max(), jaccard_mean=np.mean(J), jaccard_min=np.min(J),
                  jaccard_max=np.max(J), wjaccard_mean=np.mean(W), wjaccard_min=np.min(W), machines=sorted({r['machines'] for r in rs}),
                  identical_pairs=int(sum(x == 1 for x in J))))
pd.DataFrame(C).to_csv(out / 'E02_phaseC.csv', index=False)

# paired (fresh and formal) vs the original greedy
P = []
for k, r in G.items():
    t = r['task']
    if t['kind'] == 'orig_perm' and t['seed'] == 0:
        continue
    o = G[f"kindorig_perm_B{t['B']}_seed0"]
    for ev in ('formal', 'fresh'):
        p = paired(r['eval'][ev]['served_by_scenario'], o['eval'][ev]['served_by_scenario'])
        P.append(dict(id=k, B=t['B'], eval=ev, **p, PA15_diff_pp=(r['PA15'] - o['PA15']) * 100, Q_train_rel=r['Q_train'] / o['Q_train'] - 1))
pd.DataFrame(P).to_csv(out / 'E02_paired_vs_original.csv', index=False)

# W_A
W = []
for B in (20, 40, 80):
    e = EX[B]
    for key in [k for k in e if k.startswith('max_delta')]:
        dl = float(key.replace('max_delta', ''))
        mx, mn = e[key][-1], e[f'min_delta{dl}' if f'min_delta{dl}' in e else key.replace('max', 'min')][-1]
        W.append(dict(B=B, delta=dl, Amax_milp=mx.get('PA_eval'), Amax_bound=mx.get('PA_bound'), Amax_status=mx.get('status'), Amax_attained=mx.get('attains'),
                      Amax_Q_over_Qstar=mx.get('Q_over_Kstar'), Amin_bound=mn.get('PA_bound'), Amin_milp=mn.get('PA_eval'), Amin_status=mn.get('status'),
                      Amin_attained=mn.get('attains')))
pd.DataFrame(W).to_csv(out / 'E02_WA_milp.csv', index=False)
pd.DataFrame([dict(B=int(B), n=v['n'], n_saturated=v['n_saturated'], PA_min=v['PA_min'], PA_max=v['PA_max'], q_ratio_min=v['q_ratio_range'][0])
              for B, v in KS.items()]).to_csv(out / 'E02_kstar_sample.csv', index=False)
tiny = pd.DataFrame(json.load(open(root / 'run_tiny' / 'tiny_exact.json')))
tiny.to_csv(out / 'E02_tiny.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
for f in ('E02_phaseA', 'E02_phaseC', 'E02_WA_milp', 'E02_kstar_sample'):
    print('==', f); print(pd.read_csv(out / f'{f}.csv').drop(columns=['plan'], errors='ignore').round(4).to_string())
print('== designs'); print(df[['id', 'Q_train', 'regret_vs_Qstar', 'PA15', 'sites', 'machines', 'CI', 'served_formal', 'served_fresh', 'feasible']].round(4).to_string())
pp = pd.read_csv(out / 'E02_paired_vs_original.csv')
print('== paired'); print(pp[pp['eval'] == 'fresh'][['id', 'rel_mean_diff', 'ci_lo', 'ci_hi', 'wins', 'losses', 'PA15_diff_pp', 'Q_train_rel']].round(4).to_string())
g = tiny.groupby('budget').agg(**{f'WA_{d}': (f'WA_{d}', 'mean') for d in (0, 0.01, 0.025, 0.05, 0.1)}, n_opt0=('n_opt_0', 'mean'),
                               orig_regret=('orig_regret', 'mean'), orig_regret_max=('orig_regret', 'max'), orig_gap=('orig_PA_gap_to_Amax0', 'mean'),
                               lexi0_regret=('lexi0_regret', 'mean'), lexi0_gap=('lexi0_PA_gap_to_Amax0', 'mean'),
                               lexi025_regret=('lexi025_regret', 'mean'), lexi025_gap=('lexi025_PA_gap_to_Amax0', 'mean'),
                               WA0_zero=('WA_0', lambda x: int((x < 1e-9).sum())))
print('== tiny'); print(g.round(4).to_string())
g.to_csv(out / 'E02_tiny_summary.csv')
