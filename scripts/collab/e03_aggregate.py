import json, glob, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from doa_opt.v21.aggregate import paired

root = Path('results/collaboration/E03'); out = root / 'tables'; out.mkdir(exist_ok=True)
R = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(root / 'run_main' / '*.json')) if not p.endswith('tasks.json')}
err = [k for k, v in R.items() if 'error' in v]
print('errors', err)
R = {k: v for k, v in R.items() if 'error' not in v}
SETS = ('dev_mnl', 'dev_decay', 'shift_low_demand', 'shift_high_beta')
rows = []
for k, r in R.items():
    t = r['task']
    row = dict(id=k, district=t['district'], B=t['B'], obj=t['obj'], seed=t['seed'], n=t['n'], perm=t.get('perm', 0), days=t.get('annualise') is False,
               F_train=r['F_train'], PA15=r['PA15'], sites=r['sites'], machines=r['machines'], CI=r['CI'], cost=r['cost'], feasible=r['feasible'],
               K_year=r['K_year'], evaluations=r['info']['evaluations'], runtime=r['info']['runtime'])
    for s in SETS:
        e = r['eval'][s]
        row[f'{s}_mean'] = e['mean']; row[f'{s}_p10'] = e['p10']; row[f'{s}_r'] = e['r_mean']
        for eta in ('0.01', '0.05', '0.1'):
            row[f'{s}_CSF{eta}'] = e['CSF'][eta]
    rows.append(row)
df = pd.DataFrame(rows).sort_values(['district', 'obj', 'n', 'seed', 'perm'])
df.to_csv(out / 'E03_all.csv', index=False)

M = df[(df.district == 'Muratpaşa') & (~df.days)]
# reference: N4 perm0
ref = R[[k for k in R if k.startswith('Muratpaşa_B40_N4_seedNone_n1_perm0') and not k.endswith('_days')][0]]
P = []
for k, r in R.items():
    t = r['task']
    if t['district'] != 'Muratpaşa' or k == ref['task']['id']:
        continue
    for s in SETS:
        p = paired(r['eval'][s]['served'], ref['eval'][s]['served'])
        P.append(dict(id=k, obj=t['obj'], n=t['n'], seed=t['seed'], perm=t.get('perm', 0), set=s, rel=p['rel_mean_diff'],
                      ci_lo_rel=p['ci_lo'] / np.mean(ref['eval'][s]['served']), ci_hi_rel=p['ci_hi'] / np.mean(ref['eval'][s]['served']),
                      wins=p['wins'], losses=p['losses']))
P = pd.DataFrame(P); P.to_csv(out / 'E03_paired_vs_N4.csv', index=False)

# summary per configuration (perm 0, all seeds)
g = M[M.perm == 0].groupby(['obj', 'n']).agg(runs=('id', 'count'), PA15=('PA15', 'mean'), PA15_sd=('PA15', 'std'), machines=('machines', 'mean'),
                                              sites=('sites', 'mean'), CI=('CI', 'mean'),
                                              **{f'{s}_mean': (f'{s}_mean', 'mean') for s in SETS},
                                              **{f'{s}_sd': (f'{s}_mean', 'std') for s in SETS},
                                              dev_mnl_p10=('dev_mnl_p10', 'mean'), CSF05_mnl=('dev_mnl_CSF0.05', 'mean'),
                                              CSF05_decay=('dev_decay_CSF0.05', 'mean'), runtime=('runtime', 'mean'))
g.to_csv(out / 'E03_config_summary.csv')
pr = P[P.perm == 0].groupby(['obj', 'n', 'set']).agg(rel_mean=('rel', 'mean'), rel_min=('rel', 'min'), rel_max=('rel', 'max'),
                                                   ci_lo_min=('ci_lo_rel', 'min'), ci_hi_max=('ci_hi_rel', 'max'), runs=('rel', 'count')).reset_index()
pr.to_csv(out / 'E03_paired_summary.csv', index=False)


# stability across site orders (H1) and across training seeds
def jac(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)
def wjac(a, b):
    ks = set(a) | set(b); return sum(min(a.get(k, 0), b.get(k, 0)) for k in ks) / sum(max(a.get(k, 0), b.get(k, 0)) for k in ks)
S = []
for obj, n, seed in (('N4', 1, None), ('N12', 1, None), ('S12', 8, 31001)):
    rs = [r for r in R.values() if r['task']['district'] == 'Muratpaşa' and r['task']['obj'] == obj and r['task']['n'] == n
          and r['task']['seed'] == seed and r['task'].get('annualise', True) is not False]
    if len(rs) < 2: continue
    J = [jac(a['site_ids'], b['site_ids']) for a, b in itertools.combinations(rs, 2)]
    W = [wjac(a['cap_by_site'], b['cap_by_site']) for a, b in itertools.combinations(rs, 2)]
    dm = np.array([r['eval']['dev_mnl']['mean'] for r in rs]); dd = np.array([r['eval']['dev_decay']['mean'] for r in rs])
    pa = np.array([r['PA15'] for r in rs]); F = np.array([r['F_train'] for r in rs])
    S.append(dict(config=f'{obj}' + (f' n={n} seed={seed}' if seed else ''), orders=len(rs), jaccard_mean=np.mean(J), jaccard_min=np.min(J),
                  wjaccard_mean=np.mean(W), F_train_rel_range=(F.max() - F.min()) / F.max(), PA15_min=pa.min(), PA15_max=pa.max(),
                  dev_mnl_rel_range=(dm.max() - dm.min()) / dm.max(), dev_decay_rel_range=(dd.max() - dd.min()) / dd.max()))
for obj in ('S12', 'S4'):
    for n in (4, 8, 16):
        rs = [r for r in R.values() if r['task']['district'] == 'Muratpaşa' and r['task']['obj'] == obj and r['task']['n'] == n and not r['task'].get('perm')]
        if len(rs) < 2: continue
        J = [jac(a['site_ids'], b['site_ids']) for a, b in itertools.combinations(rs, 2)]
        dm = np.array([r['eval']['dev_mnl']['mean'] for r in rs])
        S.append(dict(config=f'{obj} n={n} across training seeds', orders=len(rs), jaccard_mean=np.mean(J), jaccard_min=np.min(J),
                      wjaccard_mean=np.mean([wjac(a['cap_by_site'], b['cap_by_site']) for a, b in itertools.combinations(rs, 2)]),
                      PA15_min=min(r['PA15'] for r in rs), PA15_max=max(r['PA15'] for r in rs), dev_mnl_rel_range=(dm.max() - dm.min()) / dm.max()))
S = pd.DataFrame(S); S.to_csv(out / 'E03_stability.csv', index=False)

# AF
A = []
for r in R.values():
    for a in r.get('AF', []) or []:
        A.append(dict(config=r['task']['obj'] + (f" n={r['task']['n']}" if r['task']['seed'] else ''), **a))
A = pd.DataFrame(A); A.to_csv(out / 'E03_AF.csv', index=False)

pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60)
print(g.round(4).to_string()); print(pr.round(4).to_string()); print(S.round(4).to_string())
if len(A): print(A.round(4).to_string())
print(df[df.district != 'Muratpaşa'][['id', 'B', 'PA15', 'sites', 'machines', 'dev_mnl_mean', 'dev_decay_mean', 'shift_low_demand_mean', 'shift_high_beta_mean', 'dev_mnl_CSF0.05']].round(4).to_string())
