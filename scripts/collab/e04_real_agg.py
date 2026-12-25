import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from doa_opt.v21.aggregate import paired
root = Path('results/collaboration/E04'); out = root / 'tables'; out.mkdir(exist_ok=True)
R = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(root / 'run_real' / '*.json')) if 'tasks' not in p}
print('errors', [k for k, v in R.items() if 'error' in v]); R = {k: v for k, v in R.items() if 'error' not in v}
BANKS = ('mnl', 'decay', 'ca_mnl', 'logistic')
rows = []
for k, r in R.items():
    t = r['task']
    row = dict(id=k, district=t['district'], cfg=t['cfg'], B=t['B'], method=t['method'], n=t['n'], model=t.get('model', 'mixed'),
               F=r['F_train'], F_before_LS=r['info'].get('F_before_LS'), machines=r['machines'], sites=r['sites'], auto=r['auto'], CI=r['CI'],
               PA15=r['PA15'], K_day=r['K_day'], cost=r['cost'], feasible=r['feasible'], evals=r['info'].get('evaluations'),
               ls_evals=r['info'].get('ls_evaluations'), ls_moves=len(r['info'].get('moves', []) or []), runtime=r['runtime'], hist=json.dumps(r['hist']))
    for b in BANKS:
        row[f'{b}_mean'] = r['eval'][b]['mean']; row[f'{b}_p10'] = r['eval'][b]['p10']
    rows.append(row)
df = pd.DataFrame(rows).sort_values(['district', 'cfg', 'B', 'model', 'method']); df.to_csv(out / 'E04_real_all.csv', index=False)
P = []
for k, r in R.items():
    t = r['task']
    if t['method'] == 'G1' and t.get('model', 'mixed') == 'mixed':
        continue
    ref_id = f"{t['district']}_{t['cfg']}_B{t['B']}_G1_n{t['n']}"
    if ref_id not in R or k == ref_id:
        continue
    ref = R[ref_id]
    for b in BANKS:
        p = paired(r['eval'][b]['served'], ref['eval'][b]['served'])
        m = np.mean(ref['eval'][b]['served'])
        P.append(dict(id=k, vs='G1', bank=b, rel=p['rel_mean_diff'], lo=p['ci_lo'] / m, hi=p['ci_hi'] / m, wins=p['wins'], losses=p['losses'],
                      F_rel=r['F_train'] / ref['F_train'] - 1))
P = pd.DataFrame(P); P.to_csv(out / 'E04_real_paired_vs_G1.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
print(df[['id', 'F', 'F_before_LS', 'machines', 'sites', 'PA15', 'K_day', 'cost', 'feasible', 'evals', 'ls_moves', 'mnl_mean', 'decay_mean', 'ca_mnl_mean', 'logistic_mean']].round(4).to_string())
print(P.round(4).to_string())
