"""Aggregate E05 exact synthetic results -> results/collaboration/E05/tables/*.csv + witnesses.json"""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd

root = Path('results/collaboration/E05'); tab = root / 'tables'; tab.mkdir(exist_ok=True)
R = [json.load(open(p)) for p in sorted(glob.glob(str(root / 'run_dyn' / 'inst_*.json')))]
err = [r['meta']['seed'] for r in R if 'error' in r]
R = [r for r in R if 'error' not in r]
MAIN = ['none', 'gradual', 'early', 'late', 'irregular']
FUT = ['25', '30', '40', '80']
pol_main = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'MYO', 'P4x_0.0', 'P4x_0.025', 'P4x_0.1', 'EX', 'EXmmr', 'PI']
er_rows, pol_rows, path_rows, dev_rows, bnd_rows = [], [], [], [], []
for r in R:
    m = r['meta']
    for var in ('greenfield', 'incumbent'):
        g = r[var]
        base = dict(seed=m['seed'], regime=m['regime'], fc=m['fc'], pattern=m['pattern'], stratum=m['stratum'], variant=var, N=r['N'])
        row = dict(base, n_opt=g['n_present_optima'], E1=g['E1_zero_cost_compatible'], E1_tb=g['E1_tiebroken_star_compatible'],
                   PFC_monotone=g['PFC_monotone'], EXmmr_worst=g['EXmmr_worst_regret'],
                   argmin_changes_with_set=len(set(g['argmin_by_set'].values())) > 1)
        for b in FUT:
            row[f'ER_star_{b}'] = g['ER_star'][b]; row[f'ER_bestopt_{b}'] = g['ER_star_best_of_optima'][b]
        row['ER_star_max'] = max(g['ER_star'].values()); row['ER_bestopt_max'] = max(g['ER_star_best_of_optima'].values())
        for d, v in g['PFC'].items():
            row[f'PFC_{d}'] = v; row[f'loss_{d}'] = g['P4x_present_loss'][d]
        er_rows.append(row)
        for x in g['ER_bounds']:
            bnd_rows.append(dict(base, **x))
        for pn, pm in g['policies'].items():
            pr = dict(base, policy=pn, gap_EX=pm['gap_EX'], worst_regret=pm['worst_regret'], exp_cum=pm['exp_cum'], evals=pm['evaluations'],
                      nonanticipative=g['nonanticipative'].get(pn))
            pol_rows.append(pr)
            for p, x in pm['paths'].items():
                pa = dict(base, policy=pn, path=p, cum=x['cum'], init=x['init'], final=x['final'], unspent=x['unspent'], feasible=x['feasible'],
                          PA15=x['PA15'], irrev=x.get('irrev'), contin=x.get('contin'), gap_final=x.get('gap_final'), regret_PI=x.get('regret_PI'),
                          final_shift=x.get('final_shift'), machines=x['machines'])
                (path_rows if p in MAIN else dev_rows).append(pa)
ER = pd.DataFrame(er_rows); P = pd.DataFrame(pol_rows); PA = pd.DataFrame(path_rows); DV = pd.DataFrame(dev_rows); BD = pd.DataFrame(bnd_rows)
for n, d in (('ER', ER), ('policy', P), ('paths', PA), ('dev', DV), ('bounds', BD)):
    d.to_csv(tab / f'E05_dyn_{n}_long.csv', index=False)

S = {}
S['n_instances'] = len(R); S['errors'] = err
S['E1_freq'] = ER.groupby(['variant', 'regime']).E1.mean().round(3).unstack().to_dict()
S['E1_overall'] = {v: float(ER[ER.variant == v].E1.mean()) for v in ('greenfield', 'incumbent')}
S['E1_tiebroken_overall'] = {v: float(ER[ER.variant == v].E1_tb.mean()) for v in ('greenfield', 'incumbent')}
S['PFC_monotone_all'] = bool(ER.PFC_monotone.all())
cols = [f'ER_star_{b}' for b in FUT] + ['ER_star_max', 'ER_bestopt_max'] + [f'PFC_{d}' for d in ('0.0', '0.01', '0.025', '0.05', '0.1')]
t1 = ER.groupby(['variant', 'regime'])[cols].mean().round(4); t1.to_csv(tab / 'E05_ER_by_regime.csv')
t1b = ER.groupby(['variant', 'fc'])[cols].mean().round(4); t1b.to_csv(tab / 'E05_ER_by_fc.csv')
t1c = ER.groupby(['variant'])[cols + [f'loss_{d}' for d in ('0.0', '0.01', '0.025', '0.05', '0.1')]].agg(['mean', 'max']).round(4); t1c.to_csv(tab / 'E05_ER_overall.csv')
S['share_ER_star_max_gt_1pct'] = ER.groupby('variant').apply(lambda d: float((d.ER_star_max > 0.01).mean())).to_dict()
S['share_PFC0_lt_ERstar'] = ER.groupby('variant').apply(lambda d: float((d['PFC_0.0'] < d.ER_star_max - 1e-12).mean())).to_dict()
S['argmin_changes_with_set'] = ER.groupby('variant').argmin_changes_with_set.mean().to_dict()
# policies
t2 = P.groupby(['variant', 'policy'])[['gap_EX', 'worst_regret', 'evals']].agg(['mean', 'max']).round(4); t2.to_csv(tab / 'E05_policy_overall.csv')
t3 = P.pivot_table(index=['variant', 'regime'], columns='policy', values='gap_EX', aggfunc='mean').round(4); t3.to_csv(tab / 'E05_policy_gapEX_by_regime.csv')
t4 = PA.pivot_table(index=['variant', 'path'], columns='policy', values='regret_PI', aggfunc='mean').round(4); t4.to_csv(tab / 'E05_policy_regret_by_path.csv')
t5 = PA.groupby(['variant', 'policy'])[['irrev', 'contin', 'gap_final', 'unspent', 'PA15']].mean().round(4); t5.to_csv(tab / 'E05_decomposition.csv')
S['nonanticipativity'] = P.groupby('policy').nonanticipative.mean().to_dict()
S['all_feasible'] = bool(PA.feasible.all() and DV.feasible.all())


def wtl(a, b, var=None, col='exp_cum'):
    x = P[(P.policy == a)].set_index(['seed', 'variant'])[col]; y = P[(P.policy == b)].set_index(['seed', 'variant'])[col]
    dd = (x - y) / y.abs().clip(lower=1e-12)
    return dict(wins=int((dd > 1e-9).sum()), ties=int((dd.abs() <= 1e-9).sum()), losses=int((dd < -1e-9).sum()), mean_rel=float(dd.mean()))
S['wtl_expected_cum'] = {f'{a}_vs_{b}': wtl(a, b) for a, b in (('P4', 'P2'), ('P5', 'P2'), ('P4', 'P5'), ('P4x_0.025', 'MYO'), ('P4x_0.0', 'MYO'), ('P2', 'P1'), ('P6', 'P2'), ('MYO', 'P2'), ('EX', 'MYO'))}
# no-funding path: does future compatibility cost present service?
nf = PA[PA.path == 'none'].pivot_table(index=['seed', 'variant'], columns='policy', values='cum')
S['none_path_rel_to_MYO'] = {p: float(((nf[p] - nf['MYO']) / nf['MYO']).mean()) for p in nf.columns}
S['none_path_P4_loses_vs_P2'] = int(((nf['P4'] - nf['P2']) < -1e-9 * nf['P2']).sum())
# dev paths (final F relative to MYO on the same path)
dv = DV.pivot_table(index=['seed', 'variant', 'path'], columns='policy', values='final')
S['dev_final_rel_MYO'] = {path: {p: float(((g[p] - g['MYO']) / g['MYO']).mean()) for p in dv.columns} for path, g in dv.groupby(level='path')}
sh = PA.pivot_table(index=['seed', 'variant', 'path'], columns='policy', values='final_shift')
S['shift_final_rel_MYO'] = {p: float(((sh[p] - sh['MYO']) / sh['MYO']).mean()) for p in sh.columns}
# bounds
S['bounds_valid_all'] = bool(BD.valid.all())
S['bounds_width_by_regime'] = BD.groupby('regime').width.mean().round(4).to_dict()
S['bounds_tight_share_by_regime'] = BD.groupby('regime').apply(lambda d: float((d.width < 1e-3).mean())).to_dict()
# ---- witnesses for E3 (smallest N first) ----
W = {}
er_g = ER.sort_values('N')
w = er_g[er_g.ER_star_max > 0].sort_values(['ER_star_max'], ascending=False).head(1)
W['present_optimal_poor_future'] = w[['seed', 'variant', 'regime', 'fc', 'N', 'ER_star_max', 'ER_bestopt_max', 'PFC_0.0', 'PFC_0.1']].to_dict('records')
w = er_g[(er_g['PFC_0.1'] < er_g['PFC_0.0'] - 1e-9)].head(3)
W['flexibility_needs_present_sacrifice'] = w[['seed', 'variant', 'regime', 'fc', 'N', 'PFC_0.0', 'PFC_0.1', 'loss_0.1']].to_dict('records')
w = er_g[er_g.argmin_changes_with_set].head(3)
W['best_initial_depends_on_budget_set'] = w[['seed', 'variant', 'regime', 'fc', 'N']].to_dict('records')
x = nf.reset_index()
x['P4x_vs_MYO_none'] = (x['P4x_0.1'] - x['MYO']) / x['MYO']
W['flexibility_harms_present_service'] = x.sort_values('P4x_vs_MYO_none').head(3)[['seed', 'variant', 'P4x_vs_MYO_none']].to_dict('records')
pp = P.pivot_table(index=['seed', 'variant'], columns='policy', values='exp_cum')
y = ((pp['P4'] - pp['P2']) / pp['P2']).sort_values()
W['P4_worse_than_P2_expected'] = [dict(seed=int(i[0]), variant=i[1], rel=float(v)) for i, v in y.head(3).items() if v < 0]
y = ((pp['P4x_0.025'] - pp['EX']) / pp['EX']).sort_values()
W['P4x_vs_EX_worst'] = [dict(seed=int(i[0]), variant=i[1], rel=float(v)) for i, v in y.head(3).items()]
S['witnesses'] = W
json.dump(S, open(tab / 'E05_dyn_summary.json', 'w'), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:6000])
print(t1); print(t3); print(t4)
