"""Aggregate E01 raw outputs into tables (new files only)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from doa_opt.v21.aggregate import paired

run = Path(sys.argv[1])
R = {p.stem: json.load(open(p)) for p in run.glob('*.json') if p.name != 'config.json'}
errs = [k for k, v in R.items() if 'error' in v]
assert not errs, errs


def row(r, ev='eval_formal'):
    t, s, c, u, k = r['task'], r[ev]['summary'], r['concentration'], r['utilisation'], r['kappa']
    info = r['info']
    cert = ('exact for own objective' if info.get('proven_optimal') else
            ('own-objective MILP, not proven' if t['method'] in ('mclp_milp', 'v1_milp') else 'heuristic (no certificate)'))
    return dict(id=t['id'], exp=t['exp'], method=t['method'] + ('_max1site' if t.get('max1') else ''), budget=t['budget'],
                cap=t['cap'], beta=t['beta'], eval=ev.replace('eval_', ''), cost=s['cost'], feasible=s['feasible'],
                served=s['served'], served_sd=float(np.std(r[ev]['served_by_scenario'], ddof=1)),
                ERR=s['err'], ERR_p10=s['err_p10'], PA15=s['pa_res_15'], PA10=s['pa_res_10'], RSF=s['rsf'], CU=s['cu'],
                PSR=s['psr'], sites=s['n_sites_open'], N_auto=c['N_auto'], N_manual=c['N_manual'],
                CI_all=c['CI_all'], CI_auto=c['CI_auto'], CI_manual=c['CI_manual'], HHI_C=c['HHI_C'],
                mixed_sites=c['mixed_type_sites'], kappa=k['kappa_annual'],
                kappa_min_month=min(k['kappa_monthly']), kappa_max_month=max(k['kappa_monthly']),
                capacity_lost=s['capacity_lost'], nonreturn=s['behavioural_nonreturn'], potential=s['potential'],
                util_min=u['util_min'], util_med=u['util_median'], util_p90=u['util_p90'], util_max=u['util_max'],
                sat_frac=u['saturated_fraction'], util_cw=u['util_capacity_weighted'],
                latent_med=u['latent_load_ratio_median'], latent_min=u['latent_load_ratio_min'],
                certificate=cert, solver_status=info.get('status'), gap=info.get('gap'),
                runtime_s=info.get('wall_runtime'))


rows = [row(r) for r in R.values()] + [row(r, 'eval_matched') for r in R.values() if 'eval_matched' in r]
df = pd.DataFrame(rows).sort_values(['exp', 'budget', 'method', 'cap', 'beta', 'eval'])
df.to_csv(run / 'E01_summary.csv', index=False)

# paired comparisons vs behaviour_greedy, Experiment A
pr = []
for b in (20, 40, 80):
    ref = R[f'A_behaviour_greedy_B{b}_cap1.0_beta1.0']['eval_formal']['served_by_scenario']
    for m in ('density_placement', 'mclp_milp', 'v1_milp'):
        x = R[f'A_{m}_B{b}_cap1.0_beta1.0']['eval_formal']['served_by_scenario']
        pr.append(dict(budget=b, method=m, vs='behaviour_greedy', **paired(x, ref)))
    x = R[f'A_max1_behaviour_greedy_B{b}_cap1.0_beta1.0']['eval_formal']['served_by_scenario']
    pr.append(dict(budget=b, method='behaviour_greedy_max1site', vs='behaviour_greedy', **paired(x, ref)))
pd.DataFrame(pr).to_csv(run / 'E01_paired_A.csv', index=False)

# MBP (independently optimised networks; NOT sequential investments)
mbp = []
for m in ('density_placement', 'mclp_milp', 'v1_milp', 'behaviour_greedy'):
    Q = {b: np.array(R[f'A_{m}_B{b}_cap1.0_beta1.0']['eval_formal']['served_by_scenario']) for b in (20, 40, 80)}
    for b1, b2 in ((20, 40), (40, 80)):
        d = (Q[b2] - Q[b1]) / (b2 - b1)
        mbp.append(dict(method=m, transition=f'{b1}->{b2}', MBP_mean=d.mean(), MBP_min=d.min(), MBP_max=d.max(),
                        avg_productivity_b1=Q[b1].mean() / b1, avg_productivity_b2=Q[b2].mean() / b2))
pd.DataFrame(mbp).to_csv(run / 'E01_MBP.csv', index=False)

# D4 accessibility opportunity cost + dominance, per budget (Experiment A designs incl. max1)
aoc = []
A = df[(df.exp.isin(['A', 'A_max1'])) & (df['eval'] == 'formal')]
for b, g in A.groupby('budget'):
    g = g.reset_index(drop=True)
    for i, a in g.iterrows():
        dom = any((o.served >= a.served and o.PA15 >= a.PA15 and (o.served > a.served or o.PA15 > a.PA15)) for _, o in g.iterrows())
        aoc.append(dict(budget=b, method=a.method, served=a.served, PA15=a.PA15, dominated=dom))
    for i, hr in g.iterrows():
        for j, ha in g.iterrows():
            if hr.served > ha.served and ha.PA15 > hr.PA15:
                aoc.append(dict(budget=b, high_return=hr.method, high_access=ha.method,
                                AOC_containers_per_pp=(hr.served - ha.served) / ((ha.PA15 - hr.PA15) * 100),
                                served_loss_rel=(hr.served - ha.served) / hr.served, PA15_gain_pp=(ha.PA15 - hr.PA15) * 100))
pd.DataFrame(aoc).to_csv(run / 'E01_AOC.csv', index=False)

# allocation-mechanism sensitivity: ranking per budget
al = []
for b in (20, 40, 80):
    ids = {m: f'A_{m}_B{b}_cap1.0_beta1.0' for m in ('density_placement', 'mclp_milp', 'v1_milp', 'behaviour_greedy')}
    ids['behaviour_greedy_max1site'] = f'A_max1_behaviour_greedy_B{b}_cap1.0_beta1.0'
    for mech in ('ration_retry', 'ration_retry_consistent', 'full_redistribution', 'ca_mnl', 'ideal_lp'):
        vals = {m: float(np.mean(R[i]['allocation'][mech])) for m, i in ids.items()}
        rank = sorted(vals, key=lambda m: -vals[m])
        for m, v in vals.items():
            al.append(dict(budget=b, mechanism=mech, method=m, served_mnl_mean=v, rank=rank.index(m) + 1))
pd.DataFrame(al).to_csv(run / 'E01_allocation.csv', index=False)
print(df[df['eval'] == 'formal'][['id', 'cost', 'served', 'ERR', 'PA15', 'RSF', 'CU', 'CI_all', 'HHI_C', 'PSR', 'kappa', 'sites',
                                  'N_auto', 'N_manual', 'certificate', 'runtime_s']].to_string())
