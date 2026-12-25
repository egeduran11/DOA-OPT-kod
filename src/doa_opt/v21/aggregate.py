"""Aggregate V2.1 experiment outputs (paired comparisons with bootstrap CIs over the 24 holdout scenarios).

    PYTHONPATH=src .venv/bin/python -m doa_opt.v21.aggregate results/v21/2026-12-03_main
Writes summary_*.csv and findings_auto.md into the run directory (new files only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def paired(a, b, seed=7, n=10000):
    """Mean of (a - b) over paired scenarios with a percentile bootstrap 95% CI, wins/losses/ties."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    tol = 1e-9 * max(1.0, np.abs(b).max())
    return dict(mean_diff=float(d.mean()), rel_mean_diff=float(d.mean() / b.mean()) if b.mean() else np.nan,
                ci_lo=float(np.quantile(bs, .025)), ci_hi=float(np.quantile(bs, .975)),
                wins=int((d > tol).sum()), losses=int((d < -tol).sum()), ties=int((np.abs(d) <= tol).sum()))


def sc(s):
    return np.array(json.loads(s), float)


def main(run):
    run = Path(run)
    md = [f'# V2.1 automatic findings tables ({run.name})', '',
          'All values SIMULATED (hypothetical behaviour/cost parameters). F*(B) benchmarks uncertified except X1.', '']
    # X1
    x1 = pd.read_csv(run / 'X1_tiny_exact.csv')
    s1 = x1.groupby(['model', 'budget']).agg(n=('seed', 'size'), regret_greedy_static_mean=('regret_greedy_static', 'mean'),
                                             regret_greedy_static_max=('regret_greedy_static', 'max'),
                                             regret_greedy_nested_mean=('regret_greedy_nested', 'mean'),
                                             regret_greedy_nested_max=('regret_greedy_nested', 'max')).reset_index()
    pon = x1.groupby(['model', 'seed'])[['price_of_nestedness_max', 'price_of_nestedness_mean']].first().reset_index()
    s1.to_csv(run / 'summary_X1.csv', index=False)
    md += ['## X1 tiny exact (exhaustive enumeration; training objective)', s1.round(4).to_markdown(index=False), '',
           f"Price of nestedness (exact): max over instances of PoN_max = {pon.price_of_nestedness_max.max():.4f}; "
           f"instances with PoN_max > 0: {(pon.price_of_nestedness_max > 1e-9).sum()} / {len(pon)}; "
           f"mean PoN_mean = {pon.price_of_nestedness_mean.mean():.4f}", '']
    # X2: policies, paired vs efficiency within typology x incumbent
    x2 = pd.read_csv(run / 'X2_policies.csv')
    rows = []
    for (t, inc), g in x2.groupby(['typology', 'incumbent']):
        base = g[g.policy == 'efficiency']
        if base.empty:
            continue
        bsc = sc(base.ho_served_by_scenario.iloc[0])
        for _, r in g.iterrows():
            p = paired(sc(r.ho_served_by_scenario), bsc)
            rows.append(dict(typology=t, incumbent=inc, policy=r.policy, ho_served=r.ho_served, ho_err=r.ho_err, ho_pa15=r.ho_pa_res_15,
                             ho_rsf=r.ho_rsf, constraints_met=r.constraints_met, new_sites=r.new_sites,
                             concentration=r.concentration_share, psr=r.ho_psr, **{f'vs_eff_{k}': v for k, v in p.items()}))
    s2 = pd.DataFrame(rows)
    s2.to_csv(run / 'summary_X2.csv', index=False)
    md += ['## X2 policies (holdout; paired vs efficiency over 24 scenarios)',
           s2[['typology', 'incumbent', 'policy', 'ho_served', 'ho_err', 'ho_pa15', 'ho_rsf', 'constraints_met', 'new_sites',
               'vs_eff_rel_mean_diff', 'vs_eff_ci_lo', 'vs_eff_ci_hi', 'vs_eff_wins', 'vs_eff_losses']].round(4).to_markdown(index=False), '']
    # X3 Pareto
    x3 = pd.read_csv(run / 'X3_pareto.csv')
    s3 = x3[['typology', 'pa_target', 'constraints_met', 'ho_pa_res_15', 'ho_served', 'ho_err', 'new_sites']].sort_values(['typology', 'pa_target'])
    s3.to_csv(run / 'summary_X3.csv', index=False)
    md += ['## X3 accessibility-efficiency frontier (epsilon-constraint on PA15)', s3.round(4).to_markdown(index=False), '']
    # X4 regret
    x4 = pd.read_csv(run / 'X4_budget_uncertainty.csv')
    s4 = (x4.groupby(['policy', 'approach']).agg(n=('regret', 'size'), regret_mean=('regret', 'mean'), regret_max=('regret', 'max'),
                                                  regret_min=('regret', 'min'), negative=('regret', lambda v: int((v < -1e-9).sum())))
          .reset_index())
    s4.to_csv(run / 'summary_X4.csv', index=False)
    s4b = x4.groupby(['typology', 'policy', 'approach', 'total_budget']).regret.mean().unstack('total_budget').reset_index()
    s4b.to_csv(run / 'summary_X4_by_budget.csv', index=False)
    # paired: rolling vs nested, rolling vs myopic (same typology/policy/path)
    pr = []
    for (t, pol, path), g in x4.groupby(['typology', 'policy', 'path']):
        gg = g.set_index('approach')
        for a, b in (('rolling', 'nested'), ('rolling', 'myopic'), ('nested', 'myopic'), ('perfect_info', 'rolling')):
            if a in gg.index and b in gg.index:
                pr.append(dict(typology=t, policy=pol, path=path, a=a, b=b,
                               **paired(sc(gg.loc[a, 'ho_served_by_scenario']), sc(gg.loc[b, 'ho_served_by_scenario']))))
    pr = pd.DataFrame(pr)
    pr.to_csv(run / 'summary_X4_paired.csv', index=False)
    agg = pr.groupby(['a', 'b']).agg(cases=('mean_diff', 'size'), rel_mean=('rel_mean_diff', 'mean'),
                                     a_better_ci=('ci_lo', lambda v: int((v > 0).sum())),
                                     b_better_ci=('ci_hi', lambda v: int((v < 0).sum()))).reset_index()
    md += ['## X4 budget uncertainty: regret by policy x approach (uncertified benchmark)', s4.round(4).to_markdown(index=False), '',
           '### paired approach comparisons (holdout served; CI excludes 0 counts)', agg.round(4).to_markdown(index=False), '']
    # X5
    x5 = pd.read_csv(run / 'X5_relocation_policy_change.csv')
    s5 = x5[['typology', 'rho', 'approach', 'regret', 'moves', 'ho_served', 'ho_pa_res_15', 'ho_rsf']]
    s5.to_csv(run / 'summary_X5.csv', index=False)
    md += ['## X5 policy change (efficiency -> accessibility) and relocation', s5.round(4).to_markdown(index=False), '']
    # X6
    x6 = pd.read_csv(run / 'X6_utilisation.csv')
    s6 = x6.groupby(['wq_max', 'binding']).target.describe(percentiles=[.1, .5, .9]).reset_index()
    corr = {c: float(np.corrcoef(x6[c], x6.target)[0, 1]) for c in ('peak_hour_share', 'containers_per_visit', 'service_cs2',
                                                                     'rate_per_min', 'storage', 'emptyings_per_day')}
    s6.to_csv(run / 'summary_X6.csv', index=False)
    md += ['## X6 service-level-derived utilisation targets (hypothetical ranges)', s6.round(3).to_markdown(index=False), '',
           'Correlation of target with inputs: ' + ', '.join(f'{k} {v:+.2f}' for k, v in corr.items()), '']
    # X7
    x7 = pd.read_csv(run / 'X7_oat.csv')
    x7.to_csv(run / 'summary_X7.csv', index=False)
    md += ['## X7 one-factor-at-a-time', x7[['typology', 'factor', 'level', 'err', 'pa15', 'rsf', 'cu', 'new_sites', 'machines_added',
                                            'saturated']].round(4).to_markdown(index=False), '']
    (run / 'findings_auto.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main(sys.argv[1])
