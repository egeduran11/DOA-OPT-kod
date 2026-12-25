"""Aggregate V2 experiment outputs: summary CSVs, holdout win/tie/loss, PSR sensitivity curves, plots and
findings_auto.md. Reads only raw_*.csv in the run directory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..stats import describe, paired
from . import evaluate as E

ALG_ORDER = ['random_feasible', 'density_placement', 'mclp_milp', 'v1_milp', 'net_decay_greedy', 'behaviour_greedy',
             'behaviour_greedy_floor']


def aggregate(out):
    out = Path(out)
    R = pd.read_csv(out / 'raw_rows.csv')
    S = pd.read_csv(out / 'raw_scen.csv') if (out / 'raw_scen.csv').exists() else None
    L = ['# V2 automatic findings table', '', f'Run: `{out.name}`. All outputs are SIMULATED under assumed/hypothetical '
         'behavioural and cost parameters on real Antalya geography (or synthetic instances where stated).', '']
    # ------------------------------------------------------------------ E1
    e1 = R[R.experiment == 'E1_algorithms'].copy()
    if len(e1):
        cols = ['ho_err', 'ho_err_p10', 'ho_psr', 'ho_pa_res_15', 'ho_rsf', 'ho_sr', 'ho_cu', 'ho_scm', 'ho_cpar_mean',
                'ho_additional', 'va_err', 'runtime_s', 'own_gap', 'n_sites_open' if 'n_sites_open' in e1 else 'ho_n_sites_open',
                'ho_new_machines_auto', 'ho_new_machines_manual', 'concentration_share', 'low_density_share']
        cols = [c for c in cols if c in e1]
        g = e1.groupby(['incumbent', 'budget', 'algorithm'])[cols].mean().reset_index()
        g['status'] = e1.groupby(['incumbent', 'budget', 'algorithm']).status.agg(lambda s: ','.join(sorted(set(map(str, s))))).values
        g['feasible_all'] = e1.groupby(['incumbent', 'budget', 'algorithm']).feasible.all().values
        g.to_csv(out / 'summary_E1.csv', index=False)
        L += ['## E1 algorithm comparison (whole province, 1 km, holdout = 24 scenarios x 12 months)', '',
              '| incumbent | budget | algorithm | ERR | ERR p10 | PSR | PA15 | RSF | SR | CU | CPAR | runtime s | status |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for _, r in g.sort_values(['incumbent', 'budget', 'algorithm'], key=lambda s: s.map(lambda v: ALG_ORDER.index(v) if v in ALG_ORDER else v)).iterrows():
            L.append(f"| {r.incumbent} | {r.budget:g} | {r.algorithm} | {r.ho_err:.4f} | {r.ho_err_p10:.4f} | {r.ho_psr:.2f} | "
                     f"{r.ho_pa_res_15:.3f} | {r.ho_rsf:.4f} | {r.ho_sr:.4f} | {r.ho_cu:.3f} | {r.ho_cpar_mean:.3f} | {r.runtime_s:.1f} | {r.status} |")
        # win/tie/loss per holdout scenario on ERR vs behaviour_greedy
        if S is not None:
            s1 = S[S.experiment == 'E1_algorithms']
            wtl = []
            for (inc, B), sub in s1.groupby(['incumbent', 'budget']):
                ref = sub[(sub.algorithm == 'behaviour_greedy') & (sub.seed == 0)].set_index('scenario').err
                for a, sa in sub.groupby('algorithm'):
                    if a == 'behaviour_greedy':
                        continue
                    for seed, ss in sa.groupby('seed'):
                        x = ss.set_index('scenario').err.reindex(ref.index)
                        pr = paired(x.values, ref.values)
                        wtl.append(dict(incumbent=inc, budget=B, algorithm=a, seed=seed, vs='behaviour_greedy', **pr))
            W = pd.DataFrame(wtl)
            W.to_csv(out / 'wtl_E1_vs_behaviour_greedy.csv', index=False)
            L += ['', '### Holdout win/tie/loss on ERR vs behaviour_greedy (per scenario; a - b)', '',
                  '| incumbent | budget | algorithm | mean diff | W/T/L |', '|---|---|---|---|---|']
            for _, r in W[W.seed == 0].iterrows():
                L.append(f"| {r.incumbent} | {r.budget:g} | {r.algorithm} | {r.diff_mean:+.4f} | {r.wins}/{r.ties}/{r.losses} |")
            # PSR sensitivity curves (exploratory: vary the ERR threshold, keep PA/RSF thresholds)
            pa = e1.set_index(['incumbent', 'budget', 'algorithm', 'seed']).ho_pa_res_15
            curves = []
            for thr in np.round(np.arange(0.05, 0.61, 0.05), 2):
                for (inc, B, a, seed), ss in s1.groupby(['incumbent', 'budget', 'algorithm', 'seed']):
                    ok = (ss.err >= thr) & (pa.loc[(inc, B, a, seed)] >= E.FORMAL['thresholds']['pa15']) & (ss.rsf >= E.FORMAL['thresholds']['rsf'])
                    curves.append(dict(incumbent=inc, budget=B, algorithm=a, seed=seed, err_threshold=thr, psr=float(ok.mean())))
            pd.DataFrame(curves).to_csv(out / 'psr_sensitivity_E1.csv', index=False)
    # ------------------------------------------------------------------ E0
    e0 = R[R.experiment == 'E0_validation']
    if len(e0):
        e0.to_csv(out / 'summary_E0.csv', index=False)
        L += ['', '## E0 greedy vs exhaustive behavioural optimum (training objective)', '',
              f"cases: {len(e0)}; greedy <= exact in {int(e0.greedy_le_exact.sum())}/{len(e0)}; ratio mean {e0.ratio.mean():.4f}, "
              f"min {e0.ratio.min():.4f}; greedy optimal (ratio >= 0.9999) in {int((e0.ratio >= 0.9999).sum())}/{len(e0)}"]
    # ------------------------------------------------------------------ E3
    e3 = R[R.experiment == 'E3_synthetic']
    if len(e3):
        g3 = e3.groupby(['beta', 'cap', 'rural_pop'])[['concentration_share', 'low_density_share', 'err', 'rsf']].mean().reset_index()
        g3.to_csv(out / 'summary_E3_synthetic.csv', index=False)
        L += ['', '## E3 synthetic concentration vs dispersion (behaviour greedy, budget 12, mean over seeds)', '',
              '| beta | capacity/day | rural pop | concentration share | low-density share | ERR | RSF |', '|---|---|---|---|---|---|---|']
        for _, r in g3.iterrows():
            L.append(f"| {r.beta:g} | {r.cap:g} | {r.rural_pop:g} | {r.concentration_share:.3f} | {r.low_density_share:.3f} | {r.err:.4f} | {r.rsf:.4f} |")
    e3a = R[R.experiment == 'E3_antalya']
    if len(e3a):
        L += ['', '## E3 Antalya sweep (behaviour greedy, budget 25, assumed incumbents)', '',
              '| tag | ho ERR | concentration share | low-density share | sites open | new auto | new manual |', '|---|---|---|---|---|---|---|']
        for _, r in e3a.iterrows():
            L.append(f"| {r.tag} | {r.ho_err:.4f} | {r.concentration_share:.3f} | {r.low_density_share:.3f} | {r.ho_n_sites_open} | "
                     f"{r.ho_new_machines_auto} | {r.ho_new_machines_manual} |")
    # ------------------------------------------------------------------ E4
    e4 = R[R.experiment == 'E4_marginal']
    if len(e4):
        g4 = e4.groupby(['model', 'action']).agg(steps=('step', 'size'), delta_q=('delta_q', 'mean'), throughput=('new_throughput', 'mean'),
                                                  transferred=('transferred', 'mean'), nra_mean=('nra', 'mean'),
                                                  nra_min=('nra', 'min'), nra_max=('nra', 'max')).reset_index()
        g4.to_csv(out / 'summary_E4.csv', index=False)
        L += ['', '## E4 marginal benefit along the behaviour-greedy sequence (annual containers)', '',
              '| eval model | action | steps | mean DeltaQ | mean throughput | mean transferred | NRA mean | NRA min | NRA max |',
              '|---|---|---|---|---|---|---|---|---|']
        for _, r in g4.iterrows():
            L.append(f"| {r.model} | {r.action} | {r.steps} | {r.delta_q:.3e} | {r.throughput:.3e} | {r.transferred:.3e} | "
                     f"{r.nra_mean:.3f} | {r.nra_min:.3f} | {r.nra_max:.3f} |")
    # ------------------------------------------------------------------ E5
    e5 = R[R.experiment == 'E5_equity']
    if len(e5):
        L += ['', '## E5 efficiency-equity (district floor), budget 25', '', '| floor | ho ERR | ho RSF | ho PSR | sites | trained-floor feasible |', '|---|---|---|---|---|---|']
        for _, r in e5.sort_values('floor').iterrows():
            L.append(f"| {r.floor:g} | {r.ho_err:.4f} | {r.ho_rsf:.4f} | {r.ho_psr:.2f} | {r.ho_n_sites_open} | {r.get('floor_feasible', 'n/a')} |")
    e6 = R[R.experiment == 'E6_multiperiod']
    if len(e6):
        L += ['', '## E6 multi-period (2027 -> 2030)', '']
        for _, r in e6.iterrows():
            L.append(f"FEC = {r.fec:.4f} (staged ERR 2030 {r.staged_err_2030:.4f} vs single-stage {r.single_err_2030:.4f}; "
                     f"shared sites {r.overlap_sites}; certificate: {r.certificate})")
    (out / 'findings_auto.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    _plots(out, R, S)


def _plots(out, R, S):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pdir = out / 'plots'
    pdir.mkdir(exist_ok=True)
    budget = R[R.experiment.isin(['E1_algorithms', 'E2_budget']) & (R.incumbent == 'assumed_directory') & (R.seed == 0)]
    if len(budget):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for a, sub in budget.groupby('algorithm'):
            sub = sub.groupby('budget').mean(numeric_only=True).reset_index()
            ax[0].plot(sub.budget, sub.ho_err, 'o-', label=a)
            ax[1].plot(sub.budget, sub.ho_rsf, 'o-', label=a)
        ax[0].set_ylabel('holdout ERR (model-estimated)')
        ax[1].set_ylabel('holdout regional service floor (min district rate)')
        for x in ax:
            x.set_xlabel('budget (abstract units)')
            x.grid(alpha=.3)
        ax[0].legend(fontsize=7)
        fig.suptitle('Budget-performance curves, Antalya 1 km, assumed incumbent scenario (simulated)')
        fig.tight_layout()
        fig.savefig(pdir / 'budget_curves.png', dpi=140)
        plt.close(fig)
    if S is not None and len(S):
        s1 = S[(S.experiment == 'E1_algorithms') & (S.incumbent == 'assumed_directory') & (S.seed == 0)]
        s1 = s1[s1.budget == s1.budget.max()]
        if len(s1):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for a, sub in s1.groupby('algorithm'):
                M = np.array([json.loads(x) for x in sub.monthly_err])
                ax.plot(range(1, 13), M.mean(axis=0), 'o-', label=a)
            ax.set_xlabel('month')
            ax.set_ylabel('holdout ERR (mean over scenarios)')
            ax.set_title(f'Monthly ERR, budget {s1.budget.max():g} (simulated)')
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(pdir / 'monthly_err.png', dpi=140)
            plt.close(fig)
    e5 = R[R.experiment == 'E5_equity']
    e1 = R[(R.experiment == 'E1_algorithms') & (R.seed == 0)]
    if len(e1):
        fig, ax = plt.subplots(figsize=(7, 5))
        for a, sub in e1.groupby('algorithm'):
            ax.scatter(sub.ho_err, sub.ho_rsf, label=a)
        if len(e5):
            e5s = e5.sort_values('floor')
            ax.plot(e5s.ho_err, e5s.ho_rsf, 'k--', label='floor frontier (E5)')
            for _, r in e5s.iterrows():
                ax.annotate(f'{r.floor:g}', (r.ho_err, r.ho_rsf), fontsize=7)
        ax.set_xlabel('holdout ERR (efficiency)')
        ax.set_ylabel('holdout RSF (equity: worst district)')
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        ax.set_title('Efficiency-equity (simulated)')
        fig.tight_layout()
        fig.savefig(pdir / 'efficiency_equity.png', dpi=140)
        plt.close(fig)
    e3 = R[R.experiment == 'E3_synthetic']
    if len(e3):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for (cap, rural), sub in e3.groupby(['cap', 'rural_pop']):
            g = sub.groupby('beta')[['concentration_share', 'low_density_share']].mean().reset_index()
            ax[0].plot(g.beta, g.concentration_share, 'o-', label=f'cap {cap:g}/day, rural {rural:g}')
            ax[1].plot(g.beta, g.low_density_share, 'o-', label=f'cap {cap:g}/day, rural {rural:g}')
        ax[0].set_ylabel('share of new machines added at already-open sites')
        ax[1].set_ylabel('share of new machines in rural villages')
        for x in ax:
            x.set_xlabel('distance sensitivity beta (per minute)')
            x.set_xscale('log')
            x.grid(alpha=.3)
        ax[0].legend(fontsize=7)
        fig.suptitle('SYNTHETIC: concentration vs dispersion chosen by behaviour-aware greedy')
        fig.tight_layout()
        fig.savefig(pdir / 'concentration_dispersion_synthetic.png', dpi=140)
        plt.close(fig)
    e4 = R[R.experiment == 'E4_marginal']
    if len(e4):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for m, sub in e4.groupby('model'):
            ax.plot(sub.step, sub.nra, 'o-', label=f'NRA ({m})')
        ax.axhline(1, color='grey', lw=.8)
        ax.axhline(0, color='grey', lw=.8)
        ax.set_xlabel('greedy step')
        ax.set_ylabel('NRA = DeltaQ / new throughput')
        ax.grid(alpha=.3)
        ax.legend()
        ax.set_title('Net Return Acquisition along the investment sequence (simulated)')
        fig.tight_layout()
        fig.savefig(pdir / 'nra_sequence.png', dpi=140)
        plt.close(fig)
    p = out / 'psr_sensitivity_E1.csv'
    if p.exists():
        C = pd.read_csv(p)
        C = C[(C.incumbent == 'assumed_directory') & (C.seed == 0)]
        C = C[C.budget == C.budget.max()]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for a, sub in C.groupby('algorithm'):
            ax.plot(sub.err_threshold, sub.psr, 'o-', label=a)
        ax.axvline(E.FORMAL['thresholds']['err'], color='k', ls=':', label='formal ERR threshold')
        ax.set_xlabel('ERR threshold (exploratory sweep; PA15 and RSF thresholds fixed)')
        ax.set_ylabel('PSR (share of holdout scenarios)')
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(pdir / 'psr_sensitivity.png', dpi=140)
        plt.close(fig)


if __name__ == '__main__':
    aggregate(sys.argv[1])
