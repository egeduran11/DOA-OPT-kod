"""F04 aggregation: applies the frozen decision rules (HYPOTHESIS_SPECIFICATIONS.csv) to the confirmation outputs.
Bootstrap: 10,000 resamples, numpy default_rng(20261206) (fixed before any aggregation). Usage:
    python f04_agg.py [scen] [static] [dyn] [real]"""
import json, sys, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

R = Path('results/confirmation/F04'); OUT = Path('research/finalization/F04_CONFIRMATION'); OUT.mkdir(parents=True, exist_ok=True)
NB = 10000
rng = lambda: np.random.default_rng(20261206)


def boot_mean(x, n=NB):
    x = np.asarray(x, float); g = rng()
    idx = g.integers(0, len(x), (n, len(x)))
    return x[idx].mean(1)


def bca_lower_upper(x, alpha_lo, alpha_hi, n=NB):
    """BCa bootstrap interval for the mean."""
    x = np.asarray(x, float); th = x.mean(); bs = boot_mean(x, n)
    z0 = stats.norm.ppf(np.clip((bs < th).mean(), 1e-6, 1 - 1e-6))
    jack = np.array([np.delete(x, i).mean() for i in range(len(x))]); jm = jack.mean()
    a = ((jm - jack) ** 3).sum() / (6 * (((jm - jack) ** 2).sum()) ** 1.5 + 1e-300)
    def q(al):
        z = stats.norm.ppf(al); return stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    return float(np.quantile(bs, q(alpha_lo))), float(np.quantile(bs, q(alpha_hi)))


def verdict(lo, hi, thr):
    return 'SUPPORTED' if lo > thr else ('NOT SUPPORTED' if hi < thr else 'INCONCLUSIVE')


def holm(ps):
    """ps: dict name -> one-sided p. Returns dict name -> adjusted p (Holm)."""
    items = sorted(ps.items(), key=lambda kv: kv[1]); m = len(items); out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


# ---------------- H4 / H5 ----------------
def scen():
    rows = [json.loads(p.read_text()) for p in sorted((R / 'scen').glob('*.json'))]
    df = pd.DataFrame(rows)
    models = ['native', 'mnl', 'decay', 'ca_mnl', 'logistic']
    piv = {m: df.pivot(index='k', columns='net', values=m) for m in models}
    res = {'n_scenarios': int(df.k.nunique())}
    h4 = {}
    for m in models:
        g = (piv[m]['G4'] / piv[m]['G1'] - 1) * 100
        lo, hi = bca_lower_upper(g, 0.025, 0.975)
        w = stats.wilcoxon(piv[m]['G4'], piv[m]['G1'], zero_method='zsplit') if (g != 0).any() else None
        h4[m] = dict(mean_gain_pct=round(g.mean(), 4), ci95=[round(lo, 4), round(hi, 4)], wins=int((g > 1e-9).sum()), ties=int((g.abs() <= 1e-9).sum()),
                     losses=int((g < -1e-9).sum()), wilcoxon_p=(float(w.pvalue) if w else None),
                     G5_vs_G1_mean_pct=round(((piv[m]['G5'] / piv[m]['G1'] - 1) * 100).mean(), 4))
    unseen_ok = any(h4[m]['ci95'][0] > 0 for m in ('ca_mnl', 'logistic'))
    h4['decision'] = 'SUPPORTED' if (h4['mnl']['ci95'][0] > 0 and unseen_ok) else ('NOT SUPPORTED' if h4['mnl']['ci95'][1] < 0 else 'INCONCLUSIVE')
    h4['rule'] = 'SUPPORTED if lower 95% bound > 0 in mnl and in >= 1 unseen model (ca_mnl, logistic)'
    res['H4'] = h4
    h5 = {}
    for m in models:
        a, b = piv[m]['G1_nominal'].values, piv[m]['G1'].values
        cv = lambda v: v.std(ddof=1) / v.mean()
        ratio = cv(a) / cv(b) if cv(b) > 0 else float('inf')
        g = rng(); idx = g.integers(0, len(a), (NB, len(a)))
        bs = np.array([cv(a[i]) / cv(b[i]) if cv(b[i]) > 0 else np.inf for i in idx])
        lo, hi = np.quantile(bs, [0.025, 0.975])
        h5[m] = dict(cv_nominal=round(cv(a), 5), cv_saa=round(cv(b), 5), ratio=round(ratio, 4), ci95=[round(float(lo), 4), round(float(hi), 4)],
                     mean_nominal=float(a.mean()), mean_saa=float(b.mean()))
    h5['decision'] = verdict(h5['native']['ci95'][0], h5['native']['ci95'][1], 1.05) if h5['native']['ci95'][1] >= 1.0 else 'NOT SUPPORTED'
    if h5['native']['ci95'][0] <= 1.05 and h5['native']['ci95'][1] >= 1.0:
        h5['decision'] = 'INCONCLUSIVE'
    h5['rule'] = 'native model: SUPPORTED if lower 95% bound of CV ratio (nominal/SAA) > 1.05; NOT SUPPORTED if upper < 1.0; else INCONCLUSIVE'
    res['H5'] = h5
    return res


# ---------------- H2 / H3 ----------------
def static():
    rows = []
    for p in sorted((R / 'static').glob('inst_*.json')):
        r = json.loads(p.read_text())
        if 'error' in r:
            rows.append(dict(seed=int(p.stem[5:]), error=True)); continue
        m = r['meta']
        rows.append(dict(seed=m['seed'], regime=m['regime'], stratum=m['stratum'], fc=m['fc'], n_optima=r['n_optima'],
                         **{f'gap_{k}': v['gap'] * 100 for k, v in r['methods'].items()}, **{f'feas_{k}': v['feasible'] for k, v in r['methods'].items()}))
    df = pd.DataFrame(rows)
    res = dict(n_total=int(len(df)), n_error=int(df.get('error', pd.Series(dtype=bool)).fillna(False).sum()))
    df = df[~df.get('error', pd.Series(False, index=df.index)).fillna(False).astype(bool)]
    df.to_csv(OUT / 'F04_static_long.csv', index=False)
    res['n'] = int(len(df)); res['by_regime_n'] = df.regime.value_counts().to_dict()
    res['infeasible_designs'] = {k: int((~df[k]).sum()) for k in df.columns if k.startswith('feas_')}
    d3 = df.gap_G1 - df.gap_G4
    lo, hi = bca_lower_upper(d3, 0.0125, 0.9875)
    w = stats.wilcoxon(df.gap_G1, df.gap_G4, zero_method='zsplit', alternative='greater')
    res['H3'] = dict(mean_diff_pp=round(d3.mean(), 4), median_pp=round(d3.median(), 4), lower_98_75=round(lo, 4), upper_98_75=round(hi, 4),
                     wins_G4=int((d3 > 1e-9).sum()), ties=int((d3.abs() <= 1e-9).sum()), losses=int((d3 < -1e-9).sum()), p_one_sided=float(w.pvalue),
                     threshold_pp=0.5, decision=verdict(lo, hi, 0.5))
    sc = (df.gap_G5 - df.gap_G4)[df.regime == 'scarcity']; ac = (df.gap_G5 - df.gap_G4)[df.regime == 'access']
    inter = ac.mean() - sc.mean()
    g = rng(); bs = np.array([g.choice(ac.values, len(ac)).mean() - g.choice(sc.values, len(sc)).mean() for _ in range(NB)])
    lo2, hi2 = np.quantile(bs, [0.0125, 0.9875])
    welch = stats.ttest_ind(ac, sc, equal_var=False, alternative='greater')
    mw = stats.mannwhitneyu(ac, sc, alternative='greater')
    res['H2'] = dict(mean_G5_minus_G4_scarcity_pp=round(sc.mean(), 4), mean_G5_minus_G4_access_pp=round(ac.mean(), 4),
                     transition_pp=round((df.gap_G5 - df.gap_G4)[df.regime == 'transition'].mean(), 4),
                     interaction_pp=round(inter, 4), lower_98_75=round(float(lo2), 4), upper_98_75=round(float(hi2), 4),
                     welch_p_one_sided=float(welch.pvalue), mannwhitney_p=float(mw.pvalue), threshold_pp=2.0, decision=verdict(lo2, hi2, 2.0))
    res['gaps_by_regime_pp'] = df.groupby('regime')[[c for c in df.columns if c.startswith('gap_')]].mean().round(4).to_dict('index')
    res['exact_share'] = {k[4:]: round(float((df[k] <= 1e-7).mean()), 4) for k in df.columns if k.startswith('gap_')}
    # one-sided p for Holm (H2: Welch vs threshold 2 pp; H3: t vs threshold 0.5 pp)
    res['_p_H2'] = float(stats.ttest_ind(ac - 2.0, sc, equal_var=False, alternative='greater').pvalue)
    res['_p_H3'] = float(stats.ttest_1samp(d3 - 0.5, 0, alternative='greater').pvalue)
    return res


# ---------------- H1 / H6 / D1 ----------------
def dyn():
    recs, er, pol = [], [], []
    for p in sorted((R / 'dyn').glob('inst_*.json')):
        r = json.loads(p.read_text())
        if 'error' in r:
            recs.append(dict(seed=int(p.stem[5:]), error=True)); continue
        m = r['meta']
        for v in ('greenfield', 'incumbent'):
            x = r[v]
            er.append(dict(seed=m['seed'], variant=v, regime=m['regime'], ER_star_max=max(x['ER_star'].values()) * 100,
                           ER_bestopt_max=max(x['ER_star_best_of_optima'].values()) * 100, n_opt=x['n_present_optima'], E1=x['E1_zero_cost_compatible']))
            for name, mm in x['policies'].items():
                if name.startswith('P4x'):
                    continue
                row = dict(seed=m['seed'], variant=v, regime=m['regime'], policy=name, exp_cum=mm['exp_cum'], gap_EX=mm['gap_EX'] * 100,
                           evaluations=mm['evaluations'])
                for pth, q in mm['paths'].items():
                    if 'cum' in q:
                        row[f'{pth}_cum'] = q['cum']; row[f'{pth}_init'] = q['init']; row[f'{pth}_final'] = q['final']; row[f'{pth}_irrev'] = q.get('irrev', np.nan) * 100 if q.get('irrev') is not None else np.nan
                        row[f'{pth}_feasible'] = q['feasible']
                    if 'stress_status' in q:
                        row[f'{pth}_status'] = q['stress_status'][:12]
                pol.append(row)
    E_ = pd.DataFrame(er); P = pd.DataFrame(pol)
    E_.to_csv(OUT / 'F04_dyn_ER_long.csv', index=False); P.to_csv(OUT / 'F04_dyn_policy_long.csv', index=False)
    res = dict(n_seeds=int(E_.seed.nunique()), n_error=int(sum(1 for x in recs if x.get('error'))))
    s = E_.groupby('seed').ER_star_max.mean()
    lo, hi = bca_lower_upper(s, 0.0125, 0.9875)
    res['H1'] = dict(mean_pp=round(s.mean(), 4), median_pp=round(s.median(), 4), lower_98_75=round(lo, 4), upper_98_75=round(hi, 4),
                     share_seeds_ER_pos=round(float((s > 1e-9).mean()), 4), sign_test_p=float(stats.binomtest(int((s > 1e-9).sum()), int((s.abs() > 1e-9).sum()) or 1, 0.5, alternative='greater').pvalue) if (s.abs() > 1e-9).any() else None,
                     by_variant={k: round(v, 4) for k, v in E_.groupby('variant').ER_star_max.mean().items()},
                     by_regime={k: round(v, 4) for k, v in E_.groupby('regime').ER_star_max.mean().items()},
                     ER_bestopt_mean_pp=round(E_.groupby('seed').ER_bestopt_max.mean().mean(), 4),
                     E1_share=round(float(E_.E1.mean()), 4), threshold_pp=1.0, decision=verdict(lo, hi, 1.0))
    res['_p_H1'] = float(stats.ttest_1samp(s - 1.0, 0, alternative='greater').pvalue)
    # H6 descriptive (seed level)
    a = P[P.policy == 'P4'].groupby('seed').exp_cum.mean(); b = P[P.policy == 'P2m'].groupby('seed').exp_cum.mean()
    rel = (a / b - 1) * 100
    lo6, hi6 = bca_lower_upper(rel, 0.025, 0.975)
    h6 = dict(mean_rel_pct=round(rel.mean(), 4), ci95=[round(lo6, 4), round(hi6, 4)], wins=int((rel > 1e-9).sum()), ties=int((rel.abs() <= 1e-9).sum()), losses=int((rel < -1e-9).sum()))
    for metric in ('init', 'final', 'irrev'):
        cols = [f'{p}_{metric}' for p in ('none', 'gradual', 'early', 'late', 'irregular', 'declining')]
        x = P[P.policy == 'P4'].groupby('seed')[cols].mean().mean(1); y = P[P.policy == 'P2m'].groupby('seed')[cols].mean().mean(1)
        h6[f'{metric}_P4_minus_P2m'] = round(float((x - y).mean()) if metric == 'irrev' else float(((x / y) - 1).mean() * 100), 4)
    h6['P4_vs_P2_unmatched_mean_rel_pct'] = round(((P[P.policy == 'P4'].groupby('seed').exp_cum.mean() / P[P.policy == 'P2'].groupby('seed').exp_cum.mean() - 1) * 100).mean(), 4)
    res['H6'] = h6
    res['D1_gap_EX_by_policy_pp'] = P.groupby('policy').gap_EX.mean().round(4).to_dict()
    d1 = {}
    for pth in ('none', 'gradual', 'early', 'late', 'irregular', 'declining'):
        ex = P[P.policy == 'EX'].set_index(['seed', 'variant'])[f'{pth}_cum']
        d1[pth] = {pl: round(float(((ex - P[P.policy == pl].set_index(['seed', 'variant'])[f'{pth}_cum']) / ex).mean() * 100), 4) for pl in ('P1', 'P2', 'P2m', 'P4', 'P5', 'P6', 'MYO')}
    res['D1_gap_to_EX_by_path_pp'] = d1
    st = {}
    for pth in ('withdraw_half', 'withdraw_10'):
        col = f'{pth}_status'
        if col in P:
            st[pth] = P[P.policy.isin(['P2', 'P2m', 'P4', 'P5', 'P6'])][col].value_counts().to_dict()
    res['stress_status_counts'] = st
    return res


# ---------------- district case studies + D2 (descriptive) ----------------
def real():
    res = {}
    for f in sorted((R / 'real').glob('*.json')):
        if f.name == 'tasks.json':
            continue
        r = json.loads(f.read_text()); t = r['task']
        if 'error' in r:
            res[t['id']] = dict(error=r['error'][-300:]); continue
        if t['kind'] == 'REF':
            out = {}
            for b, m in r['ref'].items():
                g4 = m['G4']['F']
                out[b] = {k: dict(F_rel_G4_pct=round((v['F'] / g4 - 1) * 100, 3) if g4 else None, machines=v['machines'], sites=v['sites'], PA15=round(v['PA15'], 4))
                          for k, v in m.items()}
                if 'EXACT' in m:
                    out[b]['gap_to_exact_pct'] = {k: round((1 - v['F'] / m['EXACT']['F']) * 100, 4) if m['EXACT']['F'] else None for k, v in m.items()}
            res[t['id']] = dict(scale=t['scale'], budgets=out)
        else:
            pp = {}
            for pth, q in r['paths'].items():
                rec = q['records']
                pp[pth] = dict(status=q['status'], cum=sum(x['F'] for x in rec) if rec else None, final=rec[-1]['F'] if rec else None,
                               init=rec[0]['F'] if rec else None, final_PA15=round(rec[-1]['PA15'], 4) if rec else None,
                               increments=[round(x['increment'], 4) for x in rec], unspent_final=round(rec[-1]['unspent'], 4) if rec else None)
            res[t['id']] = dict(scale=t['scale'], growth=t.get('growth', False), paths=pp)
    # P2 vs P6 summary per district
    summ = {}
    for d in ['Muratpaşa', 'Kemer', 'Kaş', 'Kumluca', 'İbradı', 'Aksu']:
        keys = [('P2', 'P6')] if d != 'Aksu' else [('P2', 'P6')]
        for g in ([''] if d != 'Aksu' else ['_constant', '_growth']):
            a, b = res.get(f'{d}_P2{g}'), res.get(f'{d}_P6{g}')
            if not a or not b or 'error' in a or 'error' in b:
                continue
            rel = {p: round((a['paths'][p]['cum'] / b['paths'][p]['cum'] - 1) * 100, 3) for p in a['paths'] if a['paths'][p]['cum'] and b['paths'][p]['cum']}
            summ[d + g] = dict(P2_vs_P6_cum_rel_pct=rel, P2_final_PA15={p: a['paths'][p]['final_PA15'] for p in a['paths']}, P6_final_PA15={p: b['paths'][p]['final_PA15'] for p in b['paths']})
    res['_summary_P2_vs_P6'] = summ
    return res


if __name__ == '__main__':
    which = sys.argv[1:] or ['scen', 'static', 'dyn']
    f = OUT / 'F04_RESULTS.json'
    allr = json.loads(f.read_text()) if f.exists() else {}
    for w in which:
        allr[w] = globals()[w]()
    ps = {k: allr[b][f'_p_{k}'] for k, b in (('H1', 'dyn'), ('H2', 'static'), ('H3', 'static')) if b in allr and f'_p_{k}' in allr[b]}
    if len(ps) == 3:
        allr['holm_primary'] = {k: round(v, 6) for k, v in holm(ps).items()}
    f.write_text(json.dumps(allr, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({w: {k: v for k, v in allr[w].items() if k in ('H1', 'H2', 'H3', 'H4', 'H5', 'H6', '_summary_P2_vs_P6')} for w in which}, indent=1, default=float, ensure_ascii=False)[:8000])
