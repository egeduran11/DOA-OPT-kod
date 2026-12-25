import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
root = Path('results/collaboration/E04'); out = root / 'tables'; out.mkdir(exist_ok=True)
R = [json.load(open(p)) for p in sorted(glob.glob(str(root / 'run_synth' / 'inst_*.json')))]
err = [r for r in R if 'error' in r]; print('errors', len(err)); R = [r for r in R if 'error' not in r]
M = ['G0', 'G1', 'G1L', 'G2', 'G2L', 'G3', 'G3m', 'G4', 'G5']
rows = []
for r in R:
    bar = [b['BAR'] for b in r['BAR_G1_path']]
    for m in M:
        x = r['methods'][m]
        rows.append(dict(seed=r['meta']['seed'], regime=r['meta']['regime'], stratum=r['meta']['stratum'], fc=r['meta']['fc'], budget=r['meta']['budget'],
                         n_feasible=r['n_feasible'], n_optima=r['n_optima'], method=m, gap=x['gap'], exact=x['exact'], feasible=x['feasible'],
                         evals=x['evaluations'], runtime=x['runtime'], F_eval=x['F_eval'], BAR1=bar[0] if bar else None, BARmax=max(bar) if bar else None,
                         BARmean=float(np.mean(bar)) if bar else None))
df = pd.DataFrame(rows); df.to_csv(out / 'E04_synth_long.csv', index=False)
def summ(g):
    return pd.Series(dict(n=len(g), gap_mean=g.gap.mean(), gap_median=g.gap.median(), gap_p90=g.gap.quantile(.9), gap_max=g.gap.max(),
                          exact_freq=g.exact.mean(), feasible=g.feasible.mean(), evals_mean=g.evals.mean()))
S = df.groupby('method').apply(summ); S.to_csv(out / 'E04_synth_overall.csv')
SR = df.groupby(['regime', 'method']).apply(summ); SR.to_csv(out / 'E04_synth_by_regime.csv')
SF = df[df.stratum == 'manual'].groupby(['fc', 'method']).apply(summ); SF.to_csv(out / 'E04_synth_by_fc.csv')
ST = df.groupby(['stratum', 'method']).apply(summ); ST.to_csv(out / 'E04_synth_by_stratum.csv')
# win/tie/loss vs G1
w = df.pivot_table(index='seed', columns='method', values='gap')
wtl = {m: dict(win=int((w[m] < w['G1'] - 1e-9).sum()), tie=int((abs(w[m] - w['G1']) <= 1e-9).sum()), loss=int((w[m] > w['G1'] + 1e-9).sum())) for m in M}
pd.DataFrame(wtl).T.to_csv(out / 'E04_synth_wtl_vs_G1.csv')
# BAR predictive value: improvement of G2 over G1 vs BAR
b = df[df.method == 'G1'][['seed', 'BAR1', 'BARmax', 'BARmean', 'fc', 'regime']].merge(w[['G1', 'G2', 'G4']].reset_index(), on='seed')
b['G2_improv'] = b.G1 - b.G2; b['G4_improv'] = b.G1 - b.G4
b.to_csv(out / 'E04_synth_BAR.csv', index=False)
from scipy.stats import spearmanr
cor = {k: spearmanr(b[k], b.G2_improv).correlation for k in ('BAR1', 'BARmax', 'BARmean')}
pd.set_option('display.width', 250)
print(S.round(4)); print(SR.round(4).to_string()); print(SF.round(4).to_string()); print(ST.round(4).to_string()); print(pd.DataFrame(wtl).T)
print('spearman BAR vs G2 improvement', cor)
print(b.groupby(pd.cut(b.BARmax, [0.999, 1.0001, 1.05, 1.2, 10])).agg(n=('seed', 'count'), G2_improv=('G2_improv', 'mean'), share_pos=('G2_improv', lambda x: (x > 1e-9).mean())))
# out-of-sample: F_eval relative to G1
fe = df.pivot_table(index='seed', columns='method', values='F_eval')
print('F_eval rel to G1 (mean):', {m: round(float(((fe[m] - fe['G1']) / fe['G1']).mean()), 4) for m in M})
print('instances with >1 optimum:', int((df[df.method == 'G1'].n_optima > 1).sum()), 'of', len(R))
