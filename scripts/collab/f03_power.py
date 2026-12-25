"""F03.3: sample sizes from EXPLORATORY effect sizes (E04 synthetic, E05 dynamic). Reads exploratory tables only;
no new runs, no confirmation bank. Normal-approximation paired t sample size, inflated by 1/0.864 (ARE of the
Wilcoxon signed-rank test in the worst case) and rounded up to a multiple of the design stratum count."""
import json, math
import numpy as np, pandas as pd
from scipy.stats import norm
from pathlib import Path

R = Path('results/collaboration'); OUT = Path('research/finalization/F03_FREEZE')
za = lambda a: norm.ppf(1 - a)


def n_paired(sd, delta, alpha=0.05, power=0.9, sided=1, are=0.864):
    """delta = (assumed true effect) - (decision threshold); assumed true effect = HALF the exploratory mean
    (shrinkage against selection / winner's-curse bias)."""
    if sd <= 0: return 2
    n = ((za(alpha / sided) + norm.ppf(power)) * sd / delta) ** 2
    return math.ceil(n / are)


out = {}
s = pd.read_csv(R / 'E04/tables/E04_synth_long.csv')  # all 72 certified instances (column 'exact' = method hit the optimum)
w = s.pivot_table(index=['seed', 'regime', 'stratum', 'fc', 'budget'], columns='method', values='gap').reset_index()
d = (w['G1'] - w['G4']) * 100
out['H_sabio_vs_G1'] = dict(n_explor=int(len(d)), mean_pp=round(d.mean(), 3), sd_pp=round(d.std(), 3), threshold_pp=0.5, assumed_true_pp=round(d.mean() / 2, 3),
                           n_required=n_paired(d.std(), d.mean() / 2 - 0.5, alpha=0.05 / 4))
# regime interaction: (G5 - G4) gap, scarcity vs access; per-instance difference within regime
g = w.assign(diff=(w['G5'] - w['G4']) * 100)
sc, ac = g[g.regime == 'scarcity']['diff'], g[g.regime == 'access']['diff']
sd_pool = math.sqrt((sc.var() + ac.var()) / 2)
inter = ac.mean() - sc.mean()
n_per = math.ceil(2 * ((za(0.05 / 4) + norm.ppf(0.9)) * sd_pool / (inter / 2 - 2.0)) ** 2 / 0.864)
out['H_regime'] = dict(n_explor={'scarcity': int(len(sc)), 'access': int(len(ac))}, mean_pp={'scarcity': round(sc.mean(), 3), 'access': round(ac.mean(), 3)},
                       sd_pooled_pp=round(sd_pool, 3), interaction_pp=round(inter, 3), threshold_pp=2.0, assumed_true_pp=round(inter / 2, 3), n_per_regime=n_per)
e = pd.read_csv(R / 'E05/tables/E05_dyn_ER_long.csv')
er = e['ER_star_max'] * 100
# one-sample: mean ER >= 1 pp (practical threshold); use exploratory SD
out['H_ER'] = dict(n_explor=int(len(er)), mean_pp=round(er.mean(), 3), median_pp=round(er.median(), 3), sd_pp=round(er.std(), 3),
                   share_zero=round(float((er < 1e-9).mean()), 3), threshold_pp=1.0, assumed_true_pp=round(er.mean() / 2, 3), n_required=n_paired(er.std(), er.mean() / 2 - 1.0, alpha=0.05 / 4))
# amendment (ChatGPT F03 review): the seed is the inferential unit; the two variants are averaged within seed
ws = e.pivot(index='seed', columns='variant', values='ER_star_max') * 100
sm = ws.mean(axis=1)
out['H_ER_seed_level'] = dict(n_explor_seeds=int(len(sm)), corr_variants=round(float(ws.corr().iloc[0, 1]), 3), mean_pp=round(sm.mean(), 3),
                              sd_pp=round(sm.std(), 3), threshold_pp=1.0, assumed_true_pp=round(sm.mean() / 2, 3),
                              n_seeds_required=n_paired(sm.std(), sm.mean() / 2 - 1.0, alpha=0.05 / 4),
                              note='supersedes H_ER (which treated 360 instance-variants as independent)')
p = pd.read_csv(R / 'E05/tables/E05_dyn_policy_long.csv')
q = p.pivot_table(index=['seed', 'variant'], columns='policy', values='exp_cum')
dd = (q['P4'] / q['P2'] - 1) * 100
out['H_P4_vs_P2_descriptive'] = dict(n_explor=int(len(dd)), mean_pct=round(dd.mean(), 3), sd_pct=round(dd.std(), 3),
                                     n_for_0p25pct=n_paired(dd.std(), 0.25, alpha=0.05, sided=2),
                                     note='unmatched E05 comparison: P4 had a larger candidate pool; not evidence')
rt = s.groupby('method').runtime.mean().round(3).to_dict()
out['runtime_sec_per_exact_instance_E04'] = rt
(OUT / 'POWER_FROM_EXPLORATORY.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps(out, indent=1, default=float))
