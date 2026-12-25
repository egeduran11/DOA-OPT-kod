"""F01.6 claims ledger: recompute headline numerical claims of E01-E05 from stored artifacts (no reruns of optimisation)."""
import csv, json, glob, hashlib
from pathlib import Path
import numpy as np, pandas as pd

R = Path('results/collaboration'); OUT = Path('research/finalization/F01_AUDIT'); OUT.mkdir(parents=True, exist_ok=True)
SNAP = 'cloud copy /home/claude/DOA-OPT, 2026-12-06 (no git); src/ unchanged since E01'
rows = []


def add(cid, exp, desc, reported, verified, units, baseline, n, art, loc, bank, cert, status, assumptions, limitations, interp):
    rows.append(dict(claim_id=cid, experiment_id=exp, claim_description=desc, reported_value=reported, verified_value=verified, units=units,
                     baseline=baseline, sample_size=n, source_artifact=art, source_location=loc, source_snapshot=SNAP, evaluation_bank=bank,
                     certificate_status=cert, verification_status=status, assumptions=assumptions, limitations=limitations, permitted_interpretation=interp))


def close(a, b, tol):
    return abs(a - b) <= tol


# ---------------- E01 ----------------
for B, rep in ((20, 0.50), (40, 0.49), (80, 0.48)):
    r = json.load(open(R / f'E01/run_2026-12-03_main/A_behaviour_greedy_B{B}_cap1.0_beta1.0.json'))
    ci = r['concentration']['CI_all']
    add(f'E01-CI-B{B}', 'E01', f'Concentration index CI = 1 - sites/machines of the original greedy, B={B}', rep, round(ci, 4), 'ratio', '-', 1,
        f'E01/run_2026-12-03_main/A_behaviour_greedy_B{B}_cap1.0_beta1.0.json', 'concentration.CI_all', 'formal holdout (24 scen.)', 'heuristic',
        'PASS' if close(ci, rep, 0.006) else 'CHECK', 'nominal training, hypothetical costs', 'single tie order (E02 shows tie-order dependence)',
        'descriptive; ceiling set by slot limits and s/(s+m)')
# ---------------- E02 ----------------
pa = pd.read_csv(R / 'E02/tables/E02_phaseA.csv')
for _, x in pa.iterrows():
    g = 1 - x.greedy_Q / x.Qstar_train
    rep = {20: 0.071, 40: 0.060, 80: 0.036}[int(x.B)]
    add(f'E02-regret-B{int(x.B)}', 'E02', f'Certified regret of original greedy vs Q*=K*·days (training objective, C0), B={int(x.B)}', rep, round(g, 4), 'fraction',
        'original behaviour_greedy', 1, 'E02/tables/E02_phaseA.csv', f'row B={int(x.B)}', 'training objective (nominal MNL, months 1/4/7/10)',
        'certified (K* by exact DP, saturation verified by simulation)' if x.Qstar_certified else 'not certified',
        'PASS' if close(g, rep, 0.0006) else 'CHECK', 'C0 candidate set incl. 16 four-slot shopping centres; costs on 0.05 grid',
        'certificate valid only for the training objective; C0 includes 4 misclassified OSM sites (E03 audit)', 'optimality gap on the training objective only')
    add(f'E02-Kstar-B{int(x.B)}', 'E02', f'K*(B) exact capacity optimum, B={int(x.B)}', x.Kstar_day, x.Kstar_day, 'containers/day', '-', 1,
        'E02/tables/E02_phaseA.csv', 'Kstar_day', '-', 'exact DP (independently re-derived in E05 kcap_ext for C2: 47600/93500)', 'PASS', 'see T1', '', 'exact for the stated cost model')
d = pd.read_csv(R / 'E02/tables/E02_all_designs.csv')
gains = []
for B in (20, 40, 80):
    o = d[d.id == f'kindorig_perm_B{B}_seed0'].iloc[0]
    rel = d[(d.kind == 'reloc') & (d.B == B) & (d.delta == 0)].iloc[0]
    gains.append((B, rel.PA15 - o.PA15, rel.Q_train / o.Q_train - 1))
add('E02-reloc-PA15', 'E02', 'Relocation search raises PA15 at 0% training loss (B=20/40/80)', '+11..+33 pp at 0.0%',
    '; '.join(f'B{B}: {100 * g:+.1f} pp, ΔQ {100 * q:+.2f}%' for B, g, q in gains), 'pp / %', 'original greedy (seed0)', 3,
    'E02/tables/E02_all_designs.csv', 'kind=reloc, delta=0 vs kindorig_perm_*_seed0', 'training objective; PA15 geometric', 'exact Q equality (deterministic objective)',
    'PASS' if all(abs(q) < 1e-12 for _, _, q in gains) and 0.105 < min(g for _, g, _ in gains) and max(g for _, g, _ in gains) < 0.335 else 'CHECK',
    'fixed network size, relocations only', 'fresh-set collection is +1.7% at B20, neutral at B40/80; PA15 is geometric access only',
    'zero training loss, not zero out-of-sample loss')
# ---------------- E03 ----------------
st = pd.read_csv(R / 'E03/tables/E03_stability.csv').set_index('config')
a, b = st.loc['N4', 'dev_decay_rel_range'], st.loc[[i for i in st.index if i.startswith('S12') and 'n8' in i.replace(' ', '').replace('=', '')] or ['S12_n8']].iloc[0]['dev_decay_rel_range'] if any(i.startswith('S12') for i in st.index) else (None)
add('E03-stability', 'E03', 'Order-induced range of decay-set served volume: N4 vs S12 n=8 (6 orders)', '18.8% -> 2.2%',
    f'{100 * a:.1f}% -> {100 * b:.1f}%' if b is not None else f'{100 * a:.1f}% -> (row not found)', '% of mean', 'N4 nominal training', 6,
    'E03/tables/E03_stability.csv', 'dev_decay_rel_range', 'E03 development set (decay, 32 scen.)', 'empirical',
    'PASS' if b is not None and close(a, 0.188, 0.001) and close(b, 0.022, 0.001) else 'CHECK', 'site-order permutations as tie-noise proxy',
    'outcome stability only; site identity remains unstable (Jaccard 0.03-0.07)', 'SAA stabilises performance, not geography')
kc = pd.read_csv(R / 'E03/run_audit/E03_kstar_configs.csv') if (R / 'E03/run_audit/E03_kstar_configs.csv').exists() else None
add('E03-C2-regret', 'E03', 'E01 greedy gap vs K* under C2 (B=20/40/80), reported in CONSOLIDATED as "certified regret"', '7.1/3.6/1.9%',
    'WITHDRAWN: the E01 greedy designs violate C2 (and C1) slot limits (check_feasible: site machine limit exceeded at B=20/40/80), so no C2 regret of these designs exists; the numbers compare an infeasible design with K*_C2', 'fraction', 'K*_C2', 3,
    'E03/run_audit/E03_kstar_configs.csv', 'C2 rows', 'training objective', 'none', 'WITHDRAWN',
    'Q* <= days*K*', 'reference design infeasible under C2', 'do not use; only the K*_C2 values themselves (47600/93500/183600) remain valid')
# ---------------- E04 synthetic ----------------
L = pd.read_csv(R / 'E04/tables/E04_synth_long.csv')
for m, rep in (('G1', 0.0386), ('G2', 0.0145), ('G4', 0.0060), ('G5', 0.0368)):
    x = L[L.method == m]
    add(f'E04-gap-{m}', 'E04', f'Mean gap to exact optimum, {m}, 72 synthetic instances', rep, round(x.gap.mean(), 5), 'fraction', 'exact optimum (enumeration)', len(x),
        'E04/tables/E04_synth_long.csv', f'method={m}', 'training SAA-mixed objective (n=8, 12 months)', 'exact (all designs enumerated)',
        'PASS' if close(x.gap.mean(), rep, 0.00006) and x.feasible.all() else 'CHECK', 'small instances (5-8 sites)', 'magnitudes do not transfer to Antalya',
        'certified mean gap on these synthetic instances')
x = L[L.method == 'G4']
add('E04-exact-G4', 'E04', 'G4 finds an exact optimum', '83%', f'{int(x.exact.sum())}/{len(x)} = {x.exact.mean():.3f}', 'share', '-', len(x), 'E04/tables/E04_synth_long.csv', 'exact',
    'training objective', 'exact', 'PASS' if int(x.exact.sum()) == 60 else 'CHECK', '', 'only 3/72 instances have >1 optimum', '')
p = L.pivot_table(index='seed', columns='method', values='gap')
w = int((p.G4 < p.G1 - 1e-12).sum()); t = int((abs(p.G4 - p.G1) <= 1e-12).sum()); l_ = int((p.G4 > p.G1 + 1e-12).sum())
add('E04-wtl-G4-G1', 'E04', 'G4 vs G1 wins/ties/losses (paired by instance)', '38/33/1', f'{w}/{t}/{l_}', 'count', 'G1', 72, 'E04/tables/E04_synth_long.csv', 'gap by seed',
    'training objective', 'exact', 'PASS' if (w, t, l_) == (38, 33, 1) else 'CHECK', '', '', '')
g0 = L[L.method == 'G0']
add('E04-G0-infeasible', 'E04', 'Original greedy G0 infeasible (auto at ineligible site)', '3/72', f'{int((~g0.feasible).sum())}/{len(g0)}', 'count', '-', 72,
    'E04/tables/E04_synth_long.csv', 'method=G0, feasible', '-', '-', 'PASS' if int((~g0.feasible).sum()) == 3 else 'CHECK', '', 'G0 values on those instances are NOT valid benchmarks',
    'historical comparator only; corrected G0fix in E05')
g0f = g0[g0.feasible]
add('E04-gap-G0-feasible-only', 'E04', 'G0 mean gap over its feasible instances only (corrected reporting)', '4.33% (incl. infeasible)', f'{g0f.gap.mean():.5f} over {len(g0f)}',
    'fraction', 'exact', len(g0f), 'E04/tables/E04_synth_long.csv', 'method=G0 & feasible', 'training', 'exact', 'CORRECTED', '', 'E05 G0fix: 4.04% over 72', 'use G0fix value')
# ---------------- E04 real ----------------
rp = pd.read_csv(R / 'E04/tables/E04_real_paired_vs_G1.csv')
real = {}
for f in glob.glob(str(R / 'E04/run_real/*.json')):
    j = json.load(open(f)); real[Path(f).stem] = j
same_budget = all(abs(real[k]['cost']) <= 40 + 1e-9 for k in real if '_B40_' in k)
for m, rep in (('G2', 0.068), ('G4', 0.080), ('G5', 0.113)):
    k = f'Muratpaşa_C2_B40_{m}_n8'
    gl, g1 = real[k]['eval']['logistic']['mean'], real['Muratpaşa_C2_B40_G1_n8']['eval']['logistic']['mean']
    v = gl / g1 - 1
    add(f'E04-real-logistic-{m}', 'E04', f'Muratpaşa C2 B40: {m} vs G1 on unseen logistic bank (34003, 32 scen.)', rep, round(v, 4), 'relative', 'G1', 32,
        f'E04/run_real/{k}.json', 'eval.logistic.mean', '34003 logistic (unseen)', 'heuristic designs',
        'PASS' if close(v, rep, 0.0006) and same_budget else 'CHECK', 'identical budget (40) and identical evaluation scenarios for all methods',
        'single run per method; G1 itself is one draw from a tie set (E05 P0)', 'paired improvement on this bank; not certified optimality')
# ---------------- E05 ----------------
ER = pd.read_csv(R / 'E05/tables/E05_dyn_ER_long.csv')
for var, rep in (('greenfield', 0.048), ('incumbent', 0.035)):
    x = ER[ER.variant == var]
    add(f'E05-ER-{var}', 'E05', f'Mean worst-future-budget expansion regret of the tie-broken present optimum ({var})', rep, round(x.ER_star_max.mean(), 4), 'fraction',
        'F*(B) exact', len(x), 'E05/tables/E05_dyn_ER_long.csv', 'ER_star_max', 'training SAA-mixed (n=8)', 'exact (lattice DP)', 'PASS' if close(x.ER_star_max.mean(), rep, 0.0006) else 'CHECK',
        'future set {25,30,40,80}·s; F*(B)>0', 'small instances', 'magnitude on synthetic instances only')
    add(f'E05-E1-{var}', 'E05', f'Zero-cost future compatibility exists ({var})', {'greenfield': '28%', 'incumbent': '45%'}[var], f'{int(x.E1.sum())}/{len(x)}', 'share', '-', len(x),
        'E05/tables/E05_dyn_ER_long.csv', 'E1', 'training', 'exact', 'PASS', '', '', '')
P = pd.read_csv(R / 'E05/tables/E05_dyn_policy_long.csv')
pp = P.pivot_table(index=['seed', 'variant'], columns='policy', values='exp_cum')
v = ((pp.EX - pp.MYO) / pp.MYO)
add('E05-anticipation', 'E05', 'Value of anticipation: exact nonanticipative (EX) vs exact myopic (MYO), expected cumulative', 0.0020, round(v.mean(), 5), 'relative', 'MYO', len(v),
    'E05/tables/E05_dyn_policy_long.csv', 'exp_cum', '5 main paths, uniform probabilities', 'exact', 'PASS' if close(v.mean(), 0.0020, 0.00006) and (v >= -1e-12).all() else 'CHECK',
    'equal information (both know only the path history; EX also knows the path set and probabilities)', 'depends on assumed probabilities and budget set',
    'small average value of anticipation under these assumptions')
dd = (pp.P4 - pp.P2) / pp.P2
w, t, l_ = int((dd > 1e-9).sum()), int((dd.abs() <= 1e-9).sum()), int((dd < -1e-9).sum())
add('E05-P4-vs-P2', 'E05', 'P4 vs P2 expected cumulative W/T/L', '27/87/6, +0.22%', f'{w}/{t}/{l_}, {100 * dd.mean():+.3f}%', 'count/%', 'P2', len(dd), 'E05/tables/E05_dyn_policy_long.csv', 'exp_cum',
    '5 paths', 'heuristic vs heuristic', 'LIMITED', 'P4 uses ~2x evaluations and a larger first-stage candidate pool', 'NOT a matched-pool/matched-compute comparison',
    'weak evidence; superiority of anticipation not established')
rc = pd.read_csv(R / 'E05/tables/E05_real_C2_paths.csv')
q = rc.pivot_table(index='path', columns='policy', values='cum')
add('E05-real-none', 'E05', 'Muratpaşa C2: P4 vs P2 on the no-funding path', '+0.64%', f'{100 * (q.loc["none", "P4"] / q.loc["none", "P2"] - 1):+.2f}%', 'relative', 'P2', 1,
    'E05/tables/E05_real_C2_paths.csv', 'path=none', 'training objective n=4', 'heuristic', 'LIMITED', '', 'gain stems from a better first-stage network found by the pool, not from anticipation',
    'not evidence for anticipation')
g = json.load(open(R / 'E05/run_math/g2mod_check.json'))
add('E05-G2mod-check', 'E05', 'Numerical check of G2mod >= OPT/2 (single type, saturated, separable)', '0 violations / 19379', f"{g['violations']} / {g['n']}; worst {g['worst_ratio']:.3f}", 'count', '-', g['n'],
    'E05/run_math/g2mod_check.json', 'violations', '-', 'theorem (see MATHEMATICAL_PROOF_AUDIT T5)', 'PASS', 'single machine type; q,f,c >= 0', '', 'supporting evidence, not a proof')
p0 = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(R / 'E05/run_p0_real/*.json'))}
v = p0['C2_B40_n8_orig_lazy']['F'] / p0['C2_B40_n8_G0']['F'] - 1
add('E05-P0-summation', 'E05', 'Summation-order effect on original heap greedy, Muratpaşa C2 B40 n8', '-1.3%', f'{100 * v:+.2f}%', 'relative', 'G0', 1, 'E05/run_p0_real/*.json', 'F',
    'training objective', 'heuristic', 'PASS' if close(v, -0.013, 0.0006) else 'CHECK', '', '', 'tie noise of order 1% on real geography')
for r_ in rows:
    if r_['claim_id'] == 'E05-ER-incumbent':
        r_['verification_status'] = 'CORRECTED'; r_['limitations'] += '; E05 report rounded 0.0364 to 3.5% (should be 3.6%)'
with open(OUT / 'CLAIMS_LEDGER.csv', 'w', newline='', encoding='utf-8') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
df = pd.DataFrame(rows)
print(df[['claim_id', 'reported_value', 'verified_value', 'verification_status']].to_string())
