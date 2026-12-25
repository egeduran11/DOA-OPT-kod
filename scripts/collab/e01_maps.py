"""E01 maps, plots and per-location explanations (reads raw outputs only; writes new files)."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts/collab')
from e01_case import build_district_case
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import DemandParams, BehaviourParams, FacilityParams
from doa_opt.v2.behaviour import simulate

run = Path(sys.argv[1]); ext = Path(sys.argv[2]) if len(sys.argv) > 2 else None
figs = run / 'figures'; figs.mkdir(exist_ok=True)
R = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(run / '*.json')) if 'config' not in p}
if ext:
    R.update({Path(p).stem: json.load(open(p)) for p in glob.glob(str(ext / '*.json')) if 'config' not in p})
c = build_district_case(cache_dir='results/collaboration/E01/cache')
dist = gpd.read_file('data/processed/boundaries.gpkg', layer='districts').to_crs('EPSG:32636')
mp = dist[dist.name.str.contains('Muratpaşa')]
cells, sites = c.cells, c.sites
res = 500
dens = cells['pop'].values / 0.25
xmin, ymin, xmax, ymax = mp.total_bounds
pad = 600


def base(ax, values, cmap, norm, title):
    patches = [Rectangle((x - res / 2, y - res / 2), res, res) for x, y in zip(cells.x, cells.y)]
    pc = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor='none')
    pc.set_array(np.asarray(values))
    ax.add_collection(pc)
    mp.boundary.plot(ax=ax, color='k', lw=0.8)
    ax.set_xlim(xmin - pad, xmax + pad); ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel(''); ax.set_title(title, fontsize=10)
    return pc


def facilities(ax, design):
    d = np.asarray(design); n = d.sum(axis=1); o = n > 0
    for k, col, lab in ((0, '#d62728', 'otomatik'), (1, '#1f77b4', 'manuel')):
        m = o & (d[:, k] > 0)
        ax.scatter(sites.x[m], sites.y[m], s=18 * d[m].sum(axis=1) ** 1.3, c=col, edgecolor='white', lw=0.6, zorder=5, label=lab)
    ax.plot([xmax - 2500, xmax - 500], [ymin + 300, ymin + 300], 'k-', lw=3)
    ax.text(xmax - 1500, ymin + 500, '2 km', ha='center', fontsize=7)


norm_p = LogNorm(vmin=max(dens[dens > 0].min(), 50), vmax=dens.max())
# ---- figure 1: behaviour-aware greedy, budgets 20/40/80: population + facilities / unserved demand
fig, axs = plt.subplots(2, 3, figsize=(17, 7.2), constrained_layout=True)
unserved = {}
for b in (20, 40, 80):
    r = R[f'A_behaviour_greedy_B{b}_cap1.0_beta1.0']
    unserved[b] = np.array(r['eval_formal']['cell_potential_mean']) - np.array(r['eval_formal']['cell_served_mean'])
vmax_u = max(u.max() for u in unserved.values())
for i, b in enumerate((20, 40, 80)):
    r = R[f'A_behaviour_greedy_B{b}_cap1.0_beta1.0']; s = r['eval_formal']['summary']; cc = r['concentration']
    pc = base(axs[0, i], np.maximum(dens, 50), 'Greys', norm_p,
              f'Bütçe {b}: {cc["L_all"]} nokta, {cc["N_all"]} makine (CI={cc["CI_all"]:.2f})\nERR={s["err"]:.3f}  PA15={s["pa_res_15"]:.2f}  CU={s["cu"]:.2f}')
    facilities(axs[0, i], r['design'])
    pu = base(axs[1, i], unserved[b] / 1e6, 'OrRd', plt.Normalize(0, vmax_u / 1e6), f'Bütçe {b}: karşılanmayan talep')
    facilities(axs[1, i], r['design'])
fig.colorbar(pc, ax=axs[0, :], shrink=0.7, label='nüfus yoğunluğu (kişi/km², log)')
fig.colorbar(pu, ax=axs[1, :], shrink=0.7, label='karşılanmayan talep (milyon kap/yıl)')
axs[0, 0].legend(loc='lower left', bbox_to_anchor=(0, -0.02), fontsize=7, title='tip (boyut = makine sayısı)', title_fontsize=7)
fig.suptitle('E01 — Muratpaşa, davranış-duyarlı açgözlü yöntem, sıfırdan ağ (SİMÜLASYON; varsayımsal maliyet/kapasite/davranış)', fontsize=11)
fig.savefig(figs / 'E01_map_greedy_budgets.png', dpi=130); plt.close(fig)

# ---- figure 2: all methods x budgets
meth = [('density_placement', 'Yoğunluk'), ('mclp_milp', 'MCLP (MILP)'), ('v1_milp', 'V1 (MILP)'),
        ('behaviour_greedy', 'Davranış-açgözlü'), ('max1', 'Açgözlü, nokta başına ≤1')]
fig, axs = plt.subplots(3, 5, figsize=(22, 13))
for i, b in enumerate((20, 40, 80)):
    for j, (m, lab) in enumerate(meth):
        key = f'A_max1_behaviour_greedy_B{b}_cap1.0_beta1.0' if m == 'max1' else f'A_{m}_B{b}_cap1.0_beta1.0'
        r = R[key]; s = r['eval_formal']['summary']
        base(axs[i, j], np.maximum(dens, 50), 'Greys', norm_p,
             f'{lab}, B={b} (harcanan {s["cost"]:.1f})\n{s["n_sites_open"]} nokta, {r["concentration"]["N_all"]} mak.  ERR={s["err"]:.3f}  PA15={s["pa_res_15"]:.2f}')
        facilities(axs[i, j], r['design'])
fig.suptitle('E01 — yöntem karşılaştırması, aynı ölçek ve kapsam (SİMÜLASYON)', fontsize=13)
fig.savefig(figs / 'E01_map_methods.png', dpi=110, bbox_inches='tight'); plt.close(fig)

# ---- plots
df = pd.read_csv(run / 'E01_summary.csv'); df = df[df['eval'] == 'formal']
A = df[df.exp.isin(['A', 'A_max1'])]
fig, axs = plt.subplots(2, 3, figsize=(16, 9))
for m, g in A.groupby('method'):
    g = g.sort_values('budget')
    axs[0, 0].plot(g.budget, g.ERR, 'o-', label=m); axs[0, 1].plot(g.budget, g.PA15, 'o-', label=m)
    axs[0, 2].plot(g.PA15, g.ERR, 'o', label=m)
    for _, x in g.iterrows(): axs[0, 2].annotate(int(x.budget), (x.PA15, x.ERR), fontsize=7)
axs[0, 0].set(xlabel='bütçe', ylabel='ERR (holdout ort.)', title='Bütçe – iade oranı'); axs[0, 0].legend(fontsize=7)
axs[0, 1].set(xlabel='bütçe', ylabel='PA15', title='Bütçe – erişilebilirlik')
axs[0, 2].set(xlabel='PA15', ylabel='ERR', title='İade oranı – erişilebilirlik (etiket = bütçe)')
G = df[df.method == 'behaviour_greedy']
if ext:
    for p in glob.glob(str(ext / 'B_*.json')):
        r = json.load(open(p)); G = pd.concat([G, pd.DataFrame([dict(kappa=r['kappa']['kappa_annual'], CI_all=r['concentration']['CI_all'], exp='B_ext', cap=r['task']['cap'], budget=40)])])
for e, g in G.groupby('exp'):
    axs[1, 0].scatter(g.kappa, g.CI_all, label=e)
axs[1, 0].axvline(1, color='grey', ls=':')
axs[1, 0].set(xscale='log', xlabel='κ = kapasite / potansiyel talep (yıllık)', ylabel='CI = 1 − L/N', title='Kapasite kıtlığı – yoğunlaşma (açgözlü)'); axs[1, 0].legend(fontsize=7)
for b in (20, 40, 80):
    u = R[f'A_behaviour_greedy_B{b}_cap1.0_beta1.0']['utilisation']['util_per_site']
    axs[1, 1].hist(u, bins=np.linspace(0, 1, 26), alpha=.5, label=f'B={b}')
axs[1, 1].set(xlabel='gerçekleşen kullanım (nokta, yıllık, senaryo ort.)', ylabel='nokta sayısı', title='Makine kullanım dağılımı (açgözlü)'); axs[1, 1].legend()
for b in (20, 40, 80):
    l = R[f'A_behaviour_greedy_B{b}_cap1.0_beta1.0']['utilisation']['latent_ratio_per_site']
    axs[1, 2].hist(l, bins=30, alpha=.5, label=f'B={b}')
axs[1, 2].axvline(1, color='k', ls=':')
axs[1, 2].set(xlabel='gizli yük / kapasite (nominal parametre, kapasite öncesi)', ylabel='nokta sayısı', title='Gizli talep, kapasiteyi aşan'); axs[1, 2].legend()
fig.suptitle('E01 grafikleri (SİMÜLASYON)'); fig.tight_layout()
fig.savefig(figs / 'E01_plots.png', dpi=120); plt.close(fig)

# ---- location explanations (greedy B40)
r = R['A_behaviour_greedy_B40_cap1.0_beta1.0']; d = np.array(r['design']); fp = FacilityParams()
bp, dp = BehaviourParams(), DemandParams(); M = (1, 4, 7, 10)
D = c.demand(dp, M); w = E.DAYS[list(M)][None, :]
Q0 = float((simulate(c, d, D, bp, fp)['served_cell'] * w).sum())
acc0, _ = E.accessibility(c, d, taus=(15,))
order = {t['site']: i + 1 for i, t in reversed(list(enumerate(r['trace'])))}
util = dict(zip(np.nonzero(d.sum(1) > 0)[0], r['utilisation']['util_per_site']))
lat = dict(zip(np.nonzero(d.sum(1) > 0)[0], r['utilisation']['latent_ratio_per_site']))
n = d.sum(1)
picks = [r['trace'][0]['site'], int(np.argmax(n)), int([j for j in np.nonzero(n == 1)[0]][0])]
t15 = c.travel_minutes(BehaviourParams(mode='walk'))
rows = []
for j in picks:
    dd = d.copy(); dd[j] = 0
    Qm = float((simulate(c, dd, D, bp, fp)['served_cell'] * w).sum())
    accm, _ = E.accessibility(c, dd, taus=(15,))
    m = (c.ps == j) & (t15 <= 15)
    pop15 = float(c.cells['pop'].values[c.pc[m]].sum())
    # strongest feasible alternative: move site j's machines to one unopened site with enough slots (training objective)
    best = (None, -np.inf, None)
    for a in np.nonzero((n == 0) & (c.sites.max_machines.values >= n[j]) & c.sites.manual_eligible.values)[0]:
        da = dd.copy(); da[a, 1] = n[j]
        q = float((simulate(c, da, D, bp, fp)['served_cell'] * w).sum())
        if q > best[1]:
            acca, _ = E.accessibility(c, da, taus=(15,)); best = (a, q, acca['pa_res_15'])
    a = best[0]
    rows.append(dict(site=int(j), name=sites.name[j], site_class=sites.site_class[j], lon=sites.lon[j], lat=sites.lat[j],
                     greedy_step_first_opened=order.get(j), machines=int(n[j]), type='manual', capacity_day=float(n[j] * fp.capacity_day('manual')),
                     residents_within_15min_walk=pop15, latent_load_over_capacity=lat[j], realised_utilisation=util[j],
                     marginal_training_Q_of_site=Q0 - Qm, marginal_training_Q_if_at_full_capacity=float(n[j] * 1700 * w.sum()),
                     PA15_contribution_pp=(acc0['pa_res_15'] - accm['pa_res_15']) * 100,
                     best_alternative_site=int(a), best_alternative_name=sites.name[a], best_alternative_class=sites.site_class[a],
                     alternative_training_Q_minus_selected=best[1] - Q0, alternative_PA15_minus_selected_pp=(best[2] - acc0['pa_res_15']) * 100))
pd.DataFrame(rows).to_csv(run / 'E01_location_explanations.csv', index=False)
print(pd.DataFrame(rows).T.to_string())
