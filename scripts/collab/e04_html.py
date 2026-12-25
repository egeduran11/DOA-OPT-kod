"""E04 Turkish HTML report: maps (C2, B40) for G1 / G2 / G4 / G5, unmet demand under the unseen logistic
model (cell mean over the 32 scenarios of bank 34003), site explanations, budget curve, synthetic exact-gap chart."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from pyproj import Transformer
from e04_real import case, banks, logistic_served
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import site_capacity
from doa_opt.v2.params import FacilityParams

root = Path('results/collaboration/E04')
R = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(root / 'run_real' / '*.json')) if 'tasks' not in p}
c = case('Muratpaşa', 'C2'); fp = FacilityParams()
T = Transformer.from_crs('EPSG:32636', 'EPSG:4326', always_xy=True)
V = [('g1', 'Tekli açgözlü (G1)', 'Muratpaşa_C2_B40_G1_n8'), ('g2', 'Paketli açgözlü (G2)', 'Muratpaşa_C2_B40_G2_n8'),
     ('g4', 'Paketli + yerel arama (G4)', 'Muratpaşa_C2_B40_G4_n8'), ('g5', 'Önce kapasite, sonra yer (G5)', 'Muratpaşa_C2_B40_G5_n8')]
lg = banks()['logistic']
d1 = np.asarray(R[V[0][2]]['design'])
layers = {}
for key, label, rid in V:
    r = R[rid]; d = np.asarray(r['design']); n = d.sum(1); cap = site_capacity(d, fp)
    un = np.zeros(c.n_cells)
    for s in lg:
        D = c.demand(s['dp']); x = logistic_served(c, d, D, s['tau'], s['h'], fp)
        un += ((D - x) * E.DAYS[None, :]).sum(1)
    un /= len(lg)
    sites = []
    for j in np.nonzero(n > 0)[0]:
        n1 = int(d1[j].sum())
        sites.append(dict(lat=float(c.sites.lat[j]), lon=float(c.sites.lon[j]), n=int(n[j]), n_g1=n1, cap=float(cap[j]),
                          name=str(c.sites.name[j]) if c.sites.name[j] == c.sites.name[j] else '(adsız)', cls=str(c.sites.site_class[j]),
                          slots=int(c.sites.max_machines[j]), new=bool(n1 == 0)))
    layers[key] = dict(label=label, F=r['F_train'], PA15=r['PA15'], machines=r['machines'], nsites=r['sites'], cost=r['cost'],
                       ev={b: r['eval'][b]['mean'] for b in ('mnl', 'decay', 'ca_mnl', 'logistic')}, unmet=un.round(0).tolist(), sites=sites,
                       removed=[dict(lat=float(c.sites.lat[j]), lon=float(c.sites.lon[j]), n_g1=int(d1[j].sum()),
                                     name=str(c.sites.name[j]) if c.sites.name[j] == c.sites.name[j] else '(adsız)') for j in np.nonzero((d1.sum(1) > 0) & (n == 0))[0]])
cells = []
h = c.res_m / 2
for x, y, p in zip(c.cells.x, c.cells.y, c.cells['pop']):
    xs, ys = T.transform([x - h, x + h, x + h, x - h], [y - h, y - h, y + h, y + h])
    cells.append(dict(p=[[ys[k], xs[k]] for k in range(4)], pop=float(p)))
umax = float(np.quantile(np.concatenate([l['unmet'] for l in layers.values()]), 0.99))
curve = []
for B, n in ((20, 4), (40, 8), (80, 4)):
    row = dict(B=B)
    for m in ('G1', 'G2', 'G4'):
        k = f'Muratpaşa_C2_B{B}_{m}_n{n}'
        if k in R: row[m] = R[k]['eval']['logistic']['mean']; row[m + '_mnl'] = R[k]['eval']['mnl']['mean']
    curve.append(row)
syn = pd.read_csv(root / 'tables' / 'E04_synth_by_regime.csv')
syn = syn[syn.method.isin(['G0', 'G1', 'G2', 'G3', 'G4', 'G5'])][['regime', 'method', 'gap_mean', 'exact_freq']].to_dict('records')
html = open('scripts/collab/e04_template.html', encoding='utf-8').read().replace('__DATA__', json.dumps(dict(cells=cells, layers=layers, umax=umax, curve=curve, syn=syn)))
Path(sys.argv[1]).write_text(html, encoding='utf-8'); print('ok', len(html) // 1024, 'KB')
