"""E02 standalone Turkish HTML report with interactive Leaflet maps (CDN: cdnjs). Reads E02 outputs; writes one file."""
import json, sys, glob
from pathlib import Path
import numpy as np
from pyproj import Transformer
from e01_case import build_district_case
from doa_opt.v2.behaviour import site_capacity
from doa_opt.v2.params import FacilityParams, BehaviourParams

root = Path('results/collaboration/E02')
c = build_district_case(cache_dir='results/collaboration/E01/cache'); fp = FacilityParams()
T = Transformer.from_crs('EPSG:32636', 'EPSG:4326', always_xy=True)
t15 = c.travel_minutes(BehaviourParams(mode='walk'))
m15 = t15 <= 15


def covered(d):
    o = np.asarray(d).sum(1) > 0
    cov = np.zeros(c.n_cells, bool)
    cov[c.pc[m15 & o[c.ps]]] = True
    return cov


def R(pat):
    return json.load(open(glob.glob(str(root / 'run_greedy' / pat))[0]))


B = int(sys.argv[2]) if len(sys.argv) > 2 else 40
ks = json.load(open(root / 'run_kstar_sample' / 'kstar_sample.json'))[str(B)]
variants = [
    ('orig', 'Orijinal açgözlü (E01)', R(f'kindorig_perm_B{B}_seed0.json')),
    ('reloc', 'Yer değiştirme araması (δ=0)', R(f'kindreloc_B{B}_delta0.json')),
    ('lexi', 'Leksikografik açgözlü (ε=0,005)', R(f'kindlexi_B{B}_eps0.005_secondarypa_max.json')),
]
ex = json.load(open(root / 'run_exact' / f'exact_B{B}.json')).get('max_delta0', json.load(open(root / 'run_exact' / f'exact_B{B}.json')).get('max_delta0.0'))[-1]
if ex.get('attains'):
    import e02_run
    from e02_greedy import Trainer
    dq = np.array(ex['design'])
    variants.append(('qstar', 'Q* (sertifikalı en yüksek toplama) içinde en yüksek erişim — kesin MILP',
                     dict(design=ex['design'], PA15=ex['PA_eval'], Q_train=ex['Q'], eval=e02_run.ev(c, dq, fp, B))))
else:
    best = ks['best']
    variants.append(('qstar', 'Q* planları: rastgele örneklenen en erişilebilir (kesin değil)',
                     dict(design=best['design'], PA15=best['PA15'], Q_train=ks['K'] * 120, eval=best.get('eval', {}))))
orig_cov = covered(variants[0][2]['design'])
pop = c.cells['pop'].values
layers = {}
for key, label, r in variants:
    d = np.asarray(r['design']); n = d.sum(1); cap = site_capacity(d, fp)
    od = np.asarray(variants[0][2]['design']).sum(1) > 0
    sites = [dict(lat=float(c.sites.lat[j]), lon=float(c.sites.lon[j]), n=int(n[j]), cap=float(cap[j]),
                  name=str(c.sites.name[j]) if c.sites.name[j] == c.sites.name[j] else '(adsız)', cls=str(c.sites.site_class[j]),
                  new=bool(not od[j])) for j in np.nonzero(n > 0)[0]]
    cov = covered(d)
    gain = cov & ~orig_cov
    layers[key] = dict(label=label, sites=sites, PA15=float(r['PA15']),
                       Q=r.get('Q_train'), served_formal=r.get('eval', {}).get('formal', {}).get('served'),
                       served_fresh=r.get('eval', {}).get('fresh', {}).get('served'),
                       gain_pop=float(pop[gain].sum()), lost_pop=float(pop[orig_cov & ~cov].sum()),
                       gain_cells=np.nonzero(gain)[0].tolist(), cov_cells=np.nonzero(cov)[0].tolist())
cells = []
h = c.res_m / 2
for i, (x, y) in enumerate(zip(c.cells.x, c.cells.y)):
    xs, ys = T.transform([x - h, x + h, x + h, x - h], [y - h, y - h, y + h, y + h])
    cells.append(dict(p=[[ys[k], xs[k]] for k in range(4)], pop=float(pop[i])))
data = dict(cells=cells, layers=layers, budget=B)
html = open('scripts/collab/e02_template.html', encoding='utf-8').read().replace('__DATA__', json.dumps(data))
Path(sys.argv[1]).write_text(html, encoding='utf-8')
print('written', sys.argv[1], len(html) // 1024, 'KB')
