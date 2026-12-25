"""E03 Turkish HTML report: matched maps N4 (E01 greedy), N12, S12 (n=8, seed 31001) at B=40, unmet demand under the
decay-model development scenarios (cell mean over scenarios)."""
import json, glob, sys
from pathlib import Path
import numpy as np
from pyproj import Transformer
from e01_case import build_district_case
from e03_saa import eval_sets
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import simulate, site_capacity
from doa_opt.v2.params import FacilityParams
c = build_district_case(cache_dir='results/collaboration/E01/cache'); fp = FacilityParams()
R = {Path(p).stem: json.load(open(p)) for p in glob.glob('results/collaboration/E03/run_main/*.json') if 'tasks' not in p}
V = [('orig', 'N4 — orijinal (E01) açgözlü', R['Muratpaşa_B40_N4_seedNone_n1_perm0_days']),
     ('n12', 'N12 — nominal, 12 ay', R['Muratpaşa_B40_N12_seedNone_n1_perm0']),
     ('s12', 'S12 — 8 senaryo, 12 ay (SAA)', R['Muratpaşa_B40_S12_seed31001_n8_perm0'])]
dec = eval_sets()['dev_decay']
T = Transformer.from_crs('EPSG:32636', 'EPSG:4326', always_xy=True)
od = np.asarray(V[0][2]['design']).sum(1) > 0
layers = {}
for key, label, r in V:
    d = np.asarray(r['design']); n = d.sum(1); cap = site_capacity(d, fp)
    un = np.zeros(c.n_cells)
    for s in dec:
        D = c.demand(s['dp']); x = simulate(c, d, D, s['bp'], fp)
        un += ((D - x['served_cell']) * E.DAYS[None, :]).sum(1)
    un /= len(dec)
    layers[key] = dict(label=label, PA15=r['PA15'], mnl=r['eval']['dev_mnl']['mean'], decay=r['eval']['dev_decay']['mean'],
                       low=r['eval']['shift_low_demand']['mean'], unmet=un.round(0).tolist(),
                       sites=[dict(lat=float(c.sites.lat[j]), lon=float(c.sites.lon[j]), n=int(n[j]), cap=float(cap[j]),
                                   name=str(c.sites.name[j]) if c.sites.name[j] == c.sites.name[j] else '(adsız)', cls=str(c.sites.site_class[j]),
                                   new=bool(not od[j])) for j in np.nonzero(n > 0)[0]])
cells = []
h = c.res_m / 2
for x, y, p in zip(c.cells.x, c.cells.y, c.cells['pop']):
    xs, ys = T.transform([x - h, x + h, x + h, x - h], [y - h, y - h, y + h, y + h])
    cells.append(dict(p=[[ys[k], xs[k]] for k in range(4)], pop=float(p)))
umax = float(np.quantile(np.concatenate([l['unmet'] for l in layers.values()]), 0.99))
meaning = ('Üç plan da aynı bütçeyi (40 birim) ve hemen hemen aynı makine sayısını kullanıyor; fark makinelerin <b>nereye</b> konduğunda. '
           'Senaryo-duyarlı plan (sağda), talebin düşük olduğu ya da vatandaşların uzağa gitmek istemediği yıllarda da dolu kalacak noktaları seçiyor. '
           'Ancak dikkat: aynı yöntemi farklı senaryo örnekleriyle çalıştırınca seçilen noktalar <b>yine büyük ölçüde değişiyor</b> (ortak nokta oranı %3–7), '
           'sadece performans sabitleniyor. Yani belirsizliği eğitime katmak sonucu iyileştiriyor ve kararlı hale getiriyor, ama tek bir “doğru harita” üretmiyor. '
           'Ayrıca bu sonuçların hepsi varsayımsal parametrelerle yapılmış simülasyonlardır; gerçek DOA verisiyle doğrulanmamıştır.')
html = open('scripts/collab/e03_template.html', encoding='utf-8').read().replace('__DATA__', json.dumps(dict(cells=cells, layers=layers, budget=40, umax=umax, meaning=meaning)))
Path(sys.argv[1]).write_text(html, encoding='utf-8'); print('ok', len(html) // 1024, 'KB')
