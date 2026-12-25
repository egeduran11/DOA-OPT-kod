"""Controlled SYNTHETIC instances for mathematical experiments (concentration vs dispersion).

Geometry: one dense urban core plus n_villages dispersed villages; network distance = Euclidean x detour
(proxy, labelled synthetic). Uses the same Case / simulate / evaluate code as the real Antalya data.
Nothing here is Antalya data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .case import Case


def synthetic_case(seed=0, urban_pop=200_000, rural_pop=60_000, n_villages=12, urban_radius_km=4.0, region_km=60.0,
                   cell_km=1.0, detour=1.3, max_km=10.0, urban_sites=40, village_sites=1, incumbent_urban=4,
                   site_limit_urban=4, site_limit_rural=2):
    rng = np.random.default_rng(seed)
    rows = []
    # urban core cells: Gaussian density
    g = np.arange(-urban_radius_km, urban_radius_km + 1e-9, cell_km)
    for x in g:
        for y in g:
            r = np.hypot(x, y)
            if r <= urban_radius_km:
                rows.append(dict(x=(region_km / 2 + x) * 1000, y=(region_km / 2 + y) * 1000, w=np.exp(-r ** 2 / 4.0),
                                 district='urban'))
    uw = np.array([r['w'] for r in rows])
    for r, p in zip(rows, urban_pop * uw / uw.sum()):
        r['pop'] = p
    vx = rng.uniform(0.05, 0.95, n_villages) * region_km * 1000
    vy = rng.uniform(0.05, 0.95, n_villages) * region_km * 1000
    vp = rng.dirichlet(np.ones(n_villages)) * rural_pop
    for i in range(n_villages):
        for dx, dy, share in ((0, 0, 0.6), (cell_km * 1000, 0, 0.2), (0, cell_km * 1000, 0.2)):
            rows.append(dict(x=vx[i] + dx, y=vy[i] + dy, pop=vp[i] * share, district=f'rural_{i:02d}'))
    cells = pd.DataFrame(rows).drop(columns='w', errors='ignore')
    cells['pt_stops_500m'] = 0
    cells['cell_id'] = [f'syn{i}' for i in range(len(cells))]
    sites = []
    uc = cells[cells.district == 'urban']
    pick = rng.choice(len(uc), size=min(urban_sites, len(uc)), replace=False)
    for k, i in enumerate(pick):
        sites.append(dict(x=uc.x.values[i] + rng.uniform(-200, 200), y=uc.y.values[i] + rng.uniform(-200, 200), district='urban',
                          max_machines=site_limit_urban))
    for i in range(n_villages):
        for _ in range(village_sites):
            sites.append(dict(x=vx[i] + rng.uniform(-150, 150), y=vy[i] + rng.uniform(-150, 150), district=f'rural_{i:02d}',
                              max_machines=site_limit_rural))
    sites = pd.DataFrame(sites)
    sites['site_id'] = [f's{i:03d}' for i in range(len(sites))]
    sites['site_class'] = 'synthetic'
    sites['auto_eligible'] = True
    sites['manual_eligible'] = True
    sites['n0_auto'] = 0
    sites['n0_manual'] = 0
    sites.loc[:incumbent_urban - 1, 'n0_auto'] = 1
    sites['source'] = 'synthetic'
    P = sites[['x', 'y']].values
    C = cells[['x', 'y']].values
    dx = P[:, None, 0] - C[None, :, 0]
    dy = P[:, None, 1] - C[None, :, 1]
    de = np.hypot(dx, dy)
    ps, pc = np.nonzero(de <= max_km * 1000)
    deuc = de[ps, pc]
    return Case(res_m=int(cell_km * 1000), year=0, districts=('synthetic',), cells=cells, T=np.zeros((len(cells), 12)),
                sites=sites, ps=ps.astype(np.int32), pc=pc.astype(np.int32), dnet=deuc * detour, deuc=deuc,
                info=dict(synthetic=True, seed=seed, urban_pop=urban_pop, rural_pop=rural_pop, n_villages=n_villages, detour=detour))


def concentration_profile(case, design):
    """Split NEW machines into capacity concentration (added at a site that is open anyway: incumbent or
    beyond the first machine of a new site) vs geographic expansion (first machine at a new site), and the
    share placed in low-density areas (synthetic: rural districts; Antalya: site cell < 300 residents/km2)."""
    d = np.asarray(design)
    n0 = case.incumbent()
    added = (d - n0).clip(min=0).sum(axis=1)
    new_site = (n0.sum(axis=1) == 0) & (d.sum(axis=1) > 0)
    expansion = int(new_site.sum())
    concentration = int(added.sum() - expansion)
    if 'rural' in ''.join(case.cells.district.astype(str).unique()):
        low = case.sites.district.str.startswith('rural').values
    else:
        # density of the cell nearest to each site
        from scipy.spatial import cKDTree
        tr = cKDTree(case.cells[['x', 'y']].values)
        _, i = tr.query(case.sites[['x', 'y']].values)
        dens = case.cells['pop'].values[i] / (case.res_m / 1000) ** 2
        low = dens < 300
    tot = max(int(added.sum()), 1)
    return dict(new_machines=int(added.sum()), expansion_machines=expansion, concentration_machines=concentration,
                concentration_share=concentration / tot, low_density_share=float(added[low].sum() / tot))
