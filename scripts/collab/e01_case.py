"""E01 helper: single-district case at an arbitrary grid resolution, built ONLY from existing processed data
(data/processed/grids/pop_<res>m_2025.parquet, walk_graph.npz, candidates/pois). Same construction as
doa_opt.v2.case.build_case (network + Euclidean pairs within 10 km, tourism allocation, PT proximity), but the
network distances are computed for the district's own sites and cells only (no province-wide cache).
Boundary convention (identical to build_case with districts=...): cells and sites outside the district are dropped.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from doa_opt.v2 import process as P
from doa_opt.v2.case import Case, all_sites

def build_district_case(district='Muratpaşa', res_m=500, year=2025, max_m=10000.0, cache_dir=None):
    grid = P.load_grid(res_m, year).copy()
    T, tflags = P.tourism_cells(grid, res_m, 2025)
    keep_c = (grid.district == district).values
    cells = grid[keep_c].reset_index(drop=True)
    T = T[keep_c]
    sites = all_sites()
    sites = sites[sites.district == district].reset_index(drop=True)
    sites['n0_auto'] = 0
    sites['n0_manual'] = 0
    cp = Path(cache_dir) / f'pairs_{district}_{res_m}m_{year}.npz' if cache_dir else None
    if cp is not None and cp.exists():
        z = np.load(cp)
        ps, pc, dnet, deuc = z['ps'], z['pc'], z['dnet'], z['deuc']
    else:
        pts, org = sites[['x', 'y']].values, cells[['x', 'y']].values
        r2, c2, v2 = P.euclid_distances(pts, org, max_m)
        r, c, v = P.network_distances(pts, org, max_m=max_m)
        euc = pd.DataFrame(dict(s=r2, c=c2, e=v2))
        net = pd.DataFrame(dict(s=r, c=c, d=v))
        m = euc.merge(net, on=['s', 'c'], how='left')
        m['d'] = m['d'].fillna(np.inf)
        m = m.sort_values(['s', 'c']).reset_index(drop=True)
        ps, pc, dnet, deuc = m.s.values.astype(np.int32), m.c.values.astype(np.int32), m.d.values, m.e.values
        if cp is not None:
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cp, ps=ps, pc=pc, dnet=dnet, deuc=deuc)
    n, d = P.pt_access(cells)
    cells['pt_stops_500m'] = n
    cells['pt_nearest_m'] = d
    info = dict(res_m=res_m, year=year, incumbent='none', districts=[district], cells=len(cells), sites=len(sites),
                pairs=int(len(ps)), population=float(cells['pop'].sum()), tourism_allocation=tflags.get(district),
                builder='scripts/collab/e01_case.py')
    return Case(res_m=res_m, year=year, districts=(district,), cells=cells, T=T, sites=sites, ps=ps, pc=pc,
                dnet=dnet, deuc=deuc, info=info)

if __name__ == '__main__':
    import time; t = time.time()
    c = build_district_case(cache_dir=sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(c.info, ensure_ascii=False), time.time() - t)
    print('finite network share', np.isfinite(c.dnet).mean())
