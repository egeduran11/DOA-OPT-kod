"""Region adapters: the optimisation / evaluation engine is region-agnostic (V2.1).

Every engine module (v2.behaviour, v2.evaluate, v2.optimize, v21.*) consumes only a `Case`. Antalya is one adapter.
A new region is added by writing files in the standard schema below and calling `load_region(dir)`:

  region.json      {"name", "crs_metric", "years": [...], "description", "provenance": {...}}
  cells_<year>.parquet   columns: cell_id, x, y (metric CRS, m), lon, lat, pop, district, pt_stops_500m
  tourism_<year>.npy     float array (n_cells, 12): average overnight-guest population per month (zeros if none)
  sites.parquet    columns: site_id, x, y, lon, lat, district, site_class, max_machines, auto_eligible,
                   manual_eligible, n0_auto, n0_manual, verification_status
  pairs_<year>.npz arrays pc, ps (int), dnet, deuc (m; dnet = inf where no network path within the cutoff)
Validation (`validate`) checks shapes, indices, non-negativity and dnet >= deuc.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..v2.case import Case

CELL_COLS = ['cell_id', 'x', 'y', 'lon', 'lat', 'pop', 'district', 'pt_stops_500m']
SITE_COLS = ['site_id', 'x', 'y', 'lon', 'lat', 'district', 'site_class', 'max_machines', 'auto_eligible',
             'manual_eligible', 'n0_auto', 'n0_manual', 'verification_status']


def validate(case: Case):
    errs = []
    if len(case.pc) != len(case.ps) or len(case.pc) != len(case.dnet) or len(case.dnet) != len(case.deuc):
        errs.append('pair arrays differ in length')
    if len(case.pc) and (case.pc.min() < 0 or case.pc.max() >= case.n_cells):
        errs.append('pc out of range')
    if len(case.ps) and (case.ps.min() < 0 or case.ps.max() >= case.n_sites):
        errs.append('ps out of range')
    if case.T.shape != (case.n_cells, 12):
        errs.append('tourism array must be (n_cells, 12)')
    if (case.cells['pop'].values < 0).any() or (case.T < 0).any():
        errs.append('negative population')
    fin = np.isfinite(case.dnet)
    if (case.dnet[fin] + 1e-6 < case.deuc[fin]).any():
        errs.append('network distance shorter than straight-line distance')
    missing = [c for c in CELL_COLS if c not in case.cells.columns] + [c for c in SITE_COLS if c not in case.sites.columns]
    if missing:
        errs.append(f'missing columns {missing}')
    return errs


def export_region(cases: dict, out_dir, name, description='', provenance=None):
    """Write Case objects (one per year, same sites) in the standard schema."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    years = sorted(cases)
    any_case = cases[years[0]]
    s = any_case.sites.copy()
    for c in SITE_COLS:
        if c not in s.columns:
            s[c] = 'unknown' if c == 'verification_status' else (s.get('x', 0) * 0)
    s[SITE_COLS].to_parquet(out / 'sites.parquet', index=False)
    for y in years:
        c = cases[y]
        cells = c.cells.copy()
        for col in CELL_COLS:
            if col not in cells.columns:
                cells[col] = 0.0 if col in ('lon', 'lat', 'pt_stops_500m') else cells.index.astype(str)
        cells[CELL_COLS].to_parquet(out / f'cells_{y}.parquet', index=False)
        np.save(out / f'tourism_{y}.npy', c.T)
        np.savez_compressed(out / f'pairs_{y}.npz', pc=c.pc, ps=c.ps, dnet=c.dnet, deuc=c.deuc)
    (out / 'region.json').write_text(json.dumps(dict(name=name, years=years, description=description,
                                                     provenance=provenance or {}), indent=1, ensure_ascii=False))
    return out


def load_region(dir_, year=None):
    d = Path(dir_)
    meta = json.loads((d / 'region.json').read_text())
    year = year or meta['years'][0]
    cells = pd.read_parquet(d / f'cells_{year}.parquet')
    sites = pd.read_parquet(d / 'sites.parquet')
    z = np.load(d / f'pairs_{year}.npz')
    case = Case(res_m=0, year=year, districts=tuple(sorted(cells.district.unique())), cells=cells,
                T=np.load(d / f'tourism_{year}.npy'), sites=sites, ps=z['ps'], pc=z['pc'], dnet=z['dnet'], deuc=z['deuc'],
                info=dict(region=meta['name'], source_dir=str(d)))
    errs = validate(case)
    if errs:
        raise ValueError(f'invalid region data: {errs}')
    return case


def antalya(res_m=1000, year=2025, districts=None, incumbent='none'):
    """Antalya adapter (processed real data via v2.case.build_case)."""
    from ..v2.case import build_case
    return build_case(res_m, year, districts=districts, incumbent=incumbent)
