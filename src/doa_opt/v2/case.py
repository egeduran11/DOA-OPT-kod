"""Assemble an optimization/evaluation case for Antalya (whole province or selected districts).

A Case holds demand cells, monthly tourism, candidate + existing sites, incumbent machines and the
sparse cell-site distance matrix (network and Euclidean), all from processed real data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import process as P
from .params import DemandParams, BehaviourParams, FacilityParams, PolicyParams, TYPES
from .paths import PROCESSED, CACHE

DIRECTORY_BRANDS = ('a101', 'bim', 'bi̇m', 'tahtakale', 'carrefoursa', 'migros')


@dataclass
class Case:
    res_m: int
    year: int
    districts: tuple
    cells: pd.DataFrame
    T: np.ndarray                  # (n_cells, 12) estimated overnight-guest population
    sites: pd.DataFrame
    ps: np.ndarray                 # pair -> site index
    pc: np.ndarray                 # pair -> cell index
    dnet: np.ndarray               # network distance (m), inf if no network path within cutoff
    deuc: np.ndarray               # Euclidean distance (m)
    info: dict = field(default_factory=dict)

    @property
    def n_cells(self):
        return len(self.cells)

    @property
    def n_sites(self):
        return len(self.sites)

    def incumbent(self):
        """(n_sites, 2) machine counts of the starting network."""
        return self.sites[['n0_auto', 'n0_manual']].values.astype(int)

    def demand(self, dp: DemandParams, months=range(12)):
        """(n_cells, len(months)) potential deposit-eligible containers per day (monthly average)."""
        P_ = self.cells['pop'].values[:, None]
        T = self.T[:, list(months)] * (dp.tourism_scale if dp.tourism else 0.0)
        return dp.alpha * P_ + dp.alpha * dp.beta_rel * T

    def travel_minutes(self, bp: BehaviourParams, euclid=False):
        d = self.deuc if euclid else self.dnet
        walk = d / (bp.walk_kmh * 1000 / 60)
        if bp.mode == 'walk':
            t = walk
        else:
            t = np.minimum(walk, bp.vehicle_overhead_min + d / (bp.vehicle_kmh * 1000 / 60))
        return np.where(d <= bp.max_km * 1000, t, np.inf)


def _pairs(res_m, year, max_m=10000.0):
    cp = CACHE / f'pairs_{res_m}m_{year}_{int(max_m)}.npz'
    sites = all_sites()
    cells = P.load_grid(res_m, year)
    if cp.exists():
        z = np.load(cp)
        if int(z['n_sites']) == len(sites) and int(z['n_cells']) == len(cells):
            return z['ps'], z['pc'], z['dnet'], z['deuc']
    pts = sites[['x', 'y']].values
    org = cells[['x', 'y']].values
    r2, c2, v2 = P.euclid_distances(pts, org, max_m)
    r, c, v = P.network_distances(pts, org, max_m=max_m)
    net = pd.DataFrame(dict(s=r, c=c, d=v))
    euc = pd.DataFrame(dict(s=r2, c=c2, e=v2))
    m = euc.merge(net, on=['s', 'c'], how='left')     # every network pair is within Euclidean cutoff
    m['d'] = m['d'].fillna(np.inf)
    m = m.sort_values(['s', 'c']).reset_index(drop=True)
    np.savez_compressed(cp, ps=m.s.values.astype(np.int32), pc=m.c.values.astype(np.int32), dnet=m.d.values,
                        deuc=m.e.values, n_sites=len(sites), n_cells=len(cells))
    return m.s.values.astype(np.int32), m.c.values.astype(np.int32), m.d.values, m.e.values


def all_sites():
    """Candidate sites + OSM-mapped existing return machines (as separate sites)."""
    c = pd.read_parquet(PROCESSED / 'candidates.parquet').copy()
    c['source'] = 'candidate_osm_unverified'
    c['verification_status'] = 'unverified'
    e = pd.read_parquet(PROCESSED / 'existing_facilities.parquet').copy()
    e = e.rename(columns={'facility_id': 'site_id'})
    e['site_class'] = 'existing_return_point'
    e['max_machines'] = 4
    e['auto_eligible'] = True
    e['manual_eligible'] = True
    e['eligibility_status'] = 'existing (OSM-mapped)'
    e['source'] = 'existing_osm'
    e['merged_features'] = 0
    cols = ['site_id', 'x', 'y', 'lon', 'lat', 'district', 'site_class', 'name', 'brand', 'max_machines', 'auto_eligible',
            'manual_eligible', 'eligibility_status', 'source', 'verification_status', 'osm_type', 'osm_id']
    s = pd.concat([c[cols], e[cols]], ignore_index=True)
    return s


def _assumed_incumbents(sites, cells, ps, pc, deuc):
    """ASSUMED incumbent scenario: doanerede.com district point counts (Aug 2026 snapshot, attributed
    quotation of a secondary source) placed at chain supermarkets of the listed brands with the largest
    resident population within 1 km. Locations are NOT observed."""
    snap = json.loads((PROCESSED / 'facilities' / 'directory_snapshot.json').read_text(encoding='utf-8'))
    counts = snap['doanerede']['parsed']['points_by_district']
    pop1k = np.zeros(len(sites))
    m = deuc <= 1000
    np.add.at(pop1k, ps[m], cells['pop'].values[pc[m]])
    txt = (sites['brand'].fillna('') + ' ' + sites['name'].fillna('')).str.lower()
    is_brand = txt.map(lambda t: any(b in t for b in DIRECTORY_BRANDS))
    n0 = np.zeros(len(sites), int)
    placed = {}
    for d, n in counts.items():
        cand = np.nonzero((sites.district.values == d) & sites.site_class.isin(['supermarket', 'shopping_centre']).values & is_brand.values)[0]
        if len(cand) < n:
            extra = np.nonzero((sites.district.values == d) & sites.site_class.isin(['supermarket', 'shopping_centre']).values & ~is_brand.values)[0]
            cand = np.r_[cand, extra]
        cand = cand[np.argsort(-pop1k[cand], kind='stable')][:n]
        n0[cand] = 1
        placed[d] = dict(requested=n, placed=int(len(cand)))
    return n0, placed


def build_case(res_m=1000, year=2025, districts=None, incumbent='osm', site_classes=None, min_catchment_pop=0.0):
    """districts: iterable of district names or None for the whole province.
    Candidate screening (visible in case.info): optional site-class filter and minimum resident population
    within 1 km (Euclidean)."""
    cells = P.load_grid(res_m, year).copy()
    T, tflags = P.tourism_cells(cells, res_m, 2025)
    sites = all_sites()
    ps, pc, dnet, deuc = _pairs(res_m, year)
    n, d = P.pt_access(cells)
    cells['pt_stops_500m'] = n
    cells['pt_nearest_m'] = d
    sites['n0_auto'] = 0
    sites['n0_manual'] = 0
    placed = None
    if incumbent in ('osm', 'assumed_directory'):
        sites.loc[sites.source == 'existing_osm', 'n0_auto'] = 1
    if incumbent == 'assumed_directory':
        n0, placed = _assumed_incumbents(sites, cells, ps, pc, deuc)
        sites.loc[n0 > 0, 'n0_auto'] = 1
        sites.loc[n0 > 0, 'source'] = sites.loc[n0 > 0, 'source'] + '+assumed_incumbent'
    info = dict(res_m=res_m, year=year, incumbent=incumbent, tourism_allocation=tflags, assumed_incumbent_placement=placed,
                cells_total_province=len(cells), sites_total_province=len(sites))
    # ---- regional subset
    keep_c = np.ones(len(cells), bool)
    keep_s = np.ones(len(sites), bool)
    if districts:
        districts = tuple(sorted(districts))
        keep_c = cells.district.isin(districts).values
        keep_s = sites.district.isin(districts).values
    else:
        districts = ()
    # ---- candidate screening (incumbent sites are never screened out)
    screened = {}
    if site_classes:
        m = sites.site_class.isin(site_classes).values | (sites.n0_auto + sites.n0_manual > 0).values | (sites.source == 'existing_osm').values
        screened['site_class_filter'] = int((keep_s & ~m).sum())
        keep_s &= m
    if min_catchment_pop > 0:
        pop1k = np.zeros(len(sites))
        mm = deuc <= 1000
        np.add.at(pop1k, ps[mm], cells['pop'].values[pc[mm]])
        m = (pop1k >= min_catchment_pop) | (sites.n0_auto + sites.n0_manual > 0).values
        screened['min_catchment_pop'] = int((keep_s & ~m).sum())
        keep_s &= m
    cidx = -np.ones(len(cells), np.int64)
    cidx[keep_c] = np.arange(keep_c.sum())
    sidx = -np.ones(len(sites), np.int64)
    sidx[keep_s] = np.arange(keep_s.sum())
    pm = keep_c[pc] & keep_s[ps]
    info.update(districts=list(districts) or 'all 19', cells=int(keep_c.sum()), sites=int(keep_s.sum()), pairs=int(pm.sum()),
                screening=screened, population=float(cells['pop'].values[keep_c].sum()))
    return Case(res_m=res_m, year=year, districts=districts, cells=cells[keep_c].reset_index(drop=True), T=T[keep_c],
                sites=sites[keep_s].reset_index(drop=True), ps=sidx[ps[pm]].astype(np.int32), pc=cidx[pc[pm]].astype(np.int32),
                dnet=dnet[pm], deuc=deuc[pm], info=info)
