"""Processing: province land geometry, population grids, POIs/candidates, tourism allocation, walk graph,
network distance matrices. All outputs in data/processed/. Every function is deterministic.
"""
from __future__ import annotations

import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import Point

from .paths import PROCESSED, RAW, CRS_GEO, CRS_M

TO_M = Transformer.from_crs(CRS_GEO, CRS_M, always_xy=True)
TO_GEO = Transformer.from_crs(CRS_M, CRS_GEO, always_xy=True)


# ------------------------------------------------------------------------------------------ boundaries
def districts():
    d = gpd.read_file(PROCESSED / 'boundaries.gpkg', layer='districts')
    return d[['district', 'osm_id', 'geometry']].sort_values('district').reset_index(drop=True)


def province_land():
    """Land province = union of the 19 district polygons (the OSM province relation polygon also covers
    territorial sea: 29,068 km2 vs 20,514 km2 for the district union)."""
    d = districts()
    return gpd.GeoDataFrame({'name': ['Antalya (land, union of districts)']}, geometry=[d.union_all()], crs=d.crs)


# ------------------------------------------------------------------------------------------ population
def clip_worldpop(years=(2025, 2027, 2030)):
    from .ingest.sources import worldpop_clip
    return worldpop_clip(province_land(), years)


def population_grid(res_m=1000, year=2025):
    """Aggregate 100 m WorldPop pixels (already clipped to land Antalya) to res_m cells in UTM 36N.

    Each pixel is assigned whole to the cell and district containing its CENTRE (no pixel splitting),
    so totals are conserved exactly; the spatial error is <= half a pixel (~50 m)."""
    import rasterio
    from rasterio import features
    path = PROCESSED / 'worldpop' / f'antalya_pop_{year}_100m.tif'
    with rasterio.open(path) as src:
        a = src.read(1).astype('float64')
        tr = src.transform
        nod = src.nodata
        dd = districts()
        shapes = [(g, i + 1) for i, g in enumerate(dd.to_crs(src.crs).geometry)]
        dmask = features.rasterize(shapes, out_shape=a.shape, transform=tr, fill=0, dtype='int32')
    valid = np.isfinite(a) & (a > 0)
    if nod is not None:
        valid &= a != nod
    rr, cc = np.nonzero(valid)
    pop = a[rr, cc]
    lon = tr.c + (cc + 0.5) * tr.a
    lat = tr.f + (rr + 0.5) * tr.e
    x, y = TO_M.transform(lon, lat)
    did = dmask[rr, cc]
    total_raster = float(pop.sum())
    outside = did == 0
    gx = np.floor(x / res_m).astype(np.int64)
    gy = np.floor(y / res_m).astype(np.int64)
    df = pd.DataFrame(dict(gx=gx, gy=gy, pop=pop, wx=pop * x, wy=pop * y, did=did))
    # district of a cell = district holding most of its population
    dpop = df.groupby(['gx', 'gy', 'did'], as_index=False)['pop'].sum()
    dmaj = dpop.sort_values('pop', ascending=False).drop_duplicates(['gx', 'gy'])[['gx', 'gy', 'did']]
    g = df.groupby(['gx', 'gy'], as_index=False).agg(pop=('pop', 'sum'), wx=('wx', 'sum'), wy=('wy', 'sum'),
                                                     n_pixels=('pop', 'size'))
    g = g.merge(dmaj, on=['gx', 'gy'], how='left')
    g['x'] = g.wx / g['pop']
    g['y'] = g.wy / g['pop']
    g['lon'], g['lat'] = TO_GEO.transform(g.x.values, g.y.values)
    names = ['(outside districts)'] + list(dd.district)
    g['district'] = [names[i] for i in g.did]
    g['cell_id'] = [f'{res_m}_{a}_{b}' for a, b in zip(g.gx, g.gy)]
    g = g.drop(columns=['wx', 'wy', 'did']).sort_values(['gx', 'gy']).reset_index(drop=True)
    qa = dict(year=year, res_m=res_m, raster_total=total_raster, grid_total=float(g['pop'].sum()),
              abs_diff=abs(total_raster - float(g['pop'].sum())), pixels=int(valid.sum()),
              pixels_outside_district_polygons=int(outside.sum()), pop_outside_districts=float(pop[outside].sum()),
              cells=len(g), product='WorldPop R2025A constrained 100 m')
    out = PROCESSED / 'grids'
    out.mkdir(exist_ok=True)
    g.to_parquet(out / f'pop_{res_m}m_{year}.parquet')
    (out / f'pop_{res_m}m_{year}_qa.json').write_text(json.dumps(qa, indent=2))
    return g, qa


def load_grid(res_m=1000, year=2025):
    p = PROCESSED / 'grids' / f'pop_{res_m}m_{year}.parquet'
    if not p.exists():
        population_grid(res_m, year)
    return pd.read_parquet(p)


# ------------------------------------------------------------------------------------------ POIs
CANDIDATE_CATEGORIES = {
    # category: (site class, max machines per site [ASSUMED], auto eligible [ASSUMED], manual eligible [ASSUMED])
    'shopping_centre': ('shopping_centre', 4, True, True),
    'supermarket': ('supermarket', 2, True, True),
    'marketplace': ('marketplace', 2, False, True),
    'public_facility': ('public_facility', 2, True, True),
    'bus_station': ('transit_hub', 2, True, True),
    'transit_hub': ('transit_hub', 2, True, True),
    'grocery': ('grocery', 1, False, True),
}
CLASS_PRIORITY = ['shopping_centre', 'supermarket', 'transit_hub', 'public_facility', 'marketplace', 'grocery']


def _norm(s):
    if not isinstance(s, str):
        return ''
    return s.strip().lower().replace('ı', 'i').replace('İ', 'i')


def pois(buffer_m=150):
    """Clip raw OSM POIs to land Antalya (+ small coastal buffer), assign district, deduplicate
    node/area duplicates of the same feature (same category, same normalised name or brand, <= 50 m)."""
    raw = pd.read_parquet(RAW / 'osm' / 'derived' / 'antalya_pois_raw.parquet')
    g = gpd.GeoDataFrame(raw, geometry=gpd.points_from_xy(raw.lon, raw.lat), crs=CRS_GEO).to_crs(CRS_M)
    land = province_land().to_crs(CRS_M)
    keep = g.within(land.geometry.iloc[0].buffer(buffer_m))
    g = g[keep].copy()
    d = districts().to_crs(CRS_M)
    g = gpd.sjoin_nearest(g, d[['district', 'geometry']], how='left', max_distance=buffer_m + 1).drop(columns='index_right')
    g = g[~g.index.duplicated()]
    tags = g.tags.map(json.loads)
    g['name'] = tags.map(lambda t: t.get('name'))
    g['brand'] = tags.map(lambda t: t.get('brand'))
    g['x'] = g.geometry.x
    g['y'] = g.geometry.y
    rows = []
    n_before = len(g)
    g = g.reset_index(drop=True)
    g['primary'] = g.categories.str.split(';').str[0]
    drop = np.zeros(len(g), bool)
    for cat, sub in g.groupby('primary'):
        idx = sub.index.values
        tree = cKDTree(sub[['x', 'y']].values)
        for a, b in sorted(tree.query_pairs(50.0)):
            ia, ib = idx[a], idx[b]
            if drop[ia] or drop[ib]:
                continue
            ka = _norm(g.at[ia, 'name']) or _norm(g.at[ia, 'brand'])
            kb = _norm(g.at[ib, 'name']) or _norm(g.at[ib, 'brand'])
            if ka == kb:   # same (possibly empty) name -> same feature mapped twice (node + area)
                # keep the area representation if any, else the lower id
                keep_a = g.at[ia, 'osm_type'] != 'node' or g.at[ib, 'osm_type'] == 'node'
                drop[ib if keep_a else ia] = True
    g['duplicate_of_nearby'] = drop
    out = g[~drop].drop(columns=['geometry']).copy()
    out.to_parquet(PROCESSED / 'pois.parquet')
    qa = dict(raw_in_bbox=len(raw), within_land_buffer=n_before, duplicates_removed=int(drop.sum()), final=len(out),
              by_category=out.primary.value_counts().to_dict())
    (PROCESSED / 'pois_qa.json').write_text(json.dumps(qa, indent=2, ensure_ascii=False))
    return out, qa


def candidates(merge_m=30.0):
    """Candidate installation sites = OSM features of the categories above. These are MAPPED LOCATIONS,
    not confirmed eligible sites (eligibility_status = 'unverified_osm_mapped'). Features of any candidate
    class within merge_m of each other are merged into one site (highest-priority class kept)."""
    p = pd.read_parquet(PROCESSED / 'pois.parquet')
    rows = []
    for _, r in p.iterrows():
        cats = r.categories.split(';')
        cls = [CANDIDATE_CATEGORIES[c][0] for c in cats if c in CANDIDATE_CATEGORIES]
        if not cls:
            continue
        if 'public_facility' in cats:
            am = json.loads(r.tags).get('amenity')
            if am not in ('townhall', 'university', 'college', 'hospital', 'community_centre'):
                continue
        best = min(cls, key=CLASS_PRIORITY.index)
        rows.append(dict(osm_type=r.osm_type, osm_id=r.osm_id, x=r.x, y=r.y, lon=r.lon, lat=r.lat, district=r.district,
                         site_class=best, name=r['name'], brand=r.brand))
    c = pd.DataFrame(rows)
    c['prio'] = c.site_class.map(CLASS_PRIORITY.index)
    c = c.sort_values(['prio', 'osm_id']).reset_index(drop=True)
    tree = cKDTree(c[['x', 'y']].values)
    taken = np.zeros(len(c), bool)
    keep = []
    merged = []
    for i in range(len(c)):
        if taken[i]:
            continue
        nb = [j for j in tree.query_ball_point(c.loc[i, ['x', 'y']].values, merge_m) if not taken[j]]
        for j in nb:
            taken[j] = True
        keep.append(i)
        merged.append(len(nb) - 1)
    c = c.loc[keep].copy()
    c['merged_features'] = merged
    spec = {v[0]: v for v in CANDIDATE_CATEGORIES.values()}
    c['max_machines'] = c.site_class.map(lambda s: spec[s][1])
    c['auto_eligible'] = c.site_class.map(lambda s: spec[s][2])
    c['manual_eligible'] = c.site_class.map(lambda s: spec[s][3])
    c['eligibility_status'] = 'unverified_osm_mapped'
    c['site_id'] = [f'c{i:05d}' for i in range(len(c))]
    c = c.drop(columns='prio').reset_index(drop=True)
    c.to_parquet(PROCESSED / 'candidates.parquet')
    return c


def existing_facilities():
    """Existing return points that can be located lawfully: OSM-mapped reverse vending machines
    (verification_status 'secondary_source_reported (OSM)'). Official DOA coordinates: not obtained."""
    p = pd.read_parquet(PROCESSED / 'pois.parquet')
    e = p[p.categories.str.contains('osm_return_machine')].copy()
    e['facility_id'] = [f'e{i:04d}' for i in range(len(e))]
    e['type'] = 'auto'
    e['machines'] = 1
    e['verification_status'] = 'secondary_source_reported (OSM)'
    e = e[['facility_id', 'osm_type', 'osm_id', 'x', 'y', 'lon', 'lat', 'district', 'name', 'brand', 'type', 'machines',
           'verification_status', 'tags']].reset_index(drop=True)
    e.to_parquet(PROCESSED / 'existing_facilities.parquet')
    return e


# ------------------------------------------------------------------------------------------ tourism
def tourism_points():
    """Accommodation POIs with a weight for spatial allocation of district tourist population:
    beds tag if present, else 2 x rooms, else a class default (ASSUMED: hotel/resort 100, apartment 20,
    guest_house/hostel/motel 30, camp_site/chalet 20)."""
    p = pd.read_parquet(PROCESSED / 'pois.parquet')
    a = p[p.categories.str.contains('accommodation')].copy()
    t = a.tags.map(json.loads)

    def num(v):
        try:
            return float(str(v).split(';')[0].replace(',', '.'))
        except (TypeError, ValueError):
            return np.nan
    beds = t.map(lambda d: num(d.get('beds')))
    rooms = t.map(lambda d: num(d.get('rooms')))
    kind = t.map(lambda d: d.get('tourism') or d.get('leisure'))
    default = kind.map({'hotel': 100, 'resort': 100, 'apartment': 20, 'guest_house': 30, 'hostel': 30, 'motel': 30,
                        'camp_site': 20, 'chalet': 20}).fillna(30)
    w = beds.where(beds > 0, 2 * rooms.where(rooms > 0)).fillna(default)
    a['weight'] = w.values
    a['weight_source'] = np.where(beds > 0, 'beds_tag', np.where(rooms > 0, 'rooms_tag', 'class_default_assumed'))
    a['kind'] = kind.values
    return a[['osm_type', 'osm_id', 'x', 'y', 'lon', 'lat', 'district', 'kind', 'weight', 'weight_source']]


def tourism_cells(grid, res_m, year=2025):
    """(n_cells, 12) estimated average overnight-guest population per cell and month.
    District-month estimates (KTB 2025 observed annual district nights x observed province monthly profile)
    are distributed over the district's accommodation POIs by weight, then to the cell containing the POI.
    If a district has nights but no accommodation POI, it is spread proportional to residents (flagged)."""
    est = pd.read_csv(PROCESSED / 'tourism' / 'antalya_district_month_overnight_population_2025_estimated.csv')
    acc = tourism_points()
    key = {(a, b): i for i, (a, b) in enumerate(zip(grid.gx, grid.gy))}
    T = np.zeros((len(grid), 12))
    flags = {}
    ax = np.floor(acc.x / res_m).astype(int)
    ay = np.floor(acc.y / res_m).astype(int)
    acc = acc.assign(cell=[key.get((a, b), -1) for a, b in zip(ax, ay)])
    # accommodation outside populated cells -> nearest populated cell
    miss = acc.cell < 0
    if miss.any():
        tree = cKDTree(grid[['x', 'y']].values)
        acc.loc[miss, 'cell'] = tree.query(acc.loc[miss, ['x', 'y']].values)[1]
    for dname, sub in est.groupby('district'):
        a = acc[acc.district == dname]
        monthly = sub.sort_values('month').est_avg_overnight_population.values
        if len(a) and a.weight.sum() > 0:
            share = a.groupby('cell').weight.sum()
            share = share / share.sum()
            for cell, s in share.items():
                T[int(cell)] += s * monthly
            flags[dname] = f'{len(a)} accommodation POIs'
        else:
            m = (grid.district == dname).values
            if m.any():
                T[m] += np.outer(grid['pop'].values[m] / grid['pop'].values[m].sum(), monthly)
            flags[dname] = 'no accommodation POI -> spread by residents (fallback)'
    return T, flags


# ------------------------------------------------------------------------------------------ walk graph
def walk_graph(buffer_m=3000):
    """Undirected walking graph from OSM ways (UTM 36N metres). Saved as npz: node x,y and CSR adjacency."""
    w = pd.read_parquet(RAW / 'osm' / 'derived' / 'antalya_walk_ways.parquet')
    land = province_land().to_crs(CRS_M).geometry.iloc[0].buffer(buffer_m)
    ids = np.concatenate(w.node_ids.values)
    lons = np.concatenate(w.lons.values)
    lats = np.concatenate(w.lats.values)
    uniq, inv = np.unique(ids, return_inverse=True)
    x = np.zeros(len(uniq))
    y = np.zeros(len(uniq))
    xx, yy = TO_M.transform(lons, lats)
    x[inv] = xx
    y[inv] = yy
    lens = w.node_ids.map(len).values
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    u = []
    v = []
    for s, L in zip(starts, lens):
        u.append(inv[s:s + L - 1])
        v.append(inv[s + 1:s + L])
    u = np.concatenate(u)
    v = np.concatenate(v)
    # keep edges with an endpoint inside the buffered land polygon (vectorised via shapely)
    import shapely
    inside_node = shapely.contains_xy(land, x, y)
    keep = inside_node[u] | inside_node[v]
    u, v = u[keep], v[keep]
    dist = np.hypot(x[u] - x[v], y[u] - y[v])
    used = np.unique(np.concatenate([u, v]))
    remap = -np.ones(len(uniq), np.int64)
    remap[used] = np.arange(len(used))
    u, v = remap[u], remap[v]
    x, y = x[used], y[used]
    n = len(used)
    A = sparse.coo_matrix((np.r_[dist, dist], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    A.sum_duplicates()
    # sum_duplicates adds parallel edges; replace by min length
    A2 = sparse.coo_matrix((np.r_[dist, dist], (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    dfm = pd.DataFrame(dict(r=A2.row, c=A2.col, d=A2.data)).groupby(['r', 'c'], as_index=False).d.min()
    A = sparse.csr_matrix((dfm.d.values, (dfm.r.values, dfm.c.values)), shape=(n, n))
    from scipy.sparse.csgraph import connected_components
    ncomp, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    np.savez_compressed(PROCESSED / 'walk_graph.npz', x=x, y=y, data=A.data, indices=A.indices, indptr=A.indptr,
                        comp=lab, comp_size=sizes[lab])
    qa = dict(ways=len(w), nodes=n, edges=int(len(dfm) // 2), total_km=float(dfm.d.sum() / 2 / 1000),
              components=int(ncomp), largest_component_share=float(sizes.max() / n))
    (PROCESSED / 'walk_graph_qa.json').write_text(json.dumps(qa, indent=2))
    return qa


def load_walk_graph():
    z = np.load(PROCESSED / 'walk_graph.npz')
    A = sparse.csr_matrix((z['data'], z['indices'], z['indptr']), shape=(len(z['x']),) * 2)
    return A, z['x'], z['y'], z['comp_size']


def network_distances(points_xy, origins_xy, max_m=5000.0, tile_m=6000.0, snap_max_m=1000.0, min_comp=50, chunk=64):
    """Sparse network walking distance from every point (facility/candidate) to every origin (demand cell)
    within max_m. distance = snap(origin) + graph shortest path + snap(point).
    Exact shortest paths are computed by Dijkstra on tiles (tile + max_m margin) -- a path longer than max_m
    cannot leave the margin, so truncation is exact. Snapping uses the nearest node of a component with
    >= min_comp nodes; snap distances > snap_max_m are treated as unreachable by walking.
    Returns COO arrays (point_index, origin_index, metres)."""
    A, nx, ny, csize = load_walk_graph()
    big = csize >= min_comp
    bidx = np.nonzero(big)[0]
    tree = cKDTree(np.c_[nx[bidx], ny[bidx]])
    sp_d, sp_i = tree.query(points_xy)
    so_d, so_i = tree.query(origins_xy)
    p_node = bidx[sp_i]
    o_node = bidx[so_i]
    p_ok = sp_d <= snap_max_m
    o_ok = so_d <= snap_max_m
    rows, cols, vals = [], [], []
    px, py = points_xy[:, 0], points_xy[:, 1]
    tx = np.floor(px / tile_m).astype(int)
    ty = np.floor(py / tile_m).astype(int)
    for key in sorted(set(zip(tx, ty))):
        pts = np.nonzero((tx == key[0]) & (ty == key[1]) & p_ok)[0]
        if len(pts) == 0:
            continue
        x0, y0 = key[0] * tile_m - max_m, key[1] * tile_m - max_m
        x1, y1 = (key[0] + 1) * tile_m + max_m, (key[1] + 1) * tile_m + max_m
        nodes = np.nonzero((nx >= x0) & (nx <= x1) & (ny >= y0) & (ny <= y1))[0]
        loc = -np.ones(len(nx), np.int64)
        loc[nodes] = np.arange(len(nodes))
        sub = A[nodes][:, nodes]
        orig = np.nonzero(o_ok & (loc[o_node] >= 0))[0]
        if len(orig) == 0:
            continue
        for k0 in range(0, len(pts), chunk):
            pk = pts[k0:k0 + chunk]
            D = dijkstra(sub, directed=False, indices=loc[p_node[pk]], limit=max_m)
            Do = D[:, loc[o_node[orig]]] + so_d[orig][None, :] + sp_d[pk][:, None]
            r, c = np.nonzero(Do <= max_m)
            rows.append(pk[r])
            cols.append(orig[c])
            vals.append(Do[r, c])
    if not rows:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def euclid_distances(points_xy, origins_xy, max_m=5000.0):
    tree = cKDTree(origins_xy)
    rows, cols, vals = [], [], []
    for i, lst in enumerate(tree.query_ball_point(points_xy, max_m)):
        if lst:
            lst = np.asarray(lst)
            rows.append(np.full(len(lst), i))
            cols.append(lst)
            vals.append(np.hypot(origins_xy[lst, 0] - points_xy[i, 0], origins_xy[lst, 1] - points_xy[i, 1]))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def pt_access(grid, radius_m=500.0):
    """Public-transport proximity of each cell: number of OSM stops within radius (Euclidean) and distance
    to the nearest stop (metres). Proximity indicator only - no timetable/frequency data."""
    p = pd.read_parquet(PROCESSED / 'pois.parquet')
    s = p[p.categories.str.contains('pt_stop|bus_station|rail_tram_stop|transit_hub')]
    tree = cKDTree(s[['x', 'y']].values)
    pts = grid[['x', 'y']].values
    n = np.array([len(l) for l in tree.query_ball_point(pts, radius_m)])
    d, _ = tree.query(pts)
    return n, d
