"""DOA-OPT V2 local research simulator (FastAPI). Serves real processed Antalya data and runs actual
optimisation + independent evaluation jobs. No precomputed or placeholder results are served as results.

    PYTHONPATH=src .venv/bin/python -m doa_opt.v2.app      (binds 127.0.0.1:2204)
"""
from __future__ import annotations

import io
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import evaluate as E
from .. import optimize as O
from .. import process as P
from ..behaviour import simulate, site_capacity
from ..case import build_case
from ..manifest import load as load_manifest
from ..params import DemandParams, BehaviourParams, FacilityParams
from ..paths import PROCESSED, RESULTS, ROOT
from ..synthetic import concentration_profile

STATIC = Path(__file__).parent / 'static'
RUNS = RESULTS / 'simulator_runs'
app = FastAPI(title='DOA-OPT V2 research simulator')
EXEC = ThreadPoolExecutor(max_workers=1)
JOBS: dict = {}
LOCK = threading.Lock()


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else f
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def J(o):
    return JSONResponse(_clean(o))


@lru_cache(maxsize=8)
def get_case(res, year, districts, incumbent):
    return build_case(res, year, districts=list(districts) or None, incumbent=incumbent)


@lru_cache(maxsize=1)
def district_geo():
    d = P.districts()
    d['geometry'] = d.to_crs('EPSG:32636').simplify(60).to_crs('EPSG:4326')
    return json.loads(d[['district', 'geometry']].to_json())


@lru_cache(maxsize=1)
def province_geo():
    p = P.province_land()
    p['geometry'] = p.to_crs('EPSG:32636').simplify(80).to_crs('EPSG:4326')
    return json.loads(p.to_json())


# ------------------------------------------------------------------------------------------ meta / data
@app.get('/api/meta')
def meta():
    m = load_manifest()
    return J(dict(districts=sorted(P.districts().district), algorithms=list(O.ALGORITHMS), resolutions=[1000, 500, 250],
                  years=[2025, 2027, 2030], incumbents=['osm', 'assumed_directory', 'none'],
                  defaults=dict(demand=asdict(DemandParams()), behaviour=asdict(BehaviourParams()), facility=asdict(FacilityParams())),
                  labels=dict(demand=DemandParams().label(), behaviour=BehaviourParams().label()), formal=E.FORMAL,
                  ranges=E.RANGES, datasets=len(m['datasets'])))


@app.get('/api/data')
def data():
    m = load_manifest()
    qa = {}
    for f in list(PROCESSED.glob('*_qa.json')) + list((PROCESSED / 'grids').glob('*_qa.json')):
        qa[f.name] = json.loads(f.read_text())
    snap = json.loads((PROCESSED / 'facilities' / 'directory_snapshot.json').read_text(encoding='utf-8'))
    return J(dict(manifest=m, qa=qa, facility_sources=snap))


@app.get('/api/layer/{name}')
def layer(name: str, res: int = 1000, year: int = 2025, month: int = 8, incumbent: str = 'osm', districts: str = ''):
    dk = tuple(sorted(x for x in districts.split(',') if x))
    if name == 'province':
        return J(province_geo())
    if name == 'districts':
        return J(district_geo())
    c = get_case(res, year, dk, incumbent)
    m = max(1, min(12, month)) - 1
    if name in ('population', 'demand', 'tourism'):
        if name == 'population':
            v = c.cells['pop'].values
        elif name == 'tourism':
            v = c.T[:, m]
        else:
            v = c.demand(DemandParams(), [m])[:, 0]
        keep = v > 0
        return J(dict(res=c.res_m, unit={'population': 'residents (WorldPop 2025 est.)' if year == 2025 else f'residents (WorldPop {year} projection)',
                                         'tourism': 'est. avg overnight guests (derived)', 'demand': 'potential containers/day (assumed alpha, beta)'}[name],
                      cells=np.c_[c.cells.lon.values[keep], c.cells.lat.values[keep], np.round(v[keep], 2)].tolist(),
                      n_cells=int(keep.sum())))
    if name == 'candidates':
        s = c.sites
        return J(dict(points=[dict(i=int(i), lon=r.lon, lat=r.lat, cls=r.site_class, name=r['name'] if isinstance(r['name'], str) else None,
                                   status=r.eligibility_status, src=r.source, n0=int(r.n0_auto + r.n0_manual))
                              for i, r in s.iterrows()]))
    if name == 'pt_stops':
        p = pd.read_parquet(PROCESSED / 'pois.parquet')
        p = p[p.categories.str.contains('pt_stop|bus_station|rail_tram_stop|transit_hub')]
        if dk:
            p = p[p.district.isin(dk)]
        return J(dict(points=np.c_[p.lon.values, p.lat.values].round(6).tolist()))
    if name == 'accommodation':
        a = P.tourism_points()
        if dk:
            a = a[a.district.isin(dk)]
        return J(dict(points=[[r.lon, r.lat, r.weight, r.weight_source] for r in a.itertuples()]))
    raise HTTPException(404, f'unknown layer {name}')


# ------------------------------------------------------------------------------------------ runs
class RunConfig(BaseModel):
    districts: list[str] = Field(default_factory=list)
    res: int = 1000
    year: int = 2025
    month: int = 8
    budget: float = 20.0
    algorithm: str = 'behaviour_greedy'
    incumbent: str = 'osm'
    allow_auto: bool = True
    allow_manual: bool = True
    cap_auto: float = 3000.0
    cap_manual: float = 2000.0
    cost_auto: float = 1.0
    cost_manual: float = 0.3
    site_auto: float = 0.5
    site_manual: float = 0.2
    opex_auto: float = 0.15
    opex_manual: float = 0.35
    tau_min: float = 15.0
    beta: float = 0.08
    model: str = 'mnl'
    mode: str = 'mixed'
    tourism: bool = True
    tourism_scale: float = 1.0
    demand_cv: float = 0.0
    district_floor: float = 0.0
    holdout: str = 'quick'          # 'formal' (24 scenarios, fixed seed) | 'quick' (6 scenarios, same seed) | 'training'
    thr_err: float = 0.35
    thr_pa15: float = 0.50
    thr_rsf: float = 0.10
    seed: int = 0


def _params(cfg: RunConfig):
    fp = FacilityParams(throughput_day={'auto': cfg.cap_auto, 'manual': cfg.cap_manual},
                        storage_day={'auto': max(cfg.cap_auto, 1.0), 'manual': max(cfg.cap_manual, 1.0)},
                        availability={'auto': 1.0, 'manual': 1.0},
                        machine_cost={'auto': cfg.cost_auto, 'manual': cfg.cost_manual},
                        site_cost={'auto': cfg.site_auto, 'manual': cfg.site_manual},
                        opex_year={'auto': cfg.opex_auto, 'manual': cfg.opex_manual},
                        allow_auto=cfg.allow_auto, allow_manual=cfg.allow_manual)
    bp = BehaviourParams(model=cfg.model, beta=cfg.beta, mode=cfg.mode)
    dp = DemandParams(year=cfg.year, tourism=cfg.tourism, tourism_scale=cfg.tourism_scale, demand_cv=cfg.demand_cv)
    return fp, bp, dp


def _job(jid, cfg: RunConfig):
    st = JOBS[jid]
    try:
        st.update(status='building case', t0=time.time())
        case = get_case(cfg.res, cfg.year, tuple(sorted(cfg.districts)), cfg.incumbent)
        fp, bp, dp = _params(cfg)
        st.update(status=f'optimising ({cfg.algorithm})', case_info=dict(cells=case.n_cells, sites=case.n_sites, pairs=len(case.ps)))
        prog = lambda p: st.update(progress=p)
        t0 = time.perf_counter()
        d, info = O.ALGORITHMS[cfg.algorithm](case, fp, cfg.budget, dp=dp, bp=bp, months=(1, 4, 7, 10), tau_min=cfg.tau_min,
                                              seed=cfg.seed, district_floor=float(cfg.district_floor), progress=prog, time_limit=60)
        opt_rt = time.perf_counter() - t0
        st.update(status='evaluating (independent holdout)')
        if cfg.holdout == 'training':
            scen = [dict(id=0, bp=bp, dp=dp)]
        else:
            n = E.FORMAL['n_holdout'] if cfg.holdout == 'formal' else 6
            scen = E.sample_scenarios(E.FORMAL['holdout_seed'], n, base_bp=replace(bp), base_dp=dp)
        thr = dict(err=cfg.thr_err, pa15=cfg.thr_pa15, rsf=cfg.thr_rsf)
        ev = E.evaluate(case, d, scen, fp, cfg.budget, thresholds=thr, detail=True)
        formal_thr = thr == E.FORMAL['thresholds'] and cfg.holdout == 'formal'
        # per-site and per-cell outputs under the NOMINAL (training) model for map display
        m = max(1, min(12, cfg.month)) - 1
        D = case.demand(dp, [m])
        r = simulate(case, d, D, bp, fp)
        r0 = simulate(case, case.incumbent(), D, bp, fp)
        cap = site_capacity(d, fp)
        n0 = case.incumbent()
        open_ = np.nonzero(d.sum(axis=1) > 0)[0]
        t = case.travel_minutes(BehaviourParams(mode='walk'))
        catch = np.bincount(case.ps[t <= cfg.tau_min], case.cells['pop'].values[case.pc[t <= cfg.tau_min]], minlength=case.n_sites)
        sites = []
        for j in open_:
            s = case.sites.iloc[j]
            sites.append(dict(i=int(j), site_id=s.site_id, lon=s.lon, lat=s.lat, cls=s.site_class, name=s['name'] if isinstance(s['name'], str) else None,
                              auto=int(d[j, 0]), manual=int(d[j, 1]), n0_auto=int(n0[j, 0]), n0_manual=int(n0[j, 1]),
                              kind='existing' if n0[j].sum() > 0 and d[j].sum() == n0[j].sum() else ('expanded' if n0[j].sum() > 0 else 'new'),
                              capacity_day=float(cap[j]), served_day=float(r['served_site'][j, 0]),
                              served_day_before=float(r0['served_site'][j, 0]), util=float(r['served_site'][j, 0] / cap[j]) if cap[j] > 0 else None,
                              catchment_pop=float(catch[j]), status=s.eligibility_status, source=s.source))
        # probabilistic catchments: dominant open site per cell and its choice share (nominal model)
        from ..behaviour import choice_probabilities
        pidx, prob, _ = choice_probabilities(case, d, bp)
        dom = -np.ones(case.n_cells, int)
        domp = np.zeros(case.n_cells)
        if len(pidx):
            cc = case.pc[pidx]
            o = np.lexsort((-prob, cc))                     # per cell, highest probability first
            first = np.r_[True, cc[o][1:] != cc[o][:-1]]
            sel = o[first]
            dom[cc[sel]] = case.ps[pidx[sel]]
            domp[cc[sel]] = prob[sel]
        unserved = D[:, 0] - r['served_cell'][:, 0]
        frac = np.divide(r['served_cell'][:, 0], D[:, 0], out=np.zeros(case.n_cells), where=D[:, 0] > 0)
        cells = np.c_[case.cells.lon.values, case.cells.lat.values, np.round(frac, 4), np.round(unserved, 1),
                      np.round(np.where(np.isfinite(ev['best_walk_minutes']), ev['best_walk_minutes'], -1), 1), dom, np.round(domp, 4),
                      np.round(D[:, 0], 1)]
        result = dict(config=cfg.model_dump(), case_info=case.info | dict(cells=case.n_cells, sites=case.n_sites),
                      algorithm=dict(name=cfg.algorithm, runtime_s=opt_rt, **{k: v for k, v in info.items() if k != 'trace'}),
                      summary=ev['summary'], thresholds=thr, thresholds_formal=formal_thr, holdout=dict(kind=cfg.holdout, n=len(scen)),
                      districts=ev['districts'], monthly=np.mean([s['monthly_err'] for s in ev['scenarios']], axis=0).tolist(),
                      scenarios=[{k: v for k, v in s.items() if k not in ('district_rate', 'monthly_err')} for s in ev['scenarios']],
                      sites=sites, cells=cells.tolist(), month=cfg.month,
                      trace=info.get('trace') or [], concentration=concentration_profile(case, d),
                      network_effect=dict(served_day_nominal=float(r['served_cell'].sum()), served_day_incumbent=float(r0['served_cell'].sum()),
                                          new_site_throughput=float(sum(x['served_day'] for x in sites if x['kind'] == 'new')),
                                          incumbent_change=float(sum(x['served_day'] - x['served_day_before'] for x in sites if x['kind'] != 'new'))))
        result['network_effect']['net_additional'] = result['network_effect']['served_day_nominal'] - result['network_effect']['served_day_incumbent']
        out = RUNS / jid
        out.mkdir(parents=True, exist_ok=True)
        (out / 'result.json').write_text(json.dumps(_clean(result), ensure_ascii=False))
        np.save(out / 'design.npy', d)
        st.update(status='done', result=result, runtime=time.time() - st['t0'], design=d, key=(cfg.res, cfg.year, tuple(sorted(cfg.districts)), cfg.incumbent))
    except Exception as e:
        st.update(status='error', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())


@app.post('/api/run')
def run(cfg: RunConfig):
    if cfg.algorithm not in O.ALGORITHMS:
        raise HTTPException(400, 'unknown algorithm')
    jid = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    JOBS[jid] = dict(id=jid, status='queued', config=cfg.model_dump())
    EXEC.submit(_job, jid, cfg)
    return J(dict(id=jid))


@app.get('/api/job/{jid}')
def job(jid: str, full: bool = True):
    st = JOBS.get(jid)
    if st is None:
        p = RUNS / jid / 'result.json'
        if p.exists():
            return J(dict(id=jid, status='done', result=json.loads(p.read_text())))
        raise HTTPException(404)
    out = {k: v for k, v in st.items() if k not in ('design', 'key', 'result' if not full else '__')}
    return J(out)


@app.get('/api/jobs')
def jobs():
    return J([dict(id=k, status=v['status'], algorithm=v['config']['algorithm'], budget=v['config']['budget'],
                   err=(v.get('result') or {}).get('summary', {}).get('err')) for k, v in JOBS.items()])


@app.get('/api/facility/{jid}/{i}')
def facility(jid: str, i: int):
    st = JOBS.get(jid)
    if not st or st.get('status') != 'done':
        raise HTTPException(404, 'run not available in this server session')
    cfg = RunConfig(**st['config'])
    case = get_case(*st['key'])
    d = st['design']
    fp, bp, dp = _params(cfg)
    s = case.sites.iloc[i]
    m = cfg.month - 1
    D = case.demand(dp, [m])
    # contribution of this site's NEW machines: compare design with vs without them
    without = d.copy()
    without[i] = case.incumbent()[i]
    r1 = simulate(case, d, D, bp, fp)
    r0 = simulate(case, without, D, bp, fp)
    q = float(r1['served_site'][i, 0] - r0['served_site'][i, 0])
    dQ = float(r1['served_cell'].sum() - r0['served_cell'].sum())
    tags = {}
    if s.source.startswith('candidate'):
        c = pd.read_parquet(PROCESSED / 'pois.parquet', columns=['osm_type', 'osm_id', 'tags'])
        hit = c[(c.osm_type == s.osm_type) & (c.osm_id == s.osm_id)]
        tags = json.loads(hit.tags.iloc[0]) if len(hit) else {}
    dd = np.hypot(case.sites.x.values - s.x, case.sites.y.values - s.y)
    near = [dict(i=int(k), dist_m=float(dd[k]), machines=int(d[k].sum()), cls=case.sites.site_class.iloc[k])
            for k in np.argsort(dd)[1:40] if d[k].sum() > 0 and dd[k] < 3000][:10]
    t = case.travel_minutes(BehaviourParams(mode='walk'))
    sel = case.ps == i
    pops = case.cells['pop'].values[case.pc[sel]]
    tt = t[sel]
    return J(dict(i=i, site_id=s.site_id, lon=s.lon, lat=s.lat, x=s.x, y=s.y, district=s.district, cls=s.site_class,
                  name=s['name'] if isinstance(s['name'], str) else None, brand=s.brand if isinstance(s.brand, str) else None,
                  address={k: v for k, v in tags.items() if k.startswith('addr:')} or 'not mapped in OSM', osm=f'{s.osm_type}/{s.osm_id}',
                  opening_hours=tags.get('opening_hours'), eligibility_status=s.eligibility_status, source=s.source,
                  auto=int(d[i, 0]), manual=int(d[i, 1]), n0_auto=int(case.incumbent()[i, 0]), n0_manual=int(case.incumbent()[i, 1]),
                  max_machines=int(s.max_machines), auto_eligible=bool(s.auto_eligible), manual_eligible=bool(s.manual_eligible),
                  capacity_day=float(site_capacity(d, fp)[i]),
                  investment_cost=float(E.design_cost(case, d, fp) - E.design_cost(case, without, fp)),
                  opex_year=float((d[i, 0] - case.incumbent()[i, 0]) * fp.opex_year['auto'] + (d[i, 1] - case.incumbent()[i, 1]) * fp.opex_year['manual']),
                  catchment_pop={f'{k}min': float(pops[tt <= k].sum()) for k in (5, 10, 15, 20, 30)},
                  throughput_day=float(r1['served_site'][i, 0]), new_machine_throughput_day=q, net_additional_day=dQ,
                  transferred_day=q - dQ, nra=dQ / q if abs(q) > 1e-9 else None, month=cfg.month, nearby=near,
                  provenance='OSM (ODbL) mapped feature; installation eligibility NOT verified' if s.source.startswith('candidate') else s.source))


@app.get('/api/isochrone/{jid}/{i}')
def isochrone(jid: str, i: int, minutes: str = '5,10,15', walk_kmh: float = 4.8):
    """Network isochrones: exact set of walk-graph nodes reachable within tau minutes (Dijkstra); the
    polygon drawn is an APPROXIMATE envelope (40 m buffer union of reached edges' nodes)."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    import shapely
    st = JOBS.get(jid)
    case = get_case(*st['key']) if st else None
    s = case.sites.iloc[i] if case is not None else None
    if s is None:
        raise HTTPException(404)
    A, nx, ny, cs = P.load_walk_graph()
    big = np.nonzero(cs >= 50)[0]
    tr = cKDTree(np.c_[nx[big], ny[big]])
    snap_d, k = tr.query([s.x, s.y])
    src = big[k]
    mins = sorted(float(x) for x in minutes.split(','))
    lim = max(mins) * walk_kmh * 1000 / 60
    box = (nx > s.x - lim - 100) & (nx < s.x + lim + 100) & (ny > s.y - lim - 100) & (ny < s.y + lim + 100)
    nodes = np.nonzero(box)[0]
    loc = -np.ones(len(nx), np.int64)
    loc[nodes] = np.arange(len(nodes))
    dist = dijkstra(A[nodes][:, nodes], directed=False, indices=loc[src], limit=lim)
    feats = []
    for mm in reversed(mins):
        rr = dist + snap_d <= mm * walk_kmh * 1000 / 60
        pts = shapely.points(nx[nodes][rr], ny[nodes][rr])
        poly = shapely.union_all(shapely.buffer(pts, 40, quad_segs=2)).simplify(15)
        g = gpd.GeoSeries([poly], crs='EPSG:32636').to_crs('EPSG:4326')
        feats.append(dict(type='Feature', properties=dict(minutes=mm, reached_nodes=int(rr.sum())), geometry=json.loads(g.to_json())['features'][0]['geometry']))
    return J(dict(type='FeatureCollection', features=feats,
                  note='exact network reach (Dijkstra on OSM walk graph); polygon = approximate 40 m envelope of reached nodes'))


@app.get('/api/export/run/{jid}/{kind}')
def export_run(jid: str, kind: str):
    st = JOBS.get(jid)
    res = st['result'] if st and st.get('status') == 'done' else json.loads((RUNS / jid / 'result.json').read_text())
    if kind == 'sites.csv':
        return Response(pd.DataFrame(res['sites']).to_csv(index=False), media_type='text/csv',
                        headers={'Content-Disposition': f'attachment; filename={jid}_sites.csv'})
    if kind == 'sites.geojson':
        df = pd.DataFrame(res['sites'])
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs='EPSG:4326')
        return Response(g.to_json(), media_type='application/geo+json', headers={'Content-Disposition': f'attachment; filename={jid}_sites.geojson'})
    if kind == 'districts.csv':
        return Response(pd.DataFrame(res['districts']).to_csv(index=False), media_type='text/csv',
                        headers={'Content-Disposition': f'attachment; filename={jid}_districts.csv'})
    if kind == 'scenarios.csv':
        return Response(pd.DataFrame(res['scenarios']).to_csv(index=False), media_type='text/csv',
                        headers={'Content-Disposition': f'attachment; filename={jid}_scenarios.csv'})
    if kind == 'result.json':
        return JSONResponse(res, headers={'Content-Disposition': f'attachment; filename={jid}_result.json'})
    raise HTTPException(404)


@app.get('/api/export/dataset/{name}')
def export_dataset(name: str):
    if name == 'candidates.csv':
        return Response(pd.read_parquet(PROCESSED / 'candidates.parquet').to_csv(index=False), media_type='text/csv',
                        headers={'Content-Disposition': 'attachment; filename=antalya_candidates.csv'})
    if name == 'candidates.geojson':
        c = pd.read_parquet(PROCESSED / 'candidates.parquet')
        g = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c.lon, c.lat), crs='EPSG:4326')
        return Response(g.to_json(), media_type='application/geo+json', headers={'Content-Disposition': 'attachment; filename=antalya_candidates.geojson'})
    if name == 'districts.geojson':
        return Response(json.dumps(district_geo(), ensure_ascii=False), media_type='application/geo+json',
                        headers={'Content-Disposition': 'attachment; filename=antalya_districts.geojson'})
    if name.startswith('grid_') and name.endswith('.csv'):
        res = int(name[5:-4])
        return Response(P.load_grid(res).to_csv(index=False), media_type='text/csv', headers={'Content-Disposition': f'attachment; filename=antalya_pop_{res}m_2025.csv'})
    if name == 'tourism.csv':
        return FileResponse(PROCESSED / 'tourism' / 'antalya_district_month_overnight_population_2025_estimated.csv', filename='antalya_tourism_estimated.csv')
    if name == 'manifest.json':
        return FileResponse(ROOT / 'data' / 'metadata' / 'manifest.json', filename='manifest.json')
    raise HTTPException(404)


@app.get('/api/experiments')
def experiments():
    base = RESULTS
    out = []
    for d in sorted(base.glob('*/')):
        if (d / 'findings_auto.md').exists():
            out.append(dict(name=d.name, findings=(d / 'findings_auto.md').read_text(encoding='utf-8'),
                            plots=[p.name for p in sorted((d / 'plots').glob('*.png'))]))
    return J(out)


@app.get('/api/experiments/{name}/plot/{fname}')
def experiment_plot(name: str, fname: str):
    p = (RESULTS / name / 'plots' / fname).resolve()
    if RESULTS.resolve() not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get('/api/health')
def health():
    return J(dict(ok=True, time=time.time()))


from ...v21.api import router as v21_router   # noqa: E402  (V2.1 endpoints under /api/v21)

app.include_router(v21_router)
app.mount('/', StaticFiles(directory=STATIC, html=True), name='static')
