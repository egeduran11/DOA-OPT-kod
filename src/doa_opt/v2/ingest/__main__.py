"""Reproducible data pipeline for V2.

    PYTHONPATH=src .venv/bin/python -m doa_opt.v2.ingest download     # fetch raw data (cached)
    PYTHONPATH=src .venv/bin/python -m doa_opt.v2.ingest process      # build processed layers
    PYTHONPATH=src .venv/bin/python -m doa_opt.v2.ingest all [--refresh]
Every step registers its outputs in data/metadata/manifest.json (checksums, provenance, data class).
Failures are recorded as status 'failed' in the manifest and the pipeline continues.
"""
from __future__ import annotations

import argparse
import json
import traceback

from .. import manifest as MF
from .. import process as P
from ..paths import RAW, PROCESSED
from . import sources as S

PBF = 'turkey-261201.osm.pbf'
PBF_URL = 'https://download.geofabrik.de/europe/turkey/turkey-261201.osm.pbf'


def step(key, fn):
    try:
        out = fn()
        m = MF.load()
        if m['datasets'].get(key, {}).get('status') == 'failed':      # clear a stale failure record
            m['datasets'].pop(key)
            MF.MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding='utf-8')
        return out
    except Exception as e:  # record and continue
        MF.register(key, name=key, data_class='missing', status='failed', notes=f'{type(e).__name__}: {e}',
                    limitations=[traceback.format_exc(limit=3)])
        print(f'[FAILED] {key}: {e}')
        return None


def download(refresh=False):
    def osm():
        p, how = S.fetch(PBF_URL, RAW / 'osm' / PBF, refresh, timeout=3600)
        S.fetch(PBF_URL + '.md5', RAW / 'osm' / (PBF + '.md5'), refresh)
        MF.register('osm_turkey_pbf', name='OpenStreetMap Turkey extract (Geofabrik)', data_class='observed',
                    files=[p, RAW / 'osm' / (PBF + '.md5')], url=PBF_URL, publisher='Geofabrik GmbH / OpenStreetMap contributors',
                    observation_period='snapshot 2026-12-01', coverage='Türkiye', licence='ODbL 1.0',
                    limitations=['Volunteered geographic information: completeness varies by area and feature type',
                                 'Mapped shops/POIs are not confirmed installation-eligible sites'])
    step('osm_turkey_pbf', osm)

    def bnd():
        p = S.boundaries(refresh)
        MF.register('boundaries', name='Antalya province and 19 district boundaries (OSM relations via Nominatim)',
                    data_class='observed', files=[p], url='https://nominatim.openstreetmap.org/ (lookup R223132 and district relations)',
                    publisher='OpenStreetMap contributors', licence='ODbL 1.0', record_count=20,
                    limitations=['OSM province polygon includes territorial sea (29,068 km2); land province is defined as the union of '
                                 'the 19 district polygons (20,514 km2)'])
    step('boundaries', bnd)

    def wp():
        files = S.worldpop_download(refresh=refresh)
        for y, p in files.items():
            MF.register(f'worldpop_tur_{y}', name=f'WorldPop R2025A constrained 100 m population, Türkiye, {y}',
                        data_class='externally_estimated' if y <= 2025 else 'projected', files=[p], url=S.WP_URL.format(y=y),
                        publisher='WorldPop, University of Southampton (DOI 10.5258/SOTON/WP00839)', observation_period=str(y),
                        coverage='Türkiye', licence='CC BY 4.0',
                        limitations=['Metadata labels every year 2015-2030 as "Estimates"; years after the input census/'
                                     'registration data are model projections - we label 2027 and 2030 as projected',
                                     'Alpha release (R2025A) - may change', 'Constrained to built settlement: no population in '
                                     'non-built pixels by construction'])
    step('worldpop', wp)

    def tour():
        files = S.tourism_download(refresh)
        MF.register('ktb_tourism_raw', name='KTB accommodation statistics (annual 2025, monthly 2025, district 2019/2021, Sept 2026)',
                    data_class='observed', files=list(files.values()), url='https://yigm.ktb.gov.tr/TR-201120/konaklama-istatistikleri.html',
                    publisher='T.C. Kültür ve Turizm Bakanlığı, Yatırım ve İşletmeler Genel Müdürlüğü',
                    observation_period='2019, 2021, 2025 (annual); 2025-01..12 and 2026-09 (monthly)',
                    licence='Public official statistics (no explicit licence stated on page)',
                    limitations=['Covers licensed ("işletme belgeli") and simple-licensed ("basit belgeli") establishments only; '
                                 'unlicensed short-term rentals and second homes are not included',
                                 'Gündoğmuş is not listed in the 2025 district table'])
    step('ktb_tourism', tour)

    def dirs():
        snap = S.directories_snapshot(refresh)
        dnames = set(P.districts().district)
        out = {}
        for k, v in snap.items():
            parsed = dict(v['parsed'])
            if 'points_by_district' in parsed:
                allc = parsed.pop('points_by_district')
                parsed['points_by_district'] = {a: b for a, b in allc.items() if a in dnames}
                parsed['points_by_brand'] = {a: b for a, b in allc.items() if a not in dnames}
            out[k] = dict(url=v['url'], parsed=parsed)
        (PROCESSED / 'facilities').mkdir(parents=True, exist_ok=True)
        (PROCESSED / 'facilities' / 'directory_snapshot.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
        for k, v in snap.items():
            MF.register(f'directory_{k}', name=f'{k} Antalya province summary page (secondary source)', data_class='observed',
                        files=[v['path']], url=v['url'], publisher=k, status='partial',
                        licence='Site terms: linking and attributed quotation allowed; automated bulk collection requires permission',
                        limitations=['Secondary, unofficial directory; counts are reported, not officially verified',
                                     'Only aggregate counts used; point coordinates NOT collected (terms of use)',
                                     'doanerede reports 79 points (Aug 2026); iadenoktalari reports 113 machines at 98 centres - CONFLICTING'],
                        notes=json.dumps(out[k]['parsed'], ensure_ascii=False))
        MF.register('doa_official_points', name='Official DOA return-point list', data_class='missing', status='unavailable',
                    url='https://doa.gov.tr/app/home/findPoint', publisher='Türkiye Çevre Ajansı / DOA',
                    limitations=['Client-side application; no published open dataset or bulk download found; private API not used'])
    step('directories', dirs)


def process():
    def bnd():
        land = P.province_land()
        land.to_file(PROCESSED / 'boundaries.gpkg', layer='province_land', driver='GPKG')
        MF.rehash('boundaries', 'layer province_land = union of the 19 district polygons (appended)')
    step('province_land', bnd)

    def osm():
        from .osm_pbf import extract
        q = extract(RAW / 'osm' / PBF)
        MF.register('osm_antalya_extract', name='Antalya walk ways, POIs, land use (extracted from Geofabrik PBF)',
                    data_class='observed', files=list((RAW / 'osm' / 'derived').glob('*.parquet')),
                    transformations=['pyosmium streaming pass', 'bounding-box filter 29.15-32.75E, 35.95-37.65N',
                                     'walk filter: excludes motorway/construction/proposed etc., foot=no, access=private/no'],
                    record_count=q, licence='ODbL 1.0')
    step('osm_extract', osm)

    def poi():
        out, qa = P.pois()
        c = P.candidates()
        e = P.existing_facilities()
        MF.register('pois', name='Deduplicated Antalya POIs', data_class='derived', files=[PROCESSED / 'pois.parquet', PROCESSED / 'pois_qa.json'],
                    transformations=['clip to land province + 150 m coastal buffer', 'district by nearest polygon',
                                     'dedupe: same category & normalised name/brand within 50 m (keep area representation)'],
                    record_count=qa['final'], licence='ODbL 1.0')
        MF.register('candidates', name='Candidate installation sites (OSM-mapped, eligibility UNVERIFIED)', data_class='derived',
                    files=[PROCESSED / 'candidates.parquet'], record_count=len(c), licence='ODbL 1.0',
                    transformations=['classes: shopping_centre, supermarket, grocery, marketplace, public_facility (townhall/university/'
                                     'college/hospital/community_centre), transit_hub', 'merge features within 30 m'],
                    limitations=['OSM existence does not prove physical or legal installability',
                                 'max machines per site and type eligibility by class are ASSUMED'])
        MF.register('existing_osm_return_machines', name='Return machines mapped in OSM (vending=bottle_return etc.)',
                    data_class='observed', files=[PROCESSED / 'existing_facilities.parquet'], record_count=len(e), licence='ODbL 1.0',
                    limitations=['Severely incomplete vs secondary directories (79-113 machines reported)'])
    step('pois', poi)

    def wp():
        r = P.clip_worldpop()
        for res in (1000, 500, 250):
            g, qa = P.population_grid(res, 2025)
        for y in (2027, 2030):
            P.population_grid(1000, y)
        MF.register('population_grids', name='Population grids 250/500/1000 m (UTM 36N) from WorldPop 100 m',
                    data_class='derived', files=sorted((PROCESSED / 'grids').glob('*')) + sorted((PROCESSED / 'worldpop').glob('*.tif')),
                    transformations=['mask to land province (pixel centre inside)', 'pixel-centre assignment to cell and district',
                                     'population-weighted cell centroid'],
                    record_count={y: v['total'] for y, v in r.items()},
                    limitations=['Pixel-centre assignment: spatial error <= ~50 m; totals conserved exactly (see *_qa.json)'])
    step('population', wp)

    def tour():
        files = {k: RAW / 'tourism' / f.split(',', 1)[1] for k, f in S.KTB_FILES.items()}
        files.update({f'monthly_2025_{m:02d}': RAW / 'tourism' / f.split(',', 1)[1] for m, f in enumerate(S.KTB_MONTHLY_2025, 1)})
        r = S.tourism_process(files)
        MF.register('tourism_observed', name='Antalya accommodation statistics 2025 (district annual, province monthly)',
                    data_class='observed', files=sorted((PROCESSED / 'tourism').glob('*observed.csv')), record_count=r['checks'],
                    transformations=['Kalkan (*) row merged into Kaş'], missing_fields=['Gündoğmuş (not listed)', 'district-month observations'])
        MF.register('tourism_estimated', name='District-month average overnight-guest population 2025 (ESTIMATE)', data_class='derived',
                    files=[PROCESSED / 'tourism' / 'antalya_district_month_overnight_population_2025_estimated.csv'],
                    transformations=['district annual nights x province monthly share / days in month'],
                    limitations=['ASSUMES each district follows the province seasonal profile - not an observed district-month value',
                                 'Average simultaneous guests = nights / days (arrivals are NOT used as population)'])
    step('tourism', tour)

    def graph():
        qa = P.walk_graph()
        MF.register('walk_graph', name='Antalya walking network graph (UTM 36N, metres)', data_class='derived',
                    files=[PROCESSED / 'walk_graph.npz', PROCESSED / 'walk_graph_qa.json'], record_count=qa, licence='ODbL 1.0',
                    limitations=['No turn restrictions/slopes/crossing delays; straight-line segment lengths between OSM nodes'])
    step('walk_graph', graph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['download', 'process', 'all'])
    ap.add_argument('--refresh', action='store_true')
    a = ap.parse_args()
    if a.what in ('download', 'all'):
        download(a.refresh)
    if a.what in ('process', 'all'):
        process()
    print('manifest:', MF.MANIFEST)


if __name__ == '__main__':
    main()
