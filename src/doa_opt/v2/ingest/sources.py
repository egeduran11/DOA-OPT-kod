"""Download / parse functions for boundaries, WorldPop, KTB tourism and facility directories.

Network etiquette: generic research User-Agent, 1 s pauses between requests to the same host,
local caching (a file already present is never re-downloaded unless --refresh is given),
no use of endpoints disallowed by robots.txt, no automated bulk collection where site terms forbid it.
"""
from __future__ import annotations

import calendar
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..paths import RAW, PROCESSED, PROVINCE_OSM_ID, DISTRICT_OSM_IDS, CRS_M

UA = {'User-Agent': 'DOA-OPT research (TUBITAK 2204-A student project; non-commercial)'}


def fetch(url, dest, refresh=False, timeout=300, pause=1.0):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return dest, 'cached'
    r = requests.get(url, headers=UA, timeout=timeout, stream=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + '.part')
    with open(tmp, 'wb') as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    time.sleep(pause)
    return dest, 'downloaded'


# ---------------------------------------------------------------------------------------- boundaries
def boundaries(refresh=False):
    """Province + 19 district polygons via Nominatim lookup by OSM relation id (OSMnx, rate-limited)."""
    import osmnx as ox
    out = PROCESSED / 'boundaries.gpkg'
    if out.exists() and not refresh:
        return out
    ox.settings.cache_folder = str(RAW / 'osm' / 'nominatim_cache')
    ox.settings.use_cache = True
    ox.settings.http_user_agent = UA['User-Agent']
    prov = ox.geocode_to_gdf(f'R{PROVINCE_OSM_ID}', by_osmid=True)
    d = ox.geocode_to_gdf([f'R{i}' for i in DISTRICT_OSM_IDS], by_osmid=True)
    prov = prov[['geometry', 'name', 'osm_id']].assign(level='province')
    d = d[['geometry', 'name', 'osm_id']].assign(level='district').reset_index(drop=True)
    d['district'] = d['name'].str.strip()
    prov.to_file(out, layer='province', driver='GPKG')
    d.to_file(out, layer='districts', driver='GPKG')
    return out


# ---------------------------------------------------------------------------------------- WorldPop
WP_URL = ('https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/{y}/TUR/v1/100m/constrained/'
          'tur_pop_{y}_CN_100m_R2025A_v1.tif')
WP_YEARS = (2025, 2027, 2030)


def worldpop_download(years=WP_YEARS, refresh=False):
    return {y: fetch(WP_URL.format(y=y), RAW / 'worldpop' / f'tur_pop_{y}_CN_100m_R2025A_v1.tif', refresh)[0] for y in years}


def worldpop_clip(province_gdf, years=WP_YEARS):
    """Clip Turkey rasters to the province polygon (pixels whose centre lies inside); keep 100 m grid."""
    import rasterio
    from rasterio.mask import mask
    out = {}
    geom = province_gdf.to_crs('EPSG:4326').geometry.iloc[0]
    for y in years:
        src_p = RAW / 'worldpop' / f'tur_pop_{y}_CN_100m_R2025A_v1.tif'
        dst = PROCESSED / 'worldpop' / f'antalya_pop_{y}_100m.tif'
        dst.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(src_p) as src:
            arr, tr = mask(src, [geom.__geo_interface__], crop=True, all_touched=False, filled=True, nodata=src.nodata)
            meta = src.meta.copy()
            meta.update(height=arr.shape[1], width=arr.shape[2], transform=tr, compress='deflate')
            with rasterio.open(dst, 'w', **meta) as d:
                d.write(arr)
            a = arr[0].astype('float64')
            nod = src.nodata
            valid = np.isfinite(a) & (a != nod) if nod is not None else np.isfinite(a)
            out[y] = dict(path=dst, total=float(a[valid & (a > 0)].sum()), pixels_valid=int(valid.sum()),
                          pixels_nodata=int((~valid).sum()), nodata=nod)
    return out


# ---------------------------------------------------------------------------------------- tourism
KTB = 'https://yigm.ktb.gov.tr/Eklenti/'
KTB_FILES = {
    'annual_2025': '145670,konaklama-yillik-b-lten-2025-ver2xlsx.xlsx',
    'district_2019': '74185,2019-yili-turizm-isletme-belgeli-konaklama-istatistikleri-il-ilce-tablosuxlsx.xlsx',
    'district_2021': '119760,2021-yili-turizm-isletme-belgeli-konaklama--istatistikleri-il-ilce-tablosuxlsx.xlsx',
    'monthly_2026_09': '153195,konaklama-aylik-b-lten-2026---eylul-03112026xlsx.xlsx',
}
KTB_MONTHLY_2025 = [
    '131303,konaklama-aylik-bulten-2025---ocakxlsx.xlsx', '132600,konaklama-aylik-bulten-2025-subatxlsx.xlsx',
    '133136,konaklama-aylik-bulten-2025---mart-v2xlsx.xlsx', '134366,konaklama-aylik-bulten-2025-nisan-03062025xlsx.xlsx',
    '135379,konaklama-aylik-bulten-2025---mayis-07072025xlsx.xlsx', '137030,konaklama-aylik-bulten-2025-haziran-05082025xlsx.xlsx',
    '138038,konaklama-aylik-bulten-2025---temmuz--11092025xlsx.xlsx', '138964,konaklama-aylik-bulten-2025---agustos-06102025xlsx.xlsx',
    '139656,konaklama-aylik-b-lten-2025---eylul-05112025xlsx.xlsx', '141233,konaklama-aylik-b-lten-2025---ekim-03122025xlsx.xlsx',
    '142920,konaklama-aylik-b-lten-2025-kasim-07012026xlsx.xlsx', '144509,konaklama-aylik-b-lten-2025---aralik-03022026xlsx.xlsx']


def tourism_download(refresh=False):
    files = {}
    for k, f in KTB_FILES.items():
        files[k] = fetch(KTB + f + '?0', RAW / 'tourism' / f.split(',', 1)[1], refresh)[0]
    for m, f in enumerate(KTB_MONTHLY_2025, start=1):
        files[f'monthly_2025_{m:02d}'] = fetch(KTB + f + '?0', RAW / 'tourism' / f.split(',', 1)[1], refresh)[0]
    return files


def _rows(path, sheet):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    return [list(r) for r in wb[sheet].iter_rows(values_only=True)]


def parse_district_table(path, sheet='İl İlçe'):
    """Antalya rows of a KTB 'İl İlçe' table -> DataFrame(district, arrivals_*, nights_*, ...)."""
    rows = _rows(path, sheet)
    out, inside = [], False
    for r in rows:
        vals = [c for c in r if c is not None]
        if not vals:
            continue
        if isinstance(vals[0], str) and vals[0].strip() == 'Antalya' and len(vals) > 2 and isinstance(vals[1], str):
            inside = True
            vals = vals[1:]
        elif inside and isinstance(vals[0], str) and len(vals) > 2 and isinstance(vals[1], str):
            break          # next province starts
        if not inside:
            continue
        if isinstance(vals[0], str) and vals[0].strip().lower() == 'toplam':
            out.append(dict(district='TOPLAM', **_nums(vals[1:])))
            break
        if isinstance(vals[0], str):
            out.append(dict(district=vals[0].strip(), **_nums(vals[1:])))
    return pd.DataFrame(out)


def _nums(v):
    keys = ['arrivals_foreign', 'arrivals_domestic', 'arrivals_total', 'nights_foreign', 'nights_domestic', 'nights_total',
            'avg_stay_foreign', 'avg_stay_domestic', 'avg_stay_total', 'occupancy_foreign', 'occupancy_domestic', 'occupancy_total']
    return {k: (float(x) if isinstance(x, (int, float)) else np.nan) for k, x in zip(keys, v)}


def parse_monthly_province(path):
    """Antalya row of the 'İl' sheet of a KTB monthly bulletin (values for that month)."""
    rows = _rows(path, 'İl')
    title = next((c for r in rows[:2] for c in r if isinstance(c, str)), '')
    for r in rows:
        vals = [c for c in r if c is not None]
        if vals and isinstance(vals[0], str) and vals[0].strip() == 'Antalya':
            return dict(title=title, **_nums(vals[1:]))
    raise ValueError(f'Antalya row not found in {path}')


def tourism_process(files, year=2025):
    """Observed: district annual nights (2025), province monthly nights (2025).
    Estimated: district-month average overnight-guest population =
        district_annual_nights * (province_month_nights / province_annual_nights) / days_in_month
    i.e. ASSUMES every district shares the province seasonal profile (labelled 'externally_estimated'
    is not appropriate - it is our own 'derived' estimate)."""
    dist = parse_district_table(files['annual_2025'])
    monthly = []
    for m in range(1, 13):
        r = parse_monthly_province(files[f'monthly_2025_{m:02d}'])
        monthly.append(dict(year=year, month=m, nights_total=r['nights_total'], arrivals_total=r['arrivals_total'],
                            occupancy_total=r['occupancy_total'], title=r['title']))
    monthly = pd.DataFrame(monthly)
    total_row = dist[dist.district == 'TOPLAM'].iloc[0]
    d = dist[dist.district != 'TOPLAM'].copy()
    # 'Kalkan (*)' is a municipality (belde) inside Kaş district in the KTB table -> merged into Kaş.
    kal = d.district.str.startswith('Kalkan')
    if kal.any():
        for c in [c for c in d.columns if c.startswith(('arrivals', 'nights'))]:
            d.loc[d.district == 'Kaş', c] += d.loc[kal, c].sum()
        d = d[~kal]
    prov_annual_nights_from_months = monthly.nights_total.sum()
    est = []
    for _, r in d.iterrows():
        for _, mr in monthly.iterrows():
            days = calendar.monthrange(year, int(mr.month))[1]
            share = mr.nights_total / prov_annual_nights_from_months
            nights = r.nights_total * share
            est.append(dict(district=r.district, year=year, month=int(mr.month), est_nights=nights,
                            est_avg_overnight_population=nights / days, method='district_annual x province_month_share / days'))
    checks = dict(district_sum_nights=float(d.nights_total.sum()), table_total_nights=float(total_row.nights_total),
                  monthly_sum_nights=float(prov_annual_nights_from_months))
    out = PROCESSED / 'tourism'
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / 'antalya_district_accommodation_2025_observed.csv', index=False)
    monthly.to_csv(out / 'antalya_province_monthly_2025_observed.csv', index=False)
    pd.DataFrame(est).to_csv(out / 'antalya_district_month_overnight_population_2025_estimated.csv', index=False)
    hist = {}
    for k in ('district_2019', 'district_2021'):
        h = parse_district_table(files[k])
        h.to_csv(out / f'antalya_{k}_observed.csv', index=False)
        hist[k] = float(h[h.district == 'TOPLAM'].nights_total.iloc[0]) if (h.district == 'TOPLAM').any() else None
    return dict(districts=d, monthly=monthly, estimate=pd.DataFrame(est), checks=checks, historical_totals=hist)


# ---------------------------------------------------------------------------------------- facility directories
DIRECTORY_PAGES = {
    'doanerede': 'https://doanerede.com/il/antalya',
    'iadenoktalari': 'https://iadenoktalari.com/il/antalya',
}


def directories_snapshot(refresh=False):
    """Fetch ONLY the public province summary page of each secondary directory (allowed by robots.txt).
    Point-level pages are not crawled: doanerede's terms ask users to contact them before automated
    collection of the database; private /api endpoints are disallowed by both robots.txt files."""
    out = {}
    for k, url in DIRECTORY_PAGES.items():
        p, how = fetch(url, RAW / 'facilities' / f'{k}_antalya_summary.html', refresh, timeout=60)
        out[k] = dict(path=p, how=how, url=url, parsed=_parse_directory(k, p.read_text(encoding='utf-8', errors='ignore')))
    return out


def _text_lines(s):
    import html as h
    t = re.sub(r'<script.*?</script>', '', s, flags=re.S)
    t = re.sub(r'<style.*?</style>', '', t, flags=re.S)
    t = re.sub(r'<[^>]+>', '\n', t)
    return [x.strip() for x in h.unescape(t).split('\n') if x.strip()]


def _parse_directory(kind, s):
    L = _text_lines(s)
    res = dict(title=L[0] if L else None)
    if kind == 'doanerede':
        def after(label):
            for i, x in enumerate(L):
                if x.upper() == label:
                    try:
                        return int(L[i + 1])
                    except (ValueError, IndexError):
                        return None
        res.update(total_points=after('TOPLAM NOKTA'), districts=after('İLÇE'), automated=after('OTOMAT'),
                   manual=after('ELLE TESLİM'))
        snap = next((x for x in L if re.match(r'^\(?[A-ZÇĞİÖŞÜa-zçğıöşü]+ 20\d\d\)?$', x)), None)
        res['snapshot_label'] = snap
        by = {}
        for i, x in enumerate(L[:-2]):
            if L[i + 2] == 'NOKTA' and L[i + 1].isdigit():
                by[x] = int(L[i + 1])
        res['points_by_district'] = by
    else:
        m = re.search(r'(\d+)\s*Makine,\s*(\d+)\s*İade Merkezi', res['title'] or '')
        if m:
            res.update(machines=int(m.group(1)), return_centres=int(m.group(2)))
        res['note'] = 'Only the page title carries counts in server-rendered HTML; district breakdown not parsed.'
    return res
