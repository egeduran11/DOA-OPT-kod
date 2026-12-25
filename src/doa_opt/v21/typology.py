"""Regional experimental typologies from measurable indicators (V2.1).

Indicators per district (all computed from processed real data; classes in brackets):
  density            residents / land km2 (WorldPop 2025 [externally estimated] / district polygons [observed])
  urban_core_share   share of residents in 1 km cells with >= 5,000 residents/km2                     [derived]
  pt_stops_per_1k    OSM public-transport stops within 500 m of residents, population-weighted, per 1,000 residents
                     proxy for transport connectivity ONLY (stop locations, no timetables)               [derived]
  tourism_ratio      mean estimated overnight guests / residents (KTB 2025 nights, derived allocation)  [derived]
  seasonality        August / January estimated overnight guests                                        [derived]
                     (IDENTICAL in every district by construction: district monthly guests use the province
                     monthly profile - so it cannot discriminate; kept for transparency)
  growth_2025_2030   WorldPop 2030 projection / 2025 estimate - 1                                        [projected]
                     (nearly uniform across districts: 1.48-1.51 %, so NOT used for classification)
  top_growth_cell_share  share of residents in top-decile projected-growth 1 km cells (>= 50 residents)  [projected, weak]
  dispersion_share   share of residents in cells with < 300 residents/km2                               [derived]
Typologies (rule = argmax of a z-score combination; ties/alternatives listed so the researcher can choose):
  high_density_urban     z(density) + z(urban_core_share)
  transport_connected    z(pt_stops_per_1k) + 0.5 z(density)
  seasonal_tourism       z(tourism_ratio) + z(seasonality)
  growing_residential    z(top_growth_cell_share) - 0.5 z(tourism_ratio)   [WEAK: projection-based, no observed growth data]
  dispersed_rural        z(dispersion_share) - z(density)
The thresholds (5,000 and 300 /km2) and weights are ASSUMED classification choices, documented and changeable.
The preliminary examples in the researcher's notes (Muratpasa, Serik, Aksu, Gundogmus) are NOT used as inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..v2.paths import CRS_M

RULES = {
    'high_density_urban': {'density': 1.0, 'urban_core_share': 1.0},
    'transport_connected': {'pt_stops_per_1k': 1.0, 'density': 0.5},
    'seasonal_tourism': {'tourism_ratio': 1.0, 'seasonality': 1.0},
    'growing_residential': {'top_growth_cell_share': 1.0, 'tourism_ratio': -0.5},
    'dispersed_rural': {'dispersion_share': 1.0, 'density': -1.0},
}


def indicators(case2025, case2030=None, res_km2=1.0):
    from ..v2 import process as P
    c = case2025.cells
    pop = c['pop'].values
    dens_cell = pop / res_km2
    T = case2025.T
    dist = P.districts().to_crs(CRS_M)
    area = dict(zip(dist.district, dist.geometry.area / 1e6))
    rows = []
    for d, g in c.groupby('district'):
        i = g.index.values
        p = pop[i].sum()
        pt = (c['pt_stops_500m'].values[i] * pop[i]).sum() / max(p, 1e-9)
        tour = T[i].mean(axis=1).sum()
        aug, jan = T[i, 7].sum(), T[i, 0].sum()
        row = dict(district=d, residents=p, area_km2=area.get(d, np.nan), density=p / area.get(d, np.nan),
                   urban_core_share=pop[i][dens_cell[i] >= 5000].sum() / max(p, 1e-9),
                   pt_stops_per_1k=pt * 1000 / max(p, 1e-9) if False else pt,
                   tourism_ratio=tour / max(p, 1e-9), seasonality=aug / jan if jan > 0 else np.nan,
                   dispersion_share=pop[i][dens_cell[i] < 300].sum() / max(p, 1e-9))
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.rename(columns={'pt_stops_per_1k': 'pt_stops_500m_popweighted'})
    if case2030 is not None:
        p30 = case2030.cells.groupby('district')['pop'].sum()
        df['growth_2025_2030'] = df.district.map(p30) / df.residents - 1
        # district totals grow almost uniformly (WorldPop R2025A: 1.48-1.51 % in every district), so use the
        # within-province pattern: share of residents living in top-decile projected-growth 1 km cells
        m = c[['cell_id', 'district', 'pop']].merge(case2030.cells[['cell_id', 'pop']].rename(columns={'pop': 'p30'}), on='cell_id')
        m = m[m['pop'] >= 50]
        m['g'] = m.p30 / m['pop'] - 1
        thr = m.g.quantile(0.9)
        top = m[m.g >= thr].groupby('district')['pop'].sum() / m.groupby('district')['pop'].sum()
        df['top_growth_cell_share'] = df.district.map(top).fillna(0.0)
    else:
        df['growth_2025_2030'] = np.nan
        df['top_growth_cell_share'] = np.nan
    return df


def classify(df):
    x = df.copy()
    x['pt_stops_per_1k'] = x['pt_stops_500m_popweighted']        # population-weighted mean stop count within 500 m
    z = {}
    for col in {k for r in RULES.values() for k in r}:
        v = x[col].astype(float)
        if col in ('density', 'seasonality'):
            v = np.log(v.clip(lower=1e-9))                           # heavy-tailed: log before z-scoring
        sd = v.std(ddof=0)
        z[col] = (v - v.mean()) / sd if sd > 1e-12 else v * 0.0
    out = {}
    for t, w in RULES.items():
        s = sum(wt * z[k] for k, wt in w.items())
        x[f'score_{t}'] = s
        order = x.assign(s=s).sort_values('s', ascending=False)
        out[t] = dict(selected=order.district.iloc[0], alternatives=order.district.iloc[1:3].tolist(),
                      score=float(order.s.iloc[0]), rule=w)
    return x, out
