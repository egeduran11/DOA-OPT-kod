"""E03 Phase 0: audit of the 16 Muratpasa four-slot sites and exact K*(B) under candidate configurations C0/C1/C2.
The 4-slot limit is OUR assumption (doa_opt.v2.process.CANDIDATE_CATEGORIES['shopping_centre'] = 4 machines),
applied to OSM shop=mall AND shop=department_store (both mapped to category 'shopping_centre').
C2 rule (fixed before computing K*; tag-based, no physical verification):
  4 slots : shop=mall with a name that denotes a multi-unit shopping centre
  2 slots : unnamed shop=mall / department_store features, or a named department store (plausibly multi-unit, unknown)
  1 slot  : a named feature that identifies a single small shop (classification error: e.g. nut shop, textile shop)
  0 slots : ATU Duty Free (airport duty-free; not a resident-accessible collection site)
"""
import json, copy, sys
from pathlib import Path
import numpy as np, pandas as pd
from e01_case import build_district_case
from e02_kstar_dp import kstar
from doa_opt.v2.params import FacilityParams

C2_RULE = {   # site_id: (slots, reason)
    'c00005': (4, 'named shop=mall, building polygon (Terracity)'),
    'c00011': (4, 'named shop=mall, retail building polygon (Selekler Carsisi)'),
    'c00035': (4, 'named shop=mall, commercial building polygon'),
    'c00052': (4, 'named shop=mall, building polygon (Dogu Garaji Kultur ve Ticaret Merkezi)'),
    'c00055': (4, 'named shop=mall, building polygon (MarkAntalya)'),
    'c00060': (4, 'named shop=mall, node only (Antalya 2000)'),
    'c00096': (4, 'named shop=mall "AVM", node only (Laura Avm)'),
    'c00023': (2, 'UNNAMED shop=mall polygon - size/type unknown'),
    'c00045': (2, 'UNNAMED shop=department_store polygon'),
    'c00087': (2, 'UNNAMED shop=department_store node, opening hours Sa only'),
    'c00083': (2, 'named department store node (Tahtakale) - multi-unit status unknown'),
    'c00111': (1, '"Baby mall": name suggests a single (baby goods) shop tagged shop=mall'),
    'c00099': (1, 'nut shop (Kuruyemis) tagged shop=department_store - classification error'),
    'c00105': (1, 'single grocery-type shop ("Russian shop") tagged shop=department_store - classification error'),
    'c00113': (1, 'textile shop tagged shop=department_store - classification error'),
    'c00117': (0, 'airport duty-free shop - not a resident-accessible site'),
}


def configured(c, cfg):
    c2 = copy.copy(c)
    s = c.sites.copy()
    if cfg == 'C1':
        s['max_machines'] = np.minimum(s.max_machines.values, 2)
    elif cfg == 'C2':
        for sid, (k, _) in C2_RULE.items():
            s.loc[s.site_id == sid, 'max_machines'] = k
    c2.sites = s
    return c2


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    c = build_district_case(cache_dir='results/collaboration/E01/cache'); fp = FacilityParams()
    p = pd.read_parquet('data/processed/pois.parquet')
    rows = []
    for _, r in c.sites[c.sites.site_class == 'shopping_centre'].iterrows():
        t = p[(p.osm_id == r.osm_id) & (p.osm_type == r.osm_type)]
        tags = json.loads(t.tags.values[0]) if len(t) else {}
        rows.append(dict(site_id=r.site_id, osm=f'{r.osm_type}/{r.osm_id}', name=r['name'], lon=r.lon, lat=r.lat,
                         geometry='polygon (way)' if r.osm_type == 'way' else ('relation' if r.osm_type == 'relation' else 'point (node)'),
                         osm_shop_tag=tags.get('shop'), building=tags.get('building'), other_tags=json.dumps({k: v for k, v in tags.items() if k not in ('shop', 'building', 'name')}, ensure_ascii=False),
                         slots_source='project assumption (CANDIDATE_CATEGORIES); OSM carries no slot information',
                         C0=int(r.max_machines), C2=C2_RULE[r.site_id][0], C2_reason=C2_RULE[r.site_id][1],
                         remaining_uncertainty='physical installation space, landlord consent, machine count all unverified'))
    A = pd.DataFrame(rows); A.to_csv(out / 'E03_site_audit.csv', index=False)
    K = []
    E02 = {20: 5304000.0 / 120, 40: 10812000.0 / 120, 80: 21624000.0 / 120}   # E01/E02 original greedy capacity per day (saturated)
    for cfg in ('C0', 'C1', 'C2'):
        cc = configured(c, cfg)
        for B in (20, 40, 80):
            k, plan = kstar(cc, fp, B)
            K.append(dict(config=cfg, B=B, Kstar_day=k, machines_equiv=k / 1700, plan=json.dumps(plan),
                          greedy_E01_K_day=E02[B], gap_greedy_vs_Kstar=1 - E02[B] / k))
    K = pd.DataFrame(K); K.to_csv(out / 'E03_kstar_configs.csv', index=False)
    print(A[['site_id', 'name', 'geometry', 'osm_shop_tag', 'C0', 'C2']].to_string())
    print(K.drop(columns='plan').round(4).to_string())
