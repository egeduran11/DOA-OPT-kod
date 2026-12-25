"""F03: descriptive district indicators for selecting representative Antalya case studies.
Descriptive only: no optimisation, no simulation, no scenario draws (seed 33001 untouched).
Indicators are computed from the existing processed data with the nominal (hypothetical) parameters, so the
pressure index inherits their HYPOTHETICAL status."""
import json
import numpy as np, pandas as pd
from pathlib import Path
from doa_opt.v2.case import build_case
from doa_opt.v2.params import DemandParams, FacilityParams


OUT = Path('research/finalization/F03_FREEZE'); OUT.mkdir(parents=True, exist_ok=True)
dp, fp = DemandParams(), FacilityParams()
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
p30 = pd.read_parquet('data/processed/grids/pop_1000m_2030.parquet').groupby('district')['pop'].sum()
full = build_case(1000, 2025)
rows = []
for d in sorted(full.cells.district.unique()):
    c = build_case(1000, 2025, districts=[d])
    pop = c.cells['pop'].values; T = np.asarray(c.T)            # T: cells x 12, overnight-guest equivalents
    res_dem = dp.alpha * pop.sum()
    tour_m = dp.alpha * dp.beta_rel * dp.tourism_scale * T.sum(0)  # containers/day by month
    tot_m = res_dem + tour_m
    s = c.sites
    auto_slots = int((s.max_machines * s.auto_eligible).sum())
    cap_all_auto = auto_slots * fp.capacity_day('auto')
    # population-weighted network distance (km) to the nearest candidate site
    near = np.full(len(pop), np.inf)
    np.minimum.at(near, c.pc, c.dnet)
    reach = np.isfinite(near)
    wdist = float((near[reach] * pop[reach]).sum() / max(pop[reach].sum(), 1e-9)) / 1000 if reach.any() else float('nan')
    rows.append(dict(
        district=d, pop_2025=round(pop.sum()), pop_2030=round(float(p30.get(d, np.nan))),
        growth_2025_2030_pct=round(100 * (p30.get(d, np.nan) / pop.sum() - 1), 2) if pop.sum() > 0 else np.nan,
        populated_cells_1km=int((pop > 0).sum()), density_per_populated_km2=round(pop.sum() / max((pop > 0).sum(), 1), 1),
        tourism_peak_to_annual_mean=round(float(tot_m.max() / np.average(tot_m, weights=DAYS)), 3),
        tourist_share_of_annual_demand_pct=round(100 * float((tour_m * DAYS).sum() / (tot_m * DAYS).sum()), 2),
        candidate_sites=len(s), auto_eligible_sites=int(s.auto_eligible.sum()), auto_slots=auto_slots,
        nominal_peak_demand_per_day=round(float(tot_m.max())),
        pressure_index_peak=round(float(tot_m.max() / cap_all_auto), 3) if cap_all_auto else np.nan,
        unreachable_pop_share_pct=round(100 * float(pop[~reach].sum() / max(pop.sum(), 1e-9)), 2),
        popw_nearest_site_km=round(wdist, 3)))
df = pd.DataFrame(rows).sort_values('pop_2025', ascending=False)
df.to_csv(OUT / 'DISTRICT_INDICATORS.csv', index=False)
print(df.to_string(index=False))
