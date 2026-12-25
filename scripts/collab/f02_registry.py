"""F02.5 parameter registry: every parameter of the final model with provenance class (values read from the code)."""
import csv
from pathlib import Path
from doa_opt.v2.params import DemandParams, BehaviourParams, FacilityParams
from doa_opt.v2.evaluate import RANGES

dp, bp, fp = DemandParams(), BehaviourParams(), FacilityParams()
OUT = Path('research/finalization/F02_REVIEW'); OUT.mkdir(parents=True, exist_ok=True)
H = ['parameter_id', 'mathematical_symbol', 'definition', 'unit', 'nominal_value', 'minimum', 'maximum', 'distribution', 'source', 'source_date',
     'verification_status', 'affected_experiments', 'sensitivity_evidence', 'limitations']
ALL = 'V2, E01-E05'
rows = []


def r(pid, sym, d, unit, nom, lo, hi, dist, src, date, status, aff, sens, lim):
    rows.append(dict(zip(H, [pid, sym, d, unit, nom, lo, hi, dist, src, date, status, aff, sens, lim])))


rg = lambda k: RANGES[k]
r('D01', 'pop_i', 'resident population per grid cell', 'persons', 'WorldPop R2025A, 500 m (1000 m in V2)', '', '', 'data', 'WorldPop R2025A (modelled; alpha product); projections 2027/2030', '2025', 'EXTERNAL ESTIMATE (modelled, not census)', ALL, 'E01-E05 use 2025', 'cell-level error unknown; boundary clipping to district')
r('D02', 'tour_im', 'overnight-guest equivalent population per cell and month', 'persons', 'derived layer', '', '', 'data', 'KTB accommodation statistics allocated to OSM accommodation POIs (project derivation)', '2024-2025', 'DERIVED (method assumption)', ALL, 'tourism_scale range in scenarios', 'allocation rule assumed')
r('D03', 'alpha', 'deposit-eligible containers per resident per day (potential demand)', 'containers/person/day', dp.alpha, *rg('alpha'), 'uniform (stratified LHS)', 'none; planning assumption', '', 'HYPOTHETICAL', ALL, 'scenario range 0.3-0.8 in all SAA/evaluation banks; E03 low-demand shift', 'no Turkish per-capita deposit-container statistic found; press "200 ambalaj/kişi/gün" is a return LIMIT, not usage')
r('D04', 'beta_rel', 'tourist daily containers relative to a resident', 'ratio', dp.beta_rel, *rg('beta_rel'), 'uniform', 'none', '', 'HYPOTHETICAL', ALL, 'scenario range', '')
r('D05', 's_tour', 'tourism layer multiplier', 'ratio', dp.tourism_scale, *rg('tourism_scale'), 'uniform', 'none', '', 'HYPOTHETICAL', ALL, 'scenario range', '')
r('B01', 'model', 'behavioural model family', 'category', bp.model, 'mnl', 'decay', 'alternating in SAA', 'Huff/MNL family (Huff 1964; Benati & Hansen 2002); distance decay', '', 'STRUCTURAL ASSUMPTION', ALL, 'E03-E05 mixed training; E04 unseen ca_mnl and logistic banks', 'no calibration to Turkish return behaviour')
r('B02', 'beta', 'travel-time deterrence', '1/min', bp.beta, *rg('beta'), 'uniform', 'none (no calibrated deposit-return coefficient found, research/V2_LITERATURE.md)', '', 'HYPOTHETICAL', ALL, 'scenario range; E03 high-beta shift', '')
r('B03', 'v0', 'utility of not returning (MNL)', 'utility', bp.v0, *rg('v0'), 'uniform', 'none', '', 'HYPOTHETICAL', ALL, 'scenario range', '')
r('B04', 'a_auto, a_manual', 'type constants (manual = a_auto - type_gap)', 'utility', f'{bp.a_auto}, {bp.a_manual}', 'type_gap 0', 'type_gap 0.8', 'uniform on type_gap', 'none', '', 'HYPOTHETICAL', ALL, 'scenario range', '')
r('B05', 'theta', 'size elasticity (Huff-type attractiveness of n_j machines)', '-', bp.theta, *rg('theta'), 'uniform', 'Huff-type form; value none', '', 'HYPOTHETICAL', ALL, 'scenario range', '')
r('B06', 'p_max', 'decay model return probability at zero travel time', 'probability', bp.p_max, *rg('p_max'), 'uniform', 'none', '', 'HYPOTHETICAL', ALL, 'scenario range', '')
r('B07', 'r', 'share of capacity-rejected demand that re-chooses', 'share', bp.retry_share, *rg('retry_share'), 'uniform', 'none', '', 'HYPOTHETICAL', ALL, 'scenario range; full_redistribution (r=1) and ca_mnl sensitivity (E01, E04)', 'lost share depends on it')
r('B08', 'rounds', 'redistribution rounds', 'count', bp.retry_rounds, '', '', 'fixed', 'modelling choice', '', 'ASSUMED', ALL, 'full_redistribution uses 50', '')
r('B09', 'walk_kmh', 'walking speed', 'km/h', bp.walk_kmh, '', '', 'fixed', 'planning convention', '', 'ASSUMED (standard planning value)', ALL, '', '')
r('B10', 'vehicle_kmh, overhead', 'mixed-mode travel: car speed and access overhead', 'km/h, min', f'{bp.vehicle_kmh}, {bp.vehicle_overhead_min}', '', '', 'fixed', 'assumption', '', 'ASSUMED', ALL, '', '')
r('B11', 'max_km', 'network distance cut-off', 'km', bp.max_km, '', '', 'fixed', 'modelling choice', '', 'ASSUMED', ALL, '', 'pairs beyond 10 km unreachable')
r('B12', 'tau, h', 'logistic acceptance threshold and width (unseen evaluation model only)', 'min', 'tau~U(5,20), h~U(1,5)', 5, 20, 'uniform', 'E04 preregistration', '2026-12-05', 'HYPOTHETICAL (evaluation only)', 'E04, E05', '', 'never used in training')
r('F01', 'cap_A', 'effective daily capacity, automated machine = min(throughput, storage) x availability', 'containers/day', fp.capacity_day('auto'), '', '', 'fixed', f"throughput {fp.throughput_day['auto']}, storage {fp.storage_day['auto']}, availability {fp.availability['auto']}: assumptions; manufacturer speed claims 45-120/min (V2_1_MACHINE_CAPACITY.md) not specific to Turkish-registered models", '2026-12-03', 'ASSUMED (informed by manufacturer claims; unverified)', ALL, 'E01 capacity x0.5/x2 (and x4/x8 exploratory)', 'decisive for kappa; TOMRA B7 (registered in TR) has no published spec')
r('F02', 'cap_M', 'effective daily capacity, manual return point', 'containers/day', fp.capacity_day('manual'), '', '', 'fixed', f"throughput {fp.throughput_day['manual']}, storage {fp.storage_day['manual']}, availability {fp.availability['manual']}: assumptions", '', 'HYPOTHETICAL', ALL, 'E01 capacity factor', 'no manual-point throughput data')
r('F03', 's_M', 'site charge, manual-only site', 'abstract units', fp.site_cost['manual'], '', '', 'fixed', 'abstract scenario value', '', 'HYPOTHETICAL', ALL, 'E04/E05 synthetic f/c in {0,0.1,0.3,0.6,1.0}', 'not convertible to TRY without documentation')
r('F04', 's_A', 'site charge, site holding >= 1 automated machine (= s_M + 0.3 surcharge)', 'abstract units', fp.site_cost['auto'], '', '', 'fixed', 'abstract', '', 'HYPOTHETICAL', ALL, 'as F03', '')
r('F05', 'c_A', 'new automated machine = capex + 1 year opex', 'abstract units', f"{fp.new_machine_cost('auto')} (= {fp.machine_cost['auto']} + {fp.opex_year['auto']})", '', '', 'fixed', 'abstract', '', 'HYPOTHETICAL', ALL, '', 'budget mixes capex and 1-yr opex: not a lifecycle cost')
r('F06', 'c_M', 'new manual point = capex + 1 year opex', 'abstract units', f"{fp.new_machine_cost('manual')} (= {fp.machine_cost['manual']} + {fp.opex_year['manual']})", '', '', 'fixed', 'abstract', '', 'HYPOTHETICAL', ALL, '', '')
r('F07', 'C(new auto site, 1 machine)', 'derived: s_A + c_A', 'abstract units', round(fp.site_cost['auto'] + fp.new_machine_cost('auto'), 3), '', '', 'derived', 'F04+F05', '', 'DERIVED', ALL, '', '')
r('F08', 'C(new manual site, 1 point)', 'derived: s_M + c_M', 'abstract units', round(fp.site_cost['manual'] + fp.new_machine_cost('manual'), 3), '', '', 'derived', 'F03+F06', '', 'DERIVED', ALL, '', '')
r('F09', 'conv', 'manual -> automated conversion at an incumbent site', 'abstract units', fp.convert_cost, '', '', 'fixed', 'abstract', '', 'HYPOTHETICAL', 'V2 (not active in E01-E05: empty incumbent)', '', '')
r('F10', 'M_j', 'slot limit per site class (shopping_centre 4, supermarket 2, grocery 1, ...)', 'machines', 'class table', '', '', 'by class', 'project assumption (CANDIDATE_CATEGORIES); OSM has no slot information', '', 'HYPOTHETICAL', ALL, 'C0/C1/C2 configurations (E03-E05)', '4 of 16 four-slot sites are OSM misclassifications')
r('F11', 'eligibility', 'auto/manual eligibility per site', 'boolean', 'C2: 331/483 auto-eligible (Muratpasa)', '', '', 'by class', 'project rule by OSM class', '', 'ASSUMED', ALL, '', 'unverified physical feasibility (power, space, consent)')
r('P01', 'B', 'budget levels', 'abstract units', '20 / 40 / 80 (Muratpasa); demand-normalised elsewhere', '', '', 'design', 'experimental design', '', 'EXPERIMENTAL CONDITION', ALL, 'B-curves in E01, E04, E05', 'not a real budget')
r('P02', 'paths', 'E05 budget paths (cumulative new money)', 'abstract units', '20+0+0, 20+10+10, 20+60+0, 20+0+60, 20+5+55; demo 20+20', '', '', 'design', 'E05 preregistration', '2026-12-05', 'EXPERIMENTAL CONDITION', 'E05', 'dev paths tiny/big/drip', 'not funding forecasts')
r('P03', 'Omega_train', 'training scenarios', 'count', 'sample_scenarios(31001,16)[:n], n=4 or 8', '', '', 'LHS draw', 'E03/E04 preregistration', '', 'DESIGN', 'E03-E05', 'E03 n=4/8/16 study', '')
r('P04', 'w_m / days_m', 'month weights', 'days', '2025 calendar (sum 365)', '', '', 'fixed', 'calendar', '', 'OBSERVED', ALL, '', '')
r('X01', '165-185', 'monthly utilisation target mentioned by the researcher', 'UNDEFINED', 'EXCLUDED', '', '', '', 'researcher note 2026-12-03', '2026-12-03', 'UNDEFINED - excluded from the frozen formulation', 'none', '', 'unit and meaning pending clarification by the researcher')
with open(OUT / 'PARAMETER_REGISTRY.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=H); w.writeheader(); w.writerows(rows)
print(len(rows), 'parameters')
