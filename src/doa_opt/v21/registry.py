"""Parameter / variable registry for the variable inspector (V2.1).

Every entry has: symbol, name, definition, unit, value (current default), source, verification, data_class
(observed | externally_estimated | derived | projected | assumed | hypothetical | user_defined | computed) and
role (input | decision | output). Values are read from the live dataclass defaults so the inspector never drifts.
"""
from __future__ import annotations

from dataclasses import asdict

from ..v2.params import BehaviourParams, DemandParams, FacilityParams
from .machine import MachineOps

A, H, U = 'assumed', 'hypothetical', 'user_defined'


def _p(symbol, key, name, definition, unit, value, source, verification, data_class, role='input'):
    return dict(symbol=symbol, key=key, name=name, definition=definition, unit=unit, value=value, source=source,
                verification=verification, data_class=data_class, role=role)


def parameters(monthly_target=None):
    dp, bp, fp, mo = asdict(DemandParams()), asdict(BehaviourParams()), asdict(FacilityParams()), asdict(MachineOps())
    R = [
        _p('P_i', 'pop', 'Residents per cell', 'WorldPop R2025A constrained 100 m estimate aggregated to cells', 'persons',
           'per cell', 'WorldPop R2025A (data.worldpop.org)', 'external model estimate; SHA-256 in manifest', 'externally_estimated'),
        _p('P_i(2030)', 'pop_2030', 'Projected residents', 'WorldPop R2025A projection; district totals grow 1.48-1.51 %', 'persons',
           'per cell', 'WorldPop R2025A', 'projection, not observed', 'projected'),
        _p('N_d', 'nights', 'Accommodation nights 2025', 'KTB facility statistics by district and month', 'nights/year', '111,340,634 (province)',
           'T.C. Kültür ve Turizm Bakanlığı', 'reconciled: district table = total = 12 monthly bulletins', 'observed'),
        _p('T_im', 'tourism', 'Overnight guests per cell and month', 'district nights x province monthly share / days, allocated to accommodation POIs',
           'persons', 'per cell-month', 'derived from KTB + OSM', 'district x month split ASSUMES province seasonality', 'derived'),
        _p('alpha', 'alpha', 'Containers per resident per day', 'deposit-eligible beverage containers', 'containers/person/day', dp['alpha'],
           'none found for Türkiye', 'unverified; holdout range 0.3-0.8', A),
        _p('beta_rel', 'beta_rel', 'Tourist consumption relative to resident', '', '-', dp['beta_rel'], 'none', 'unverified; range 0.9-2.0', A),
        _p('beta', 'beta', 'Distance-decay / travel-time coefficient', 'per minute of generalised travel time', '1/min', bp['beta'],
           'no calibrated value for deposit returns found', 'unverified; range 0.03-0.20', H),
        _p('p_max', 'p_max', 'Return probability at zero distance (decay model)', '', '-', bp['p_max'], 'none', 'range 0.7-0.95', H),
        _p('V0', 'v0', 'Utility of not returning (MNL)', 'outside option', 'utils', bp['v0'], 'none', 'range -1..1', H),
        _p('a_auto', 'a_auto', 'Type constant, automated', '', 'utils', bp['a_auto'], 'none', 'unverified', H),
        _p('a_man', 'a_manual', 'Type constant, manual', 'machine-weighted mean per site (see audit: mixing types can lower utility)', 'utils',
           bp['a_manual'], 'none', 'unverified; gap range 0-0.8', H),
        _p('theta', 'theta', 'Size elasticity (Huff-type)', 'utility of ln(machines at site)', '-', bp['theta'], 'none', 'range 0-0.6', H),
        _p('r', 'retry_share', 'Re-choice share of rejected users', 'share of capacity-rejected volume that tries another site', '-',
           bp['retry_share'], 'none', 'range 0.2-0.8; drives negative NRA (audit)', H),
        _p('v_walk', 'walk_kmh', 'Walking speed', '', 'km/h', bp['walk_kmh'], 'planning convention', 'unverified', A),
        _p('v_veh', 'vehicle_kmh', 'Vehicle door-to-door speed', '', 'km/h', bp['vehicle_kmh'], 'none', 'unverified', A),
        _p('kappa_auto', 'capacity_auto', 'Effective capacity, automated machine', 'min(throughput, storage) x availability',
           'containers/day', FacilityParams().capacity_day('auto'), 'none (manufacturer ranges in V2_1_MACHINE_CAPACITY.md)', 'unverified', A),
        _p('kappa_man', 'capacity_manual', 'Effective capacity, manual point', '', 'containers/day', FacilityParams().capacity_day('manual'),
           'none', 'unverified', A),
        _p('c_site', 'site_cost', 'Site opening cost', '', 'abstract budget units', fp['site_cost'], 'none', 'unverified', A),
        _p('c_mach', 'machine_cost', 'Machine cost (+1 year opex)', '', 'abstract budget units', fp['machine_cost'], 'none',
           'rent is contract-specific and unpublished (DOA rental procedure Art. 5(7))', A),
        _p('c_act', 'activation_fee', 'DİM activation / commissioning fee', 'paid by DSYS operator to DOA A.Ş.', 'TL per DİM', 40000,
           'DOA A.Ş. service announcement (data/external/institutional)', 'official document', 'observed'),
        _p('rho', 'relocation_cost', 'Relocation cost', 'logistics + consultancy + re-activation (operator pays)', 'abstract units', 0.2,
           'components named in DOA relocation procedure; amounts unpublished', 'amount unverified', A),
        _p('r_proc', 'rate_per_min', 'Processing rate', 'containers per minute while feeding', 'containers/min', mo['rate_per_min'],
           'manufacturer claims 45-100 /min (not Turkish-registered models)', 'unverified', H),
        _p('S', 'storage', 'Storage between emptyings', '', 'containers', mo['storage'], 'manufacturer bin figures', 'unverified', H),
        _p('K', 'emptyings_per_day', 'Emptyings per day', 'operator collects from DİMs within 24 h (dbys FAQ)', '1/day', mo['emptyings_per_day'],
           'dbys.gov.tr FAQ (24 h rule)', 'rule observed; schedule unverified', H),
        _p('h', 'peak_hour_share', 'Peak-hour share of daily returns', '', '-', mo['peak_hour_share'], 'none', 'unverified', H),
        _p('u_target', 'monthly_target', "Researcher's monthly utilisation target", '165-185 mentioned; unit and interpretation PENDING',
           (monthly_target or {}).get('unit', 'unit pending'), (monthly_target or {}).get('value', 'not set'),
           'researcher note 2026-12-03', 'pending clarification', U),
        _p('B', 'budget', 'Budget per stage', 'incremental investment budget', 'abstract units', 'user', 'researcher input', '-', U),
        _p('x_jk', 'design', 'Machines of type k at site j', 'integer decision', 'machines', '-', 'optimiser', '-', 'computed', 'decision'),
        _p('y_j', 'open', 'Site open', 'x_j > 0', 'binary', '-', 'optimiser', '-', 'computed', 'decision'),
        _p('Q', 'served', 'Containers served', 'realised collection after capacity allocation', 'containers/year', '-', 'simulator', 'simulated',
           'computed', 'output'),
        _p('ERR', 'err', 'Estimated return rate', 'Q / potential demand', '-', '-', 'evaluator', 'simulated', 'computed', 'output'),
        _p('PA15', 'pa_res_15', 'Walking access 15 min', 'share of residents with an open site within 15 walking minutes', '-', '-',
           'evaluator', 'geometric', 'computed', 'output'),
        _p('RSF', 'rsf', 'Regional service floor', 'min over districts of served share', '-', '-', 'evaluator', 'simulated', 'computed', 'output'),
        _p('lambda_j', 'lam', 'Congestion disutility (ca_mnl)', 'dual price of site capacity', 'utils', '-', 'ca_mnl equilibrium',
           'model quantity', 'computed', 'output'),
        _p('R(B)', 'regret', 'Relative regret', '(F*(B) - F(B)) / F*(B), benchmark uncertified', '-', '-', 'planning', 'simulated', 'computed', 'output'),
    ]
    return R
