"""V2 parameters. EVERY numeric default here is labelled with its data class.

None of the behavioural or cost/capacity numbers below is calibrated against Turkish DOA data.
No peer-reviewed, calibrated distance-decay coefficient for deposit returns was found
(research/V2_LITERATURE.md), so all behavioural coefficients are HYPOTHETICAL scenario values with
explicit uncertainty ranges used by the holdout evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

TYPES = ('auto', 'manual')


@dataclass
class DemandParams:
    alpha: float = 0.5          # containers per resident per day                       [ASSUMED, range 0.3-0.8]
    beta_rel: float = 1.2       # tourist daily containers relative to a resident        [ASSUMED, range 0.9-2.0]
    year: int = 2025            # WorldPop year (2025 estimate; 2027/2030 projections)   [PROJECTED for >2025]
    tourism: bool = True        # include estimated overnight-guest population           [DERIVED]
    tourism_scale: float = 1.0  # multiplier on tourism layer (sensitivity)              [ASSUMED]
    demand_cv: float = 0.0      # multiplicative lognormal noise on cell demand (uncertainty) [ASSUMED]

    def label(self):
        return dict(alpha='assumed', beta_rel='assumed', year='projected' if self.year > 2025 else 'externally_estimated',
                    tourism='derived', tourism_scale='assumed', demand_cv='assumed')


@dataclass
class BehaviourParams:
    model: str = 'mnl'          # 'decay' (nearest facility, distance decay) | 'mnl' (logit with non-return option)
    mode: str = 'mixed'         # 'walk' | 'mixed' generalized travel time               [ASSUMED]
    walk_kmh: float = 4.8       # walking speed                                          [ASSUMED planning value]
    vehicle_kmh: float = 25.0   # door-to-door vehicle speed incl. local roads           [ASSUMED]
    vehicle_overhead_min: float = 5.0  # access/parking overhead                         [ASSUMED]
    max_km: float = 10.0        # network distance cutoff (matrix truncation)            [ASSUMED]
    # decay model: P(return) = p_max * exp(-beta * t)
    p_max: float = 0.85         # return probability at zero travel time                 [HYPOTHETICAL]
    beta: float = 0.08          # per minute                                             [HYPOTHETICAL, range 0.03-0.20]
    # MNL: P(j|i) = exp(V_ij) / (exp(V0) + sum_l exp(V_il)),  V_ij = a_k + theta*ln(n_j) - beta*t_ij + gamma*pt_i
    v0: float = 0.0             # utility of not returning                               [HYPOTHETICAL]
    a_auto: float = 1.0         # type constant (automated)                              [HYPOTHETICAL]
    a_manual: float = 0.6       # type constant (manual)                                 [HYPOTHETICAL]
    theta: float = 0.3          # size/attractiveness elasticity (Huff-type)             [HYPOTHETICAL]
    gamma_pt: float = 0.0       # public-transport proximity effect                      [HYPOTHETICAL, default off]
    retry_share: float = 0.5    # share of capacity-rejected demand that re-chooses      [HYPOTHETICAL]
    retry_rounds: int = 3       # redistribution rounds                                  [ASSUMED]

    def label(self):
        return {k: ('hypothetical' if k in ('p_max', 'beta', 'v0', 'a_auto', 'a_manual', 'theta', 'gamma_pt', 'retry_share')
                    else 'assumed') for k in asdict(self) if k != 'model'}


@dataclass
class FacilityParams:
    # per type: (site fixed cost, machine capex, opex per machine-year, throughput/day, storage-limited/day, availability)
    site_cost: dict = field(default_factory=lambda: {'auto': 0.5, 'manual': 0.2})          # [ASSUMED abstract units]
    machine_cost: dict = field(default_factory=lambda: {'auto': 1.0, 'manual': 0.3})       # [ASSUMED abstract units]
    opex_year: dict = field(default_factory=lambda: {'auto': 0.15, 'manual': 0.35})        # [ASSUMED abstract units]
    throughput_day: dict = field(default_factory=lambda: {'auto': 3000.0, 'manual': 2000.0})  # containers/day [ASSUMED]
    storage_day: dict = field(default_factory=lambda: {'auto': 2500.0, 'manual': 2500.0})     # emptying-limited [ASSUMED]
    availability: dict = field(default_factory=lambda: {'auto': 0.95, 'manual': 0.85})       # uptime share [ASSUMED]
    convert_cost: float = 0.6   # manual -> auto conversion at an existing site            [ASSUMED]
    horizon_years: int = 1      # cost horizon used for opex in the budget                 [ASSUMED]
    allow_auto: bool = True
    allow_manual: bool = True
    max_machines_scale: float = 1.0

    def capacity_day(self, k):
        """Effective daily capacity of one machine/point: min(throughput, storage) x availability."""
        return min(self.throughput_day[k], self.storage_day[k]) * self.availability[k]

    def new_machine_cost(self, k):
        return self.machine_cost[k] + self.horizon_years * self.opex_year[k]


@dataclass
class PolicyParams:
    budget: float = 30.0            # abstract budget units                                   [ASSUMED]
    district_floor: float = 0.0     # minimum served fraction per district (0 = off)           [POLICY INPUT]
    include_existing: bool = True
    incumbent: str = 'osm'          # 'osm' (real, 1 mapped machine) | 'assumed_directory' | 'none'


def to_dict(*objs):
    out = {}
    for o in objs:
        out[type(o).__name__] = asdict(o)
    return out
