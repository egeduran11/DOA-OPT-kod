"""Machine-level operations: effective capacity, peak-hour queueing and service-level-derived utilisation targets.

All numerical defaults are HYPOTHETICAL placeholders (no deployed-machine data is published for Türkiye; the
official DİM technical-specification guide is available only to authorised manufacturers through the DBYS
portal). Manufacturer figures collected in research/V2_1_MACHINE_CAPACITY.md are reference ranges only.

Effective daily capacity (preliminary formulation from the researcher's brief):
    C_eff = min( r * 60 * H * A ,  S * K )
      r  processing rate [containers / min] while a user is feeding the machine
      H  operating hours per day, A availability (share of operating time the machine is up)
      S  storage capacity [containers] between emptyings, K emptyings (fill cycles) per day
Limitations: assumes continuous feeding (no idle time between users), ignores within-day timing of
emptying relative to arrivals and assumes all containers are the same size/material.

Peak-hour queue (M/G/1, Pollaczek-Khinchine), per machine:
    visits arrive as Poisson with rate lam = L * h / n_v   (L daily containers, h peak-hour share, n_v containers/visit)
    service time per visit  s = n_v / r + s0   (s0 handling overhead, minutes), squared CV cs2
    rho = lam * s / 60 (per hour units),  Wq = rho * s * (1 + cs2) / (2 (1 - rho))   [minutes], rho < 1
A service-level target (Wq <= W*, rho <= rho*) defines the largest daily load L_max a machine may carry; the
implied utilisation target L_max / C_eff therefore DEPENDS on peak share, visit size, variability and the
service standard - there is no universal optimal utilisation percentage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class MachineOps:
    rate_per_min: float = 30.0        # r  [containers/min]        HYPOTHETICAL (manufacturer ranges, see docs)
    hours_per_day: float = 14.0       # H  [h/day]                 HYPOTHETICAL (store opening hours)
    availability: float = 0.95        # A  [-]                     HYPOTHETICAL
    storage: float = 1500.0           # S  [containers per fill]   HYPOTHETICAL
    emptyings_per_day: float = 2.0    # K  [1/day]                 HYPOTHETICAL (operator must collect <=24 h: dbys FAQ)
    containers_per_visit: float = 12  # n_v [containers/visit]     HYPOTHETICAL
    handling_min: float = 0.5         # s0 [min/visit]             HYPOTHETICAL
    service_cs2: float = 0.5          # cs2 [-]                    HYPOTHETICAL
    peak_hour_share: float = 0.15     # h  [-]                     HYPOTHETICAL

    def throughput_capacity(self):
        return self.rate_per_min * 60.0 * self.hours_per_day * self.availability

    def storage_capacity(self):
        return self.storage * self.emptyings_per_day

    def c_eff(self):
        return min(self.throughput_capacity(), self.storage_capacity())

    def binding(self):
        return 'processing' if self.throughput_capacity() <= self.storage_capacity() else 'storage/emptying'

    def service_min(self):
        return self.containers_per_visit / self.rate_per_min + self.handling_min

    def peak_queue(self, daily_load):
        """M/G/1 peak-hour diagnostics for one machine carrying `daily_load` containers/day."""
        lam = daily_load * self.peak_hour_share / self.containers_per_visit / 60.0      # visits per minute
        s = self.service_min()
        rho = lam * s / self.availability                                                 # effective (downtime)
        if rho >= 1:
            return dict(rho=rho, wq_min=math.inf, stable=False)
        wq = rho * s * (1 + self.service_cs2) / (2 * (1 - rho))
        return dict(rho=rho, wq_min=wq, stable=True)

    def max_load_for_service(self, wq_max_min=2.0, rho_max=0.85):
        """Largest daily load meeting both service targets, capped at C_eff (bisection; monotone in load)."""
        hi = self.c_eff()
        q = self.peak_queue(hi)
        if q['stable'] and q['wq_min'] <= wq_max_min and q['rho'] <= rho_max:
            return hi
        lo = 0.0
        for _ in range(80):
            mid = (lo + hi) / 2
            q = self.peak_queue(mid)
            ok = q['stable'] and q['wq_min'] <= wq_max_min and q['rho'] <= rho_max
            lo, hi = (mid, hi) if ok else (lo, mid)
        return lo

    def utilisation_target(self, **kw):
        """Service-level-derived target = max_load_for_service / C_eff (dimensionless)."""
        return self.max_load_for_service(**kw) / self.c_eff()

    def as_dict(self):
        d = asdict(self)
        d.update(c_eff=self.c_eff(), binding=self.binding(), service_min=self.service_min())
        return d


def des_queue(ops: MachineOps, daily_load, days=200, seed=0, hourly_profile=None):
    """Minimal discrete-event simulation of one machine (single server FIFO, gamma service times with squared CV
    cs2, Poisson visits with a piecewise-constant hourly rate, random up/down state with availability A per
    hour, storage emptied K times per day at equally spaced times; arrivals finding storage full are REJECTED).
    Used to validate the analytic M/G/1 peak-hour approximation and to measure storage-full rejection that the
    analytic formula ignores. Returns mean wait (all hours), mean peak-hour wait, rejection share."""
    rng = np.random.default_rng(seed)
    H = int(round(ops.hours_per_day))
    prof = np.ones(H) / H if hourly_profile is None else np.asarray(hourly_profile, float) / np.sum(hourly_profile)
    s_mean = ops.service_min()
    k_shape = 1.0 / ops.service_cs2 if ops.service_cs2 > 0 else None
    waits, peak_waits = [], []
    rejected = offered = 0.0
    peak_h = int(np.argmax(prof))
    empty_times = np.linspace(0, H * 60, int(ops.emptyings_per_day) + 1)[1:-1] if ops.emptyings_per_day >= 2 else []
    for _ in range(days):
        stock = 0.0
        free_at = 0.0
        up = rng.random(H) < ops.availability
        ei = 0
        for h in range(H):
            lam = daily_load * prof[h] / ops.containers_per_visit / 60.0
            n = rng.poisson(lam * 60)
            ts = np.sort(rng.uniform(h * 60, (h + 1) * 60, n))
            for t in ts:
                while ei < len(empty_times) and empty_times[ei] <= t:
                    stock = 0.0
                    ei += 1
                offered += ops.containers_per_visit
                if stock + ops.containers_per_visit > ops.storage:
                    rejected += ops.containers_per_visit
                    continue
                start = max(t, free_at)
                if not up[h]:                       # machine down this hour: wait until next up hour (or reject)
                    nxt = next((hh for hh in range(h + 1, H) if up[hh]), None)
                    if nxt is None:
                        rejected += ops.containers_per_visit
                        continue
                    start = max(start, nxt * 60)
                svc = rng.gamma(k_shape, s_mean / k_shape) if k_shape else s_mean
                free_at = start + svc
                stock += ops.containers_per_visit
                waits.append(start - t)
                if h == peak_h:
                    peak_waits.append(start - t)
    return dict(mean_wait_min=float(np.mean(waits)) if waits else 0.0,
                peak_wait_min=float(np.mean(peak_waits)) if peak_waits else 0.0,
                rejected_share=rejected / offered if offered else 0.0)
