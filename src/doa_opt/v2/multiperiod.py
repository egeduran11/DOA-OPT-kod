"""Initial multi-period extension (2027 -> 2030), myopic staged planning.

Stage 1 (2027): behaviour greedy with budget b1 on WorldPop 2027 (PROJECTED) residents.
Stage 2 (2030): starting from the stage-1 network (now incumbent, cannot be removed), budget b2 on WorldPop
2030 (PROJECTED) residents. Tourism is held at the 2025 estimate (ASSUMED constant; no projection used).
Single-stage reference: plan for 2030 from the original incumbents with budget b1 + b2.

FEC = holdout served(2030 | staged) / holdout served(2030 | single-stage). Both plans are heuristic (no
certificate), so FEC is an empirical ratio that may exceed 1.
"""
from __future__ import annotations

import numpy as np

from . import evaluate as E
from .case import build_case
from .optimize import behaviour_greedy
from .params import DemandParams, BehaviourParams, FacilityParams

TRAIN_MONTHS = (1, 4, 7, 10)


def with_incumbent(case, design):
    """Copy of `case` whose starting network is `design` (used for the second planning stage)."""
    sites = case.sites.copy()
    sites['n0_auto'] = design[:, 0]
    sites['n0_manual'] = design[:, 1]
    from dataclasses import replace
    return replace(case, sites=sites)


def staged_vs_single(b1, b2, incumbent='assumed_directory'):
    fp, bp, dp = FacilityParams(), BehaviourParams(), DemandParams()
    c27 = build_case(1000, 2027, incumbent=incumbent)
    c30 = build_case(1000, 2030, incumbent=incumbent)
    if not (c27.sites.site_id.values == c30.sites.site_id.values).all():
        raise RuntimeError('site sets differ between years')
    d1, i1 = behaviour_greedy(c27, fp, b1, dp=dp, bp=bp, months=TRAIN_MONTHS)
    c30s = with_incumbent(c30, d1)
    d2, i2 = behaviour_greedy(c30s, fp, b2, dp=dp, bp=bp, months=TRAIN_MONTHS)
    ds, is_ = behaviour_greedy(c30, fp, b1 + b2, dp=dp, bp=bp, months=TRAIN_MONTHS)
    ho = E.sample_scenarios(E.FORMAL['holdout_seed'], E.FORMAL['n_holdout'])
    # evaluate both 2030 networks on the ORIGINAL 2030 case (same incumbent baseline, same holdout)
    e_staged = E.evaluate(c30, d2, ho, fp, b1 + b2)['summary']
    e_single = E.evaluate(c30, ds, ho, fp, b1 + b2)['summary']
    e_stage1_2027 = E.evaluate(c27, d1, ho, fp, b1)['summary']
    fec = e_staged['served'] / e_single['served'] if e_single['served'] > 0 else float('nan')
    return dict(fec=fec, staged_err_2030=e_staged['err'], single_err_2030=e_single['err'], stage1_err_2027=e_stage1_2027['err'],
                staged_cost=e_staged['cost'], single_cost=e_single['cost'], staged_feasible=e_staged['feasible'],
                single_feasible=e_single['feasible'], residents_2027=float(c27.cells['pop'].sum()),
                residents_2030=float(c30.cells['pop'].sum()), certificate='none (heuristic plans)',
                overlap_sites=int(((d2.sum(1) > 0) & (ds.sum(1) > 0)).sum()), staged_sites=int((d2.sum(1) > 0).sum()),
                single_sites=int((ds.sum(1) > 0).sum()))
