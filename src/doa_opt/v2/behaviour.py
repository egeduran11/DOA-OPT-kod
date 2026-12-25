"""Layer B (behavioural return propensity) and Layer C (capacity-constrained realised service).

Two interchangeable behavioural formulations (BehaviourParams.model):

decay  Nearest-open-site distance decay. Residents of cell i use the open site with the smallest travel
       time t_i; the share that returns is p_max * exp(-beta * t_i). (Distance-decay baseline.)
mnl    Multinomial logit with an explicit non-return option (Huff/MNL family, cf. Huff 1964;
       Benati & Hansen 2002):  P(j | i) = exp(V_ij) / (exp(V0) + sum_l exp(V_il)),
       V_ij = abar_j + theta * ln(n_j) - beta * t_ij + gamma * pt_i,
       abar_j = machine-weighted mean type constant, n_j = machines at site j.
       Opening sites both expands total returns (market expansion) and shifts shares (cannibalisation).

Layer C - capacity (identical for both formulations):
  round 0: intended flows f_ij = D_i * P(j|i).
  each round: a site whose load exceeds capacity C_j serves C_j; every flow into it is scaled by
  C_j / load (proportional rationing). A share `retry_share` of the rejected volume re-chooses among
  sites that still have spare capacity (same model, saturated sites removed, non-return option kept for
  MNL; next-nearest site with extra decay exp(-beta*(t_new - t_old)) for decay). The rest of the
  rejected volume is LOST (counted as rejected_unserved). After `retry_rounds` rounds all residual
  re-chosen volume that still exceeds capacity is rationed again and the excess lost.
Demand is conserved: potential = served + behavioural_non_return + rejected_unserved (tested).

Idealised benchmark (NOT a behavioural model): planner-optimal transportation LP that routes all
potential demand within a travel-time threshold to open capacity (optimistic upper reference).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .params import BehaviourParams, FacilityParams, TYPES


def site_capacity(design, fp: FacilityParams):
    """design (n_sites, 2) machine counts -> effective daily capacity per site."""
    return design[:, 0] * fp.capacity_day('auto') + design[:, 1] * fp.capacity_day('manual')


def _open_pairs(case, design, bp):
    n = design.sum(axis=1)
    t = case.travel_minutes(bp)
    m = (n[case.ps] > 0) & np.isfinite(t)
    return np.nonzero(m)[0], t


def choice_probabilities(case, design, bp: BehaviourParams, available=None):
    """Return (pair_idx, prob) for pairs with an open (and available) site, plus per-cell non-return prob."""
    pidx, t = _open_pairs(case, design, bp)
    if available is not None:
        pidx = pidx[available[case.ps[pidx]]]
    ps, pc, tt = case.ps[pidx], case.pc[pidx], t[pidx]
    nc = case.n_cells
    if len(pidx) == 0:
        return pidx, np.zeros(0), np.ones(nc)
    if bp.model == 'decay':
        # nearest open site per cell
        order = np.lexsort((tt, pc))
        first = np.r_[True, pc[order][1:] != pc[order][:-1]]
        sel = order[first]
        prob = np.zeros(len(pidx))
        prob[sel] = bp.p_max * np.exp(-bp.beta * tt[sel])
        nonret = np.ones(nc)
        nonret[pc[sel]] = 1 - prob[sel]
        return pidx, prob, nonret
    if bp.model != 'mnl':
        raise ValueError(f'unknown behaviour model {bp.model}')
    n = design.sum(axis=1).astype(float)
    a = np.array([bp.a_auto, bp.a_manual])
    abar = np.divide(design @ a, n, out=np.zeros(len(n)), where=n > 0)
    V = abar[ps] + bp.theta * np.log(np.maximum(n[ps], 1)) - bp.beta * tt + bp.gamma_pt * np.log1p(case.cells['pt_stops_500m'].values[pc])
    # stable softmax per cell including the outside option V0
    vmax = np.full(nc, bp.v0)
    np.maximum.at(vmax, pc, V)
    ex = np.exp(V - vmax[pc])
    den = np.exp(bp.v0 - vmax)
    np.add.at(den, pc, ex)
    prob = ex / den[pc]
    nonret = np.exp(bp.v0 - vmax) / den
    return pidx, prob, nonret


def simulate(case, design, D, bp: BehaviourParams, fp: FacilityParams):
    """D: (n_cells, M) potential containers/day for M periods. Returns dict of arrays (per period).

    served_site (n_sites, M), served_cell (n_cells, M), intended_cell (n_cells, M) [returns intended before
    capacity], nonreturn_cell, rejected_lost_cell, plus aggregate scalars."""
    design = np.asarray(design)
    D = np.asarray(D, float)
    if D.ndim == 1:
        D = D[:, None]
    nc, M = D.shape
    ns = case.n_sites
    cap = site_capacity(design, fp)
    pidx, prob, nonret = choice_probabilities(case, design, bp)
    served_site = np.zeros((ns, M))
    served_cell = np.zeros((nc, M))
    intended_cell = np.zeros((nc, M))
    lost_cell = np.zeros((nc, M))
    t_all = case.travel_minutes(bp)
    for m in range(M):
        d = D[:, m]
        flow = d[case.pc[pidx]] * prob                      # intended flows on pairs
        np.add.at(intended_cell[:, m], case.pc[pidx], flow)
        remaining_cap = cap.copy()
        cur_pidx, cur_flow = pidx, flow
        for rnd in range(bp.retry_rounds + 1):
            load = np.zeros(ns)
            np.add.at(load, case.ps[cur_pidx], cur_flow)
            ratio = np.ones(ns)
            over = load > remaining_cap + 1e-9
            ratio[over] = np.divide(remaining_cap[over], load[over])
            ok_flow = cur_flow * ratio[case.ps[cur_pidx]]
            np.add.at(served_site[:, m], case.ps[cur_pidx], ok_flow)
            np.add.at(served_cell[:, m], case.pc[cur_pidx], ok_flow)
            remaining_cap = np.maximum(remaining_cap - np.bincount(case.ps[cur_pidx], ok_flow, minlength=ns), 0.0)
            rej = cur_flow - ok_flow
            rej_cell = np.bincount(case.pc[cur_pidx], rej, minlength=nc)
            if rej_cell.sum() <= 1e-9:
                break
            if rnd == bp.retry_rounds:
                lost_cell[:, m] += rej_cell
                break
            retry = rej_cell * bp.retry_share
            lost_cell[:, m] += rej_cell - retry
            avail = remaining_cap > 1e-9
            avail &= design.sum(axis=1) > 0
            if bp.model == 'mnl':
                p2, pr2, nr2 = choice_probabilities(case, design, bp, available=avail)
                f2 = retry[case.pc[p2]] * pr2
                lost_cell[:, m] += retry * nr2 * (retry > 0)     # re-choosers who now give up
                cur_pidx, cur_flow = p2, f2
            else:
                # decay: next-nearest available site, extra deterrence for the additional travel time
                p2, pr2, _ = choice_probabilities(case, design, bp, available=avail)
                sel = pr2 > 0
                p2 = p2[sel]
                tnew = t_all[p2]
                cells2 = case.pc[p2]
                # travel time of the site originally chosen (nearest overall)
                told = np.full(nc, np.inf)
                np.minimum.at(told, case.pc[pidx], t_all[pidx])
                keep = np.exp(-bp.beta * np.maximum(tnew - told[cells2], 0.0))
                f2 = retry[cells2] * keep
                give_up = retry.copy()
                np.subtract.at(give_up, cells2, f2)
                lost_cell[:, m] += np.maximum(give_up, 0.0)
                cur_pidx, cur_flow = p2, f2
            if len(cur_pidx) == 0:
                lost_cell[:, m] += 0.0
                break
    nonreturn_cell = D - intended_cell
    return dict(served_site=served_site, served_cell=served_cell, intended_cell=intended_cell,
                nonreturn_cell=nonreturn_cell, lost_cell=lost_cell, capacity_site=cap, D=D)


def idealized_lp(case, design, D, fp: FacilityParams, bp: BehaviourParams, tau_min=15.0):
    """Optimistic planner benchmark: max sum served s.t. cell supply D_i, site capacity, pairs within
    tau_min travel minutes. Returns served total per period (HiGHS LP)."""
    design = np.asarray(design)
    D = np.asarray(D, float)
    if D.ndim == 1:
        D = D[:, None]
    cap = site_capacity(design, fp)
    t = case.travel_minutes(bp)
    m = (design.sum(axis=1)[case.ps] > 0) & (t <= tau_min)
    pi = np.nonzero(m)[0]
    out = []
    if len(pi) == 0:
        return np.zeros(D.shape[1])
    cells = case.pc[pi]
    sites = case.ps[pi]
    uc, ci = np.unique(cells, return_inverse=True)
    us, si = np.unique(sites, return_inverse=True)
    n = len(pi)
    A = coo_matrix((np.ones(2 * n), (np.r_[ci, len(uc) + si], np.r_[np.arange(n), np.arange(n)])),
                   shape=(len(uc) + len(us), n)).tocsr()
    for k in range(D.shape[1]):
        b = np.r_[D[uc, k], cap[us]]
        r = linprog(-np.ones(n), A_ub=A, b_ub=b, bounds=(0, None), method='highs')
        out.append(-r.fun if r.status == 0 else np.nan)
    return np.array(out)
