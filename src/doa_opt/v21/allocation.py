"""V2.1 alternative capacity-aware allocation mechanisms (audit, research/V2_1_MATH_AUDIT.md).

V2.0 `behaviour.simulate` (kept unchanged, reference mechanism "ration_retry"):
    proportional rationing at overloaded sites; a share r of rejected volume re-chooses, (1-r) is LOST.
Mechanisms added here (same inputs, same conservation identity D = served + nonreturn + lost):

  ration_retry            V2.0 simulate() as is.
  ration_retry_consistent identical except the decay re-choice deterrence is measured from the previously
                          rejected site (V2.0 measures every round from the original nearest site, so the
                          deterrence compounds over rounds - see audit A3).
  full_redistribution     r = 1 and up to 50 rounds: nobody is lost by rationing itself; losses only via
                          re-choice (MNL non-return option / decay deterrence).
  ca_mnl                  capacity-constrained logit equilibrium (cf. de Palma, Picard & Waddell 2007,
                          J. Urban Econ. 62:204-230): users internalise a site congestion disutility
                          lambda_j >= 0, P(j|i) = exp(V_ij - lambda_j) / (exp(V0) + sum_l exp(V_il - lambda_l)),
                          with load_j <= C_j and lambda_j (C_j - load_j) = 0. Computed as the minimiser of the
                          convex dual  Phi(lambda) = sum_i D_i log(e^V0 + sum_j e^(V_ij - lambda_j)) + sum_j lambda_j C_j.
                          No rationing loss: demand discouraged by congestion appears as (capacity-induced)
                          non-return, reported separately as `congestion_nonreturn`.
  ideal_lp                planner max-flow (behaviour.idealized_lp), served total only; optimistic reference.

Proposition (research/V2_1_MATH_AUDIT.md section 4): under ca_mnl with fixed V0, total served volume is
nondecreasing in every site capacity C_j and in every site utility V_ij. The rationing mechanisms do NOT
have this property (minimal counterexamples in tests/test_v21.py).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..v2.behaviour import simulate, site_capacity, choice_probabilities, idealized_lp
from ..v2.params import BehaviourParams, FacilityParams

MECHANISMS = ('ration_retry', 'ration_retry_consistent', 'full_redistribution', 'ca_mnl')


class TinyCase:
    """Minimal case object (explicit pair list) for exact counterexamples and controlled experiments.
    t: travel minutes per pair (cell pc[k] -> site ps[k])."""

    def __init__(self, pc, ps, t, n_cells, n_sites, pt=None):
        self.pc = np.asarray(pc, int)
        self.ps = np.asarray(ps, int)
        self._t = np.asarray(t, float)
        self._n_cells, self._n_sites = n_cells, n_sites
        self.cells = pd.DataFrame(dict(pt_stops_500m=np.zeros(n_cells) if pt is None else pt))

    n_cells = property(lambda s: s._n_cells)
    n_sites = property(lambda s: s._n_sites)

    def travel_minutes(self, bp, euclid=False):
        return self._t


def _utilities(case, design, bp, pidx, t):
    n = design.sum(axis=1).astype(float)
    a = np.array([bp.a_auto, bp.a_manual])
    abar = np.divide(design @ a, n, out=np.zeros(len(n)), where=n > 0)
    ps, pc = case.ps[pidx], case.pc[pidx]
    return (abar[ps] + bp.theta * np.log(np.maximum(n[ps], 1)) - bp.beta * t[pidx]
            + bp.gamma_pt * np.log1p(case.cells['pt_stops_500m'].values[pc]))


def ca_mnl(case, design, D, bp: BehaviourParams, fp: FacilityParams, tol=1e-10, return_lambda=False):
    """Capacity-constrained MNL equilibrium. D (n_cells, M). Returns the simulate()-style dict."""
    design = np.asarray(design)
    D = np.asarray(D, float)
    D = D[:, None] if D.ndim == 1 else D
    nc, M = D.shape
    ns = case.n_sites
    cap = site_capacity(design, fp)
    t = case.travel_minutes(bp)
    pidx = np.nonzero((design.sum(axis=1)[case.ps] > 0) & np.isfinite(t))[0]
    out = dict(served_site=np.zeros((ns, M)), served_cell=np.zeros((nc, M)), intended_cell=np.zeros((nc, M)),
               lost_cell=np.zeros((nc, M)), congestion_nonreturn_cell=np.zeros((nc, M)), capacity_site=cap, D=D,
               lam=np.zeros((ns, M)))
    if len(pidx) == 0:
        out['nonreturn_cell'] = D.copy()
        return out
    V = _utilities(case, design, bp, pidx, t)
    ps, pc = case.ps[pidx], case.pc[pidx]
    us, sj = np.unique(ps, return_inverse=True)           # active sites
    C = cap[us]
    for m in range(M):
        d = D[:, m]

        def probs(lam):
            u = V - lam[sj]
            vmax = np.full(nc, bp.v0)
            np.maximum.at(vmax, pc, u)
            ex = np.exp(u - vmax[pc])
            den = np.exp(bp.v0 - vmax)
            np.add.at(den, pc, ex)
            return ex / den[pc], den, vmax

        def f(lam):
            p, den, vmax = probs(lam)
            load = np.bincount(sj, d[pc] * p, minlength=len(us))
            val = float((d * (np.log(den) + vmax)).sum() + lam @ C)
            return val, C - load

        r = minimize(f, np.zeros(len(us)), jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(us),
                     options=dict(maxiter=5000, ftol=1e-15, gtol=tol * max(1.0, d.sum())))
        lam = r.x
        p, _, _ = probs(lam)
        p0, _, _ = probs(np.zeros(len(us)))
        flow = d[pc] * p
        load = np.bincount(sj, flow, minlength=len(us))
        # numerical feasibility: scale down any residual overload (reported, should be ~1e-8 relative)
        sc = np.minimum(1.0, np.divide(C, load, out=np.ones_like(C), where=load > 0))
        flow_ok = flow * sc[sj]
        out['served_site'][us, m] = np.bincount(sj, flow_ok, minlength=len(us))
        out['served_cell'][:, m] = np.bincount(pc, flow_ok, minlength=nc)
        out['intended_cell'][:, m] = np.bincount(pc, flow, minlength=nc)     # = served up to the residual
        out['lost_cell'][:, m] = out['intended_cell'][:, m] - out['served_cell'][:, m]
        out['congestion_nonreturn_cell'][:, m] = np.bincount(pc, d[pc] * (p0 - p), minlength=nc)
        out['lam'][us, m] = lam
    out['nonreturn_cell'] = D - out['intended_cell']
    return out


def _ration_retry_consistent(case, design, D, bp, fp, rounds=None, share=None):
    """V2.0 rationing/retry, with decay deterrence measured from the previously chosen site."""
    design = np.asarray(design)
    D = np.asarray(D, float)
    D = D[:, None] if D.ndim == 1 else D
    nc, M = D.shape
    ns = case.n_sites
    rounds = bp.retry_rounds if rounds is None else rounds
    share = bp.retry_share if share is None else share
    cap = site_capacity(design, fp)
    pidx, prob, _ = choice_probabilities(case, design, bp)
    t_all = case.travel_minutes(bp)
    res = {k: np.zeros((nc, M)) for k in ('served_cell', 'intended_cell', 'lost_cell')}
    served_site = np.zeros((ns, M))
    for m in range(M):
        d = D[:, m]
        flow = d[case.pc[pidx]] * prob
        np.add.at(res['intended_cell'][:, m], case.pc[pidx], flow)
        rem = cap.copy()
        cur_p, cur_f = pidx, flow
        for rnd in range(rounds + 1):
            load = np.bincount(case.ps[cur_p], cur_f, minlength=ns)
            ratio = np.ones(ns)
            over = load > rem + 1e-9
            ratio[over] = rem[over] / load[over]
            ok = cur_f * ratio[case.ps[cur_p]]
            np.add.at(served_site[:, m], case.ps[cur_p], ok)
            np.add.at(res['served_cell'][:, m], case.pc[cur_p], ok)
            rem = np.maximum(rem - np.bincount(case.ps[cur_p], ok, minlength=ns), 0.0)
            rej = cur_f - ok
            rej_cell = np.bincount(case.pc[cur_p], rej, minlength=nc)
            if rej_cell.sum() <= 1e-9:
                break
            if rnd == rounds:
                res['lost_cell'][:, m] += rej_cell
                break
            retry = rej_cell * share
            res['lost_cell'][:, m] += rej_cell - retry
            avail = (rem > 1e-9) & (design.sum(axis=1) > 0)
            p2, pr2, nr2 = choice_probabilities(case, design, bp, available=avail)
            if bp.model == 'mnl':
                cur_f = retry[case.pc[p2]] * pr2
                res['lost_cell'][:, m] += retry * nr2 * (retry > 0)
                cur_p = p2
            else:
                sel = pr2 > 0
                p2 = p2[sel]
                cells2 = case.pc[p2]
                # time of the site each cell was just rejected from (rejected-volume-weighted)
                tw = np.bincount(case.pc[cur_p], rej * t_all[cur_p], minlength=nc)
                told = np.divide(tw, rej_cell, out=np.zeros(nc), where=rej_cell > 0)
                keep = np.exp(-bp.beta * np.maximum(t_all[p2] - told[cells2], 0.0))
                f2 = retry[cells2] * keep
                give = retry.copy()
                np.subtract.at(give, cells2, f2)
                res['lost_cell'][:, m] += np.maximum(give, 0.0)
                cur_p, cur_f = p2, f2
            if len(cur_p) == 0:          # no site with spare capacity: the whole retry volume was booked as lost
                break
    res['served_site'] = served_site
    res['nonreturn_cell'] = D - res['intended_cell']
    res['capacity_site'] = cap
    res['D'] = D
    return res


def allocate(mechanism, case, design, D, bp: BehaviourParams, fp: FacilityParams):
    if mechanism == 'ration_retry':
        return simulate(case, design, D, bp, fp)
    if mechanism == 'ration_retry_consistent':
        return _ration_retry_consistent(case, design, D, bp, fp)
    if mechanism == 'full_redistribution':
        return _ration_retry_consistent(case, design, D, bp, fp, rounds=50, share=1.0)
    if mechanism == 'ca_mnl':
        if bp.model != 'mnl':
            raise ValueError('ca_mnl requires the MNL formulation')
        return ca_mnl(case, design, D, bp, fp)
    raise ValueError(mechanism)


def served_total(mechanism, case, design, D, bp, fp, w=None):
    """Total served over periods. D is per DAY (capacities are per day); w = days per period (default 1)."""
    D = np.asarray(D, float)
    D = D[:, None] if D.ndim == 1 else D
    w = np.ones(D.shape[1]) if w is None else np.asarray(w, float)
    if mechanism == 'ideal_lp':
        return float(np.sum(idealized_lp(case, design, D, fp, bp, tau_min=np.inf) * w))
    return float((allocate(mechanism, case, design, D, bp, fp)['served_cell'].sum(axis=0) * w).sum())


def gap_decomposition(r, w=None):
    """Decompose potential D into served + behavioural non-return + capacity-global loss + spatial/rationing loss
    (per period, then summed). Behavioural non-return = D - intended. Of the rejected volume L = intended - served,
    max(intended - C, 0) could not be served by ANY allocation of the intending users to the installed capacity
    (aggregate shortage); the remainder L - max(I - C, 0) >= 0 was lost although total capacity sufficed
    (spatial / rationing mismatch)."""
    w = np.ones(r['D'].shape[1]) if w is None else np.asarray(w, float)
    D = r['D'].sum(axis=0)
    I = r['intended_cell'].sum(axis=0)
    Q = r['served_cell'].sum(axis=0)
    C = r['capacity_site'].sum()                      # per day, same for every period
    L = I - Q
    Lg = np.maximum(I - C, 0.0)
    cn = r.get('congestion_nonreturn_cell')
    cn = cn.sum(axis=0) if cn is not None else np.zeros_like(D)
    return dict(potential=float(D @ w), served=float(Q @ w), behavioural_nonreturn=float((D - I) @ w),
                congestion_nonreturn=float(cn @ w), lost_aggregate_shortage=float(Lg @ w),
                lost_spatial_mismatch=float((L - Lg) @ w), capacity=float(C * w.sum()))
