"""E02 Phase A (+ exact parts of Phase E): capacity-purchase MILP and accessibility-extremal MILPs.

K*(B) = max sum_j (C_a xa_j + C_m xm_j)
  s.t. 0.2 y_j + 0.3 z_j + (1.15) xa_j + (0.65) xm_j summed <= B           [= evaluate.design_cost for greenfield]
       xa_j + xm_j <= M_j y_j,  xa_j <= M_j z_j,  z_j <= y_j,  type eligibility,  integers / binaries.
(site cost = manual site cost 0.2 + 0.3 surcharge if the site holds an automated machine, exactly as design_cost.)

Accessibility-extremal problems over the capacity level set {K(S) >= (1-delta) K*}:
  A_max(delta) = max sum_i pop_i w_i,  w_i <= sum_{j in N15(i)} y_j,  w_i <= 1
  A_min(delta) = min sum_i pop_i w_i,  w_i >= y_j for every j in N15(i)
Because Q(S) <= K(S) for every design and every allocation mechanism, {Q >= (1-delta)Q*} is contained in
{K >= (1-delta)K*} whenever Q* = K*. Hence A_max(delta) is an UPPER bound on the best accessibility among
near-Q-optimal designs and A_min a LOWER bound; each bound is ATTAINED (exact) if its MILP design is verified by
simulation to reach Q >= (1-delta) Q*.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, vstack, csr_matrix, hstack, identity

from doa_opt.v2.params import FacilityParams, BehaviourParams


def _blocks(case, fp):
    n = case.n_sites
    M = case.sites.max_machines.values.astype(float)
    ea = case.sites.auto_eligible.values & fp.allow_auto
    em = case.sites.manual_eligible.values & fp.allow_manual
    return n, M, ea, em


def _cap_cost_constraints(case, fp, budget, nvar_extra=0):
    """Variable order: y (n), z (n), xa (n), xm (n), then nvar_extra extra variables."""
    n, M, ea, em = _blocks(case, fp)
    N = 4 * n + nvar_extra
    I = np.arange(n)
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    # xa + xm - M y <= 0
    for (c, v) in ((2 * n + I, 1.0), (3 * n + I, 1.0), (I, -M)):
        rows.append(r + I); cols.append(c); vals.append(np.broadcast_to(v, n))
    lo.append(np.full(n, -np.inf)); hi.append(np.zeros(n)); r += n
    # xa - M z <= 0
    rows += [r + I, r + I]; cols += [2 * n + I, n + I]; vals += [np.ones(n), -M]
    lo.append(np.full(n, -np.inf)); hi.append(np.zeros(n)); r += n
    # z - y <= 0
    rows += [r + I, r + I]; cols += [n + I, I]; vals += [np.ones(n), -np.ones(n)]
    lo.append(np.full(n, -np.inf)); hi.append(np.zeros(n)); r += n
    # budget
    sa, sm = fp.site_cost['auto'], fp.site_cost['manual']
    ca, cm = fp.new_machine_cost('auto'), fp.new_machine_cost('manual')
    rows += [np.full(n, r)] * 4; cols += [I, n + I, 2 * n + I, 3 * n + I]
    vals += [np.full(n, sm), np.full(n, sa - sm), np.full(n, ca), np.full(n, cm)]
    lo.append([-np.inf]); hi.append([budget]); r += 1
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, N)).tocsr()
    lb = np.zeros(N); ub = np.full(N, np.inf)
    ub[:2 * n] = 1
    ub[2 * n:3 * n] = np.where(ea, M, 0)
    ub[3 * n:4 * n] = np.where(em, M, 0)
    return A, np.concatenate(lo), np.concatenate(hi), lb, ub, N


def capacity_vector(fp, n):
    return np.r_[np.zeros(2 * n), np.full(n, fp.capacity_day('auto')), np.full(n, fp.capacity_day('manual'))]


def design_from(x, n):
    xa = np.round(x[2 * n:3 * n]).astype(int); xm = np.round(x[3 * n:4 * n]).astype(int)
    return np.c_[xa, xm]


def solve_kstar(case, fp, budget, time_limit=300):
    A, lo, hi, lb, ub, N = _cap_cost_constraints(case, fp, budget)
    n = case.n_sites
    cvec = capacity_vector(fp, n)
    t0 = time.perf_counter()
    r = milp(-cvec, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(N), bounds=Bounds(lb, ub),
             options=dict(time_limit=time_limit, mip_rel_gap=0))
    return dict(K=-r.fun, bound=-r.mip_dual_bound, status=r.status, proven=r.status == 0, design=design_from(r.x, n),
                runtime=time.perf_counter() - t0)


def coverage_pairs(case, tau=15.0):
    t = case.travel_minutes(BehaviourParams(mode='walk'))
    m = t <= tau
    return case.pc[m], case.ps[m]


def solve_access(case, fp, budget, Kmin, sense='max', tau=15.0, time_limit=600, mip_gap=1e-6, sep_m=0.0):
    """max/min covered residents subject to capacity >= Kmin (per day) and budget."""
    n, nc = case.n_sites, case.n_cells
    A, lo, hi, lb, ub, N = _cap_cost_constraints(case, fp, budget, nvar_extra=nc)
    pop = case.cells['pop'].values
    pc, ps = coverage_pairs(case, tau)
    cvec = capacity_vector(fp, n)
    capc = csr_matrix(np.r_[cvec, np.zeros(nc)][None, :])
    W = 4 * n + np.arange(nc)
    if sense == 'max':
        # w_i - sum_j y_j <= 0
        rows = np.r_[np.arange(nc), pc]; cols = np.r_[W, ps]; vals = np.r_[np.ones(nc), -np.ones(len(pc))]
        C2 = coo_matrix((vals, (rows, cols)), shape=(nc, N)).tocsr(); lo2 = np.full(nc, -np.inf); hi2 = np.zeros(nc)
        obj = np.r_[np.zeros(4 * n), -pop]
    else:
        # y_j - w_i <= 0 for each pair
        k = len(pc)
        rows = np.r_[np.arange(k), np.arange(k)]; cols = np.r_[ps, W[pc]]; vals = np.r_[np.ones(k), -np.ones(k)]
        C2 = coo_matrix((vals, (rows, cols)), shape=(k, N)).tocsr(); lo2 = np.full(k, -np.inf); hi2 = np.zeros(k)
        obj = np.r_[np.zeros(4 * n), pop]
    ub2 = ub.copy(); ub2[4 * n:] = 1
    integ = np.r_[np.ones(4 * n), np.zeros(nc)]
    cons = [LinearConstraint(A, lo, hi), LinearConstraint(C2, lo2, hi2), LinearConstraint(capc, [Kmin - 1e-6], [np.inf])]
    if sep_m > 0:      # minimum separation between open sites (used only to search for SATURATED low-access designs)
        from scipy.spatial import cKDTree
        xy = case.sites[['x', 'y']].values
        pr = np.array(sorted(cKDTree(xy).query_pairs(sep_m)))
        if len(pr):
            k = len(pr)
            S = coo_matrix((np.ones(2 * k), (np.r_[np.arange(k), np.arange(k)], np.r_[pr[:, 0], pr[:, 1]])), shape=(k, N)).tocsr()
            cons.append(LinearConstraint(S, np.full(k, -np.inf), np.ones(k)))
    t0 = time.perf_counter()
    r = milp(obj, constraints=cons, integrality=integ, bounds=Bounds(lb, ub2),
             options=dict(time_limit=time_limit, mip_rel_gap=mip_gap))
    if r.x is None:
        return dict(status=r.status, proven=False, design=None, runtime=time.perf_counter() - t0)
    val = abs(r.fun) / pop.sum()
    bnd = abs(r.mip_dual_bound) / pop.sum()
    return dict(PA_milp=val, PA_bound=bnd, status=r.status, proven=r.status == 0, design=design_from(r.x, n),
                runtime=time.perf_counter() - t0, gap=getattr(r, 'mip_gap', None))
