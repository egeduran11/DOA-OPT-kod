"""E02 Phase B: saturation condition. Exhaustive verification on random tiny instances.

Claim (Gale 1957 supply-demand theorem / Hall-type condition; proof via max-flow min-cut, see E02_REPORT.md):
For the idealised fractional allocation (cells i with supply D_i, open sites j with capacity C_j, edge i-j iff
travel time finite / <= tau), a flow saturating EVERY site exists iff for every subset T of sites
    sum_{j in T} C_j <= sum_{i in N(T)} D_i,
and more generally  maxflow = sum_j C_j - max_T [ C(T) - D(N(T)) ]^+ .
Checked here: (1) the formula equals the LP max-flow on every instance; (2) for the behavioural mechanisms
(ration_retry = V2 simulate, ca_mnl, full_redistribution) how often sites are NOT saturated although the
idealised condition holds (expected: often - the theorem must not be transferred to behavioural choice).
"""
import itertools, json, sys
import numpy as np
from scipy.optimize import linprog
from doa_opt.v21.allocation import TinyCase, allocate
from doa_opt.v2.params import BehaviourParams, FacilityParams


def maxflow_lp(D, C, E):
    """E: boolean (n_cells, n_sites) adjacency."""
    ii, jj = np.nonzero(E)
    n = len(ii)
    if n == 0:
        return 0.0
    A = np.zeros((len(D) + len(C), n))
    A[ii, np.arange(n)] = 1
    A[len(D) + jj, np.arange(n)] = 1
    r = linprog(-np.ones(n), A_ub=A, b_ub=np.r_[D, C], bounds=(0, None), method='highs')
    return -r.fun


def hall_formula(D, C, E):
    best = 0.0
    S = len(C)
    for k in range(1, S + 1):
        for T in itertools.combinations(range(S), k):
            NT = E[:, list(T)].any(axis=1)
            best = max(best, C[list(T)].sum() - D[NT].sum())
    return C.sum() - best, best <= 1e-9


def main(n_inst=6000, seed=20261203):
    rng = np.random.default_rng(seed)
    fp = FacilityParams()
    stats = dict(n=0, formula_mismatch=0, max_abs_err=0.0, hall_true=0,
                 beh=dict(ration_retry=dict(unsat_given_hall=0, n=0), full_redistribution=dict(unsat_given_hall=0, n=0),
                          ca_mnl=dict(unsat_given_hall=0, n=0)), examples=[])
    for it in range(n_inst):
        nc, ns = rng.integers(2, 6), rng.integers(1, 5)
        t = rng.uniform(0, 30, size=(nc, ns))
        reach = rng.random((nc, ns)) < 0.6
        t[~reach] = np.inf
        D = rng.uniform(0, 3000, nc) * (4.0 if it % 2 else 1.0)   # half the instances demand-rich
        m = rng.integers(0, 3, ns)
        m[m == 0] = 1
        design = np.c_[np.zeros(ns, int), m]                     # manual machines (capacity 1700 each)
        C = m * fp.capacity_day('manual')
        E = np.isfinite(t)
        lp = maxflow_lp(D, C, E)
        f, hall = hall_formula(D, C, E)
        stats['n'] += 1
        err = abs(lp - f)
        stats['max_abs_err'] = max(stats['max_abs_err'], err)
        if err > 1e-6 * max(1, C.sum()):
            stats['formula_mismatch'] += 1
        # behavioural analogue: Hall condition on INTENDED volumes I_i = D_i (1 - P(non-return)) at this design
        pc0, ps0 = np.nonzero(E)
        case0 = TinyCase(pc0, ps0, t[pc0, ps0], nc, ns)
        bp0 = BehaviourParams(model='mnl', beta=float(rng.uniform(0.03, 0.2)), v0=float(rng.uniform(-1, 1)))
        from doa_opt.v2.behaviour import choice_probabilities
        _, _, nonret = choice_probabilities(case0, design, bp0)
        I = D * (1 - nonret)
        _, hall_I = hall_formula(I, C, E)
        # sufficient local condition: every site's zero-congestion intended load >= its capacity
        pidx, prob, _ = choice_probabilities(case0, design, bp0)
        L0 = np.bincount(case0.ps[pidx], D[case0.pc[pidx]] * prob, minlength=ns)
        if np.all(L0 >= C * (1 + 1e-9)):
            for mech in ('ration_retry', 'full_redistribution', 'ca_mnl'):
                r = allocate(mech, case0, design, D[:, None], bp0, fp)
                uns = r['served_site'][:, 0].sum() < C.sum() * (1 - 1e-6)
                k3 = stats.setdefault('beh_given_local_condition', {}).setdefault(mech, dict(n=0, unsat=0))
                k3['n'] += 1; k3['unsat'] += int(uns)
        if hall_I:
            stats.setdefault('hall_intended_true', 0); stats['hall_intended_true'] += 1
            for mech in ('ration_retry', 'full_redistribution', 'ca_mnl'):
                r = allocate(mech, case0, design, D[:, None], bp0, fp)
                uns = r['served_site'][:, 0].sum() < C.sum() * (1 - 1e-6)
                k2 = stats.setdefault('beh_given_hall_intended', {}).setdefault(mech, dict(n=0, unsat=0))
                k2['n'] += 1; k2['unsat'] += int(uns)
        if not hall:
            continue
        stats['hall_true'] += 1
        pc, ps = np.nonzero(E)
        case = TinyCase(pc, ps, t[pc, ps], nc, ns)
        bp = BehaviourParams(model='mnl', beta=float(rng.uniform(0.03, 0.2)), v0=float(rng.uniform(-1, 1)))
        for mech in ('ration_retry', 'full_redistribution', 'ca_mnl'):
            r = allocate(mech, case, design, D[:, None], bp, fp)
            served = r['served_site'][:, 0]
            unsat = served.sum() < C.sum() * (1 - 1e-6)
            stats['beh'][mech]['n'] += 1
            stats['beh'][mech]['unsat_given_hall'] += int(unsat)
            if unsat and len(stats['examples']) < 3 and mech == 'ca_mnl':
                stats['examples'].append(dict(D=D.round(1).tolist(), C=C.tolist(), t=np.where(np.isfinite(t), t.round(2), -1).tolist(),
                                              beta=bp.beta, v0=bp.v0, served=served.round(1).tolist(), mech=mech))
    return stats


if __name__ == '__main__':
    s = main()
    print(json.dumps(s, indent=1))
    if len(sys.argv) > 1:
        open(sys.argv[1], 'w').write(json.dumps(s, indent=1))
