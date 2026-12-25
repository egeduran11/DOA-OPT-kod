"""E05 Phases C-G (+I): exact multi-period synthetic experiments (A-SABIO). Configuration in E05_PREREGISTRATION.json.

Per instance every slot-feasible design is enumerated and evaluated once (SAA-mixed, n=8 training scenarios,
12 months, fsum). Exact quantities on the lattice of designs (T >= S elementwise = all installed machines kept):
  ext(S, L)   = max {F(T): T >= S, Crel(T) <= L}        (layered DP, "supmax")
  F*(L)       = ext(S0, L)
  ER(S, L)    = (F*(L) - ext(S, L)) / F*(L)              (0 if F*(L) = 0)
  PI(path)    = perfect-information optimum of sum_t F(S_t)
  EX          = optimal nonanticipative policy on the 5-path tree (uniform probabilities, w_t = 1)
  EXmmr       = nonanticipative policy minimising the worst relative regret vs PI over the 5 paths
Run: PYTHONPATH=src:scripts/collab python3 scripts/collab/e05_dyn.py OUT workers
"""
import itertools, json, math, sys, time, traceback
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import e02_kstar_dp as KD
from doa_opt.v2.synthetic import synthetic_case
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import site_capacity
from doa_opt.v2.params import FacilityParams, DemandParams
from e03_saa import M12
from e04_algos import StableObjective, _limits
from e05_algos import g4_ext, g1_ext, g2_ext, p6_ext, sub_of, bundle_greedy
from f04_budget import stress_path

KD.UNIT = 0.005
FC = (0.0, 0.1, 0.3, 0.6, 1.0)
REG = {'scarcity': (0.20, 80_000, 24_000), 'transition': (0.45, 30_000, 9_000), 'access': (1.00, 12_000, 4_000)}
TRAIN = E.sample_scenarios(31001, 16)[:8]
SHIFT = [dict(s, dp=replace(s['dp'], alpha=s['dp'].alpha * 1.4)) for s in TRAIN]
PATHS = {'none': (20, 0, 0), 'gradual': (20, 10, 10), 'early': (20, 60, 0), 'late': (20, 0, 60), 'irregular': (20, 5, 55)}
FUT = (25, 30, 40, 80)
DELTAS = (0.0, 0.01, 0.025, 0.05, 0.10)
D_PRIMARY = 0.025
TINY = 0.325                      # raw units: half of a new manual machine (0.65)


def dev_paths(s):
    return {'tiny': (20 * s, TINY, TINY), 'big': (20 * s, 120 * s, 0.0), 'drip': tuple(x * s for x in (20, 5, 5, 5, 5))}


GEN_BASE, GEN_CYCLE = 50001, None   # F04 pre-check: confirmation runs set base/cycle; defaults reproduce E05 exactly
STRESS = {}        # F04: policy-dependent withdrawal paths, outside the probability set (see f04_budget.py)
CONFIRM = False    # F04: adds the matched myopic comparator P2m (H6)


def make(seed):
    i = seed - GEN_BASE
    if GEN_CYCLE:
        i %= GEN_CYCLE
    rng = np.random.default_rng(seed)
    regime = list(REG)[i // 20]
    kappa, up, rp = REG[regime]
    fc = FC[i % 5]
    pattern = 'clustered' if (i % 10) < 5 else 'dispersed'
    stratum = 'type' if (i % 20) >= 15 else 'manual'
    nv = 1 if (pattern == 'clustered' or stratum == 'type') else 2
    us = 5 if stratum == 'manual' else 4
    c = synthetic_case(seed=seed, urban_pop=up, rural_pop=rp, n_villages=nv, urban_radius_km=1.0 if pattern == 'clustered' else 3.0,
                       region_km=12.0, urban_sites=us, village_sites=1, incumbent_urban=0, site_limit_urban=3, site_limit_rural=1)
    s = c.sites.copy()
    s['max_machines'] = rng.integers(1, 4 if stratum == 'manual' else 3, len(s))
    s['auto_eligible'] = (stratum == 'type')
    c.sites = s
    f = round(fc * 0.65, 3)
    fp = replace(FacilityParams(allow_auto=(stratum == 'type')), site_cost={'auto': round(f + 0.3, 3), 'manual': f})
    D = float(c.demand(DemandParams()).sum(axis=0).mean())
    B = 0.05
    while True:
        K, _ = KD.kstar(c, fp, B)
        if K >= kappa * D - 1e-9 or B > 40:
            break
        B = round(B + 0.05, 2)
    lim = s.max_machines.values
    j0 = int(np.lexsort((np.arange(len(lim)), -lim))[0])     # incumbent rule: largest slot limit, lowest index
    return c, fp, B, dict(seed=seed, regime=regime, stratum=stratum, pattern=pattern, kappa0_target=kappa, fc=fc, f=f, B0=B,
                          s=B / 20, D_day=D, K0_day=K, kappa0=K / D, n_sites=c.n_sites, limits=lim.tolist(), incumbent_site=j0)


class Lattice:
    def __init__(self, c, fp, stratum, Fobj):
        n = c.n_sites; lim = c.sites.max_machines.values
        if stratum == 'manual':
            it = (np.c_[np.zeros(n, int), np.array(x)] for x in itertools.product(*[range(l + 1) for l in lim]))
        else:
            per = [[(a, m) for a in range(l + 1) for m in range(l + 1 - a)] for l in lim]
            it = (np.array(x) for x in itertools.product(*per))
        self.D = np.array(list(it), dtype=np.int16)
        self.N = len(self.D)
        self.key = {d.tobytes(): i for i, d in enumerate(self.D)}
        self.C = np.array([E.design_cost(c, d, fp) for d in self.D])
        self.F = np.array([Fobj(d) for d in self.D])
        self.K = np.array([float(site_capacity(d, fp).sum()) for d in self.D])
        lim_, ea, em = _limits(c, fp)
        nb = np.full((self.N, 2 * n), -1)
        for i, d in enumerate(self.D):
            for j in range(n):
                if d[j].sum() >= lim_[j]:
                    continue
                for k in (0, 1):
                    if (k == 0 and not ea[j]) or (k == 1 and not em[j]):
                        continue
                    e = d.copy(); e[j, k] += 1
                    nb[i, 2 * j + k] = self.key.get(e.tobytes(), -1)
        self.nb = nb
        tot = self.D.reshape(self.N, -1).sum(1)
        self.layers = [np.nonzero(tot == m)[0] for m in range(tot.max(), -1, -1)]

    def idx(self, d):
        return self.key[np.asarray(d, dtype=np.int16).tobytes()]


class Universe:
    """designs T >= S0, costs relative to S0."""
    def __init__(self, L, S0):
        self.L = L
        self.root = L.idx(S0)
        self.inU = np.all(L.D >= L.D[self.root], axis=(1, 2))
        self.Crel = L.C - L.C[self.root]
        self._ext = {}

    def supmax(self, g, lev):
        L = self.L
        r = np.full(L.N, -np.inf)
        own = np.where(self.inU & (self.Crel <= lev + 1e-9), g, -np.inf)
        for lay in L.layers:
            nbv = L.nb[lay]
            m = np.where(nbv >= 0, r[np.maximum(nbv, 0)], -np.inf).max(axis=1) if nbv.shape[1] else np.full(len(lay), -np.inf)
            r[lay] = np.maximum(own[lay], m)
        return r

    def ext(self, lev):
        k = round(lev, 9)
        if k not in self._ext:
            self._ext[k] = self.supmax(self.L.F, lev)
        return self._ext[k]

    def Fstar(self, lev):
        return float(self.ext(lev)[self.root])

    def ER(self, i, lev):
        fs = self.Fstar(lev)
        return 0.0 if fs <= 0 else (fs - float(self.ext(lev)[i])) / fs

    def best_ext(self, i, lev, g=None):
        L = self.L; g = L.F if g is None else g
        m = self.inU & np.all(L.D >= L.D[i], axis=(1, 2)) & (self.Crel <= lev + 1e-9)
        cand = np.nonzero(m)[0]
        gv = g[cand]; best = gv.max()
        cand = cand[gv >= best]
        return int(cand[np.lexsort((cand, self.Crel[cand]))[0]])


def run_variant(c, fp, meta, L, S0, objF):
    U = Universe(L, S0)
    s = meta['s']; B0 = 20 * s
    C0 = float(L.C[U.root])
    lev = lambda u: u * s
    F = L.F
    out = dict()
    # ---------- Phase C/E: expansion regret ----------
    pres = np.nonzero(U.inU & (U.Crel <= B0 + 1e-9))[0]
    Fs0 = U.Fstar(B0)
    star = U.best_ext(U.root, B0)
    opt_set = pres[F[pres] >= Fs0 * (1 - 1e-12)]
    ERf = {i: max(U.ER(i, lev(b)) for b in FUT) for i in pres}
    out['Fstar'] = {str(b): U.Fstar(lev(b)) for b in (20,) + FUT}
    out['n_present_optima'] = int(len(opt_set))
    out['ER_star'] = {str(b): U.ER(star, lev(b)) for b in FUT}
    out['ER_star_best_of_optima'] = {str(b): min(U.ER(i, lev(b)) for i in opt_set) for b in FUT}
    out['E1_zero_cost_compatible'] = bool(min(ERf[i] for i in opt_set) <= 1e-12)
    out['E1_tiebroken_star_compatible'] = bool(ERf[star] <= 1e-12)
    pfc, choice = {}, {}
    for dl in DELTAS:
        A = [i for i in pres if F[i] >= (1 - dl) * Fs0 - 1e-12]
        best = min(A, key=lambda i: (ERf[i], -F[i], U.Crel[i], i))
        pfc[str(dl)] = ERf[best]; choice[dl] = best
    out['PFC'] = pfc
    out['PFC_monotone'] = all(pfc[str(DELTAS[k + 1])] <= pfc[str(DELTAS[k])] + 1e-15 for k in range(len(DELTAS) - 1))
    out['P4x_present_loss'] = {str(dl): (Fs0 - F[choice[dl]]) / Fs0 if Fs0 > 0 else 0.0 for dl in DELTAS}
    # sensitivity of the best initial network to the future-budget set (E3.5)
    sets = {'25': (25,), '40': (40,), '80': (80,), 'all': FUT}
    out['argmin_by_set'] = {k: int(min([i for i in pres if F[i] >= (1 - D_PRIMARY) * Fs0 - 1e-12], key=lambda i: (max(U.ER(i, lev(b)) for b in v), -F[i], U.Crel[i], i))) for k, v in sets.items()}
    # ---------- E4: capacity bounds on ER ----------
    bnd = []
    for b in FUT:
        Lb = lev(b)
        Kst = float(U.supmax(L.K, Lb)[U.root])
        Kx = float(U.supmax(L.K, Lb)[star])
        tc = U.best_ext(star, Lb, g=L.K + 1e-9 * F / max(F.max(), 1))
        er = U.ER(star, Lb)
        ub = 1 - F[tc] / (365 * Kst) if Kst > 0 else 0.0
        lb = 1 - 365 * Kx / U.Fstar(Lb) if U.Fstar(Lb) > 0 else 0.0
        bnd.append(dict(B=b, ER=er, ub=ub, lb=max(lb, 0.0), valid=bool(lb - 1e-9 <= er <= ub + 1e-9), width=ub - max(lb, 0.0)))
    out['ER_bounds'] = bnd
    # ---------- Phase G: exact PI, EX, EXmmr on the 5-path tree ----------
    Bc = {p: np.cumsum(v) * s for p, v in PATHS.items()}
    PI = {}
    for p in PATHS:
        V3 = U.ext(Bc[p][2]); h = F + V3; W = U.supmax(h, Bc[p][1])
        PI[p] = float((F + W)[pres].max())
    groups = {}
    for p, v in PATHS.items():
        groups.setdefault(v[1], []).append(p)
    W = {}
    for b2, ps in groups.items():
        h = F + np.mean([U.ext(Bc[p][2]) for p in ps], axis=0)
        W[b2] = (h, U.supmax(h, Bc[ps[0]][1]))
    V1 = F + sum(len(ps) / len(PATHS) * W[b2][1] for b2, ps in groups.items())   # uniform over the declared path set (was /5 with 5 paths)
    s1 = int(pres[np.lexsort((pres, U.Crel[pres], -V1[pres]))[0]])
    EXpol = {}
    for b2, ps in groups.items():
        s2 = U.best_ext(s1, Bc[ps[0]][1], g=W[b2][0])
        for p in ps:
            EXpol[p] = [s1, s2, U.best_ext(s2, Bc[p][2])]
    out['EX_value'] = float(V1[s1])
    # minimax relative regret (exact, enumeration over S1 and group decisions)
    best_mmr = (np.inf, None)
    ext3 = {p: U.ext(Bc[p][2]) for p in PATHS}
    for i in pres:
        worst, pol = 0.0, {}
        for b2, ps in groups.items():
            m = U.inU & np.all(L.D >= L.D[i], axis=(1, 2)) & (U.Crel <= Bc[ps[0]][1] + 1e-9)
            cand = np.nonzero(m)[0]
            reg = np.max([(PI[p] - F[i] - F[cand] - ext3[p][cand]) / PI[p] for p in ps], axis=0)
            k = cand[np.lexsort((cand, U.Crel[cand], reg))[0]]
            worst = max(worst, float(reg.min()))
            for p in ps:
                pol[p] = [int(i), int(k), U.best_ext(int(k), Bc[p][2])]
            if worst >= best_mmr[0]:
                break
        if worst < best_mmr[0] - 1e-15:
            best_mmr = (worst, pol)
    out['EXmmr_worst_regret'] = best_mmr[0]
    # ---------- heuristic and reference policies (nonanticipative by construction) ----------
    class Counted:
        def __init__(self): self.seen = set()
        def __call__(self, d):
            k = np.asarray(d, dtype=np.int16).tobytes(); self.seen.add(k); return float(F[L.key[k]])
        @property
        def n_eval(self): return len(self.seen)

    def tot(Bcum):
        return C0 + Bcum

    allpaths = dict({p: tuple(x * s for x in v) for p, v in PATHS.items()}, **dev_paths(s))
    main_future = {p: tuple(x * s for x in v) for p, v in PATHS.items()}

    def ext_myo(S, Bcum, o):
        i = U.best_ext(L.idx(S), Bcum); return L.D[i].astype(int)

    _pool = {}

    def p4h_first(o):
        S = L.D[U.root].astype(int)
        T = {b: g4_ext(c, fp, tot(lev(b)), o, S) for b in FUT}
        pool = [g4_ext(c, fp, tot(B0), o, S), p6_ext(c, fp, tot(B0), o, S)] + [sub_of(c, fp, tot(B0), o, S, T[b]) for b in FUT]
        uniq = {}
        for d in pool: uniq[d.tobytes()] = d
        pool = list(uniq.values())
        Fnow = max(o(d) for d in pool)
        A = [d for d in pool if o(d) >= (1 - D_PRIMARY) * Fnow - 1e-12]
        X = {b: [g2_ext(c, fp, tot(lev(b)), o, d) for d in A] for b in FUT}
        Fh = {b: max([o(T[b])] + [o(x) for x in X[b]]) for b in FUT}
        sc = [max((Fh[b] - o(X[b][k])) / Fh[b] if Fh[b] > 0 else 0.0 for b in FUT) for k in range(len(A))]
        k = min(range(len(A)), key=lambda k: (sc[k], -o(A[k]), E.design_cost(c, A[k], fp), A[k].tobytes()))
        _pool['A'] = A
        return A[k]

    def p5_step(S, t, hist, Bcum, o):
        # future increments of main paths consistent with the observed history (else all main paths)
        cons = [v for v in main_future.values() if len(v) > t + 1 and np.allclose(v[:t + 1], hist[:t + 1])]
        if not cons:
            cons = [v for v in main_future.values() if len(v) > t + 1]
        fut = [v[t + 1:] for v in cons]
        if not fut:
            return g4_ext(c, fp, tot(Bcum), o, S)
        cands = [g4_ext(c, fp, tot(Bcum), o, S), S.copy()]
        for f in {tuple(f) for f in fut}:
            if sum(f) > 0:
                cands.append(sub_of(c, fp, tot(Bcum), o, S, g4_ext(c, fp, tot(Bcum + sum(f)), o, S)))
        uniq = {}
        for d in cands: uniq[d.tobytes()] = d
        best = None
        for d in uniq.values():
            val = o(d)
            for f in fut:
                cur, b = d, Bcum
                for inc in f:
                    b += inc; cur = g2_ext(c, fp, tot(b), o, cur); val += o(cur) / len(fut)
            key = (val, o(d), -E.design_cost(c, d, fp))
            if best is None or key > best[0]:
                best = (key, d)
        return best[1]

    pols = {
        'P1': lambda S, t, h, B, o: g1_ext(c, fp, tot(B), o, S),
        'P2': lambda S, t, h, B, o: g4_ext(c, fp, tot(B), o, S),
        'P6': lambda S, t, h, B, o: p6_ext(c, fp, tot(B), o, S),
        'MYO': lambda S, t, h, B, o: ext_myo(S, B, o),
        'P5': p5_step,
    }
    # P3: predefined nested order = bundle-greedy trajectory at 80 s (prefix rule)
    o3 = Counted()
    _, inf3 = bundle_greedy(c, fp, tot(lev(80)), o3, L.D[U.root].astype(int))
    order = [(x['site'], x['da'], x['dm']) for x in inf3['trace']]

    def p3(S, t, h, B, o, _st={}):
        d = L.D[U.root].astype(int).copy()
        for (j, da, dm) in order:
            nd = d.copy(); nd[j, 0] += da; nd[j, 1] += dm
            if E.design_cost(c, nd, fp) > tot(B) + 1e-9:
                break
            d = nd
        return np.maximum(d, S)
    pols['P3'] = p3
    o4 = Counted(); first4 = p4h_first(o4)
    pols['P4'] = lambda S, t, h, B, o: first4.copy() if t == 0 else g4_ext(c, fp, tot(B), o, S)
    for dl in DELTAS:
        pols[f'P4x_{dl}'] = (lambda dl_: (lambda S, t, h, B, o: L.D[choice[dl_]].astype(int) if t == 0 else ext_myo(S, B, o)))(dl)
    res = {}
    o2m = None
    if CONFIRM:
        # H6 matched comparator: same initial candidate pool (built with the same future-budget information and the
        # same evaluations as P4), first stage = best PRESENT value in that pool, then the same myopic extension.
        A = _pool['A']
        first2m = max(A, key=lambda d: (o4(d), -E.design_cost(c, d, fp), d.tobytes()))
        o2m = Counted(); o2m.seen = set(o4.seen)
        pols['P2m'] = lambda S, t, h, B, o: first2m.copy() if t == 0 else g4_ext(c, fp, tot(B), o, S)
        out['P2m_first'] = first2m.tolist()
    realized = {}
    for name, pol in pols.items():
        o = o4 if name == 'P4' else (o3 if name == 'P3' else (o2m if name == 'P2m' else Counted()))
        rp = {}
        for p, incs in allpaths.items():
            S = L.D[U.root].astype(int); B = 0.0; seq = []
            for t, inc in enumerate(incs):
                B += inc
                S = np.maximum(pol(S, t, incs, B, o), S)
                seq.append(S.copy())
            rp[p] = seq
        for p, spec in STRESS.items():
            seq, rinc, status = stress_path(spec, s, C0, lambda d: E.design_cost(c, d, fp), pol, L.D[U.root].astype(int), o)
            realized[(name, p)] = (rinc, status)
            if seq:
                rp[p] = seq
        res[name] = (rp, o.n_eval)
    for name, pol in (('EX', EXpol), ('EXmmr', best_mmr[1]), ('PI', None)):
        rp = {}
        for p in PATHS:
            if name == 'PI':
                V3 = U.ext(Bc[p][2]); h = F + V3; Wp = U.supmax(h, Bc[p][1])
                a = int(pres[np.lexsort((pres, U.Crel[pres], -(F + Wp)[pres]))[0]])
                b_ = U.best_ext(a, Bc[p][1], g=h); c_ = U.best_ext(b_, Bc[p][2])
                rp[p] = [L.D[x].astype(int) for x in (a, b_, c_)]
            else:
                rp[p] = [L.D[x].astype(int) for x in pol[p]]
        res[name] = (rp, None)
    # ---------- metrics ----------
    shiftobj = StableObjective(c, fp, SHIFT, M12)
    met = {}
    for name, (rp, nev) in res.items():
        m = dict(evaluations=nev, paths={})
        for p, seq in rp.items():
            ids = [L.idx(x) for x in seq]
            incs = allpaths[p] if p in allpaths else realized[(name, p)][0]; Bcum = np.cumsum(incs)
            cum = float(sum(F[i] for i in ids))
            fin = ids[-1]; BT = float(Bcum[-1])
            ok_budget = all(U.Crel[i] <= Bcum[t] + 1e-9 for t, i in enumerate(ids))
            mono = all(np.all(L.D[ids[t + 1]] >= L.D[ids[t]]) for t in range(len(ids) - 1))
            r = dict(F=[float(F[i]) for i in ids], cum=cum, init=float(F[ids[0]]), final=float(F[fin]), unspent=BT - float(U.Crel[fin]),
                     feasible=bool(ok_budget and mono), machines=int(L.D[fin].sum()), sites=int((L.D[fin].sum(1) > 0).sum()),
                     PA15=float(E.accessibility(c, L.D[fin], taus=(15,))[0]['pa_res_15']), design=L.D[fin].tolist(), first=L.D[ids[0]].tolist())
            fsT = U.Fstar(BT)
            if fsT > 0:
                r['irrev'] = U.ER(ids[0], BT); r['contin'] = (float(U.ext(BT)[ids[0]]) - F[fin]) / fsT; r['gap_final'] = (fsT - F[fin]) / fsT
            if p in PATHS:
                r['regret_PI'] = (PI[p] - cum) / PI[p] if PI[p] > 0 else 0.0
                r['final_shift'] = shiftobj(L.D[fin])
            if p in STRESS:
                r['stress_status'] = realized[(name, p)][1]; r['realized_increments'] = [float(x) for x in incs]
            m['paths'][p] = r
        for p in STRESS:
            if p not in m['paths'] and (name, p) in realized:
                m['paths'][p] = dict(stress_status=realized[(name, p)][1], realized_increments=[float(x) for x in realized[(name, p)][0]])
        mains = [m['paths'][p] for p in PATHS]
        m['exp_cum'] = float(np.mean([x['cum'] for x in mains]))
        m['gap_EX'] = (out['EX_value'] - m['exp_cum']) / out['EX_value'] if out['EX_value'] > 0 else 0.0
        m['worst_regret'] = float(max(x['regret_PI'] for x in mains))
        met[name] = m
    # nonanticipativity test: identical budget prefixes => identical states
    na = {}
    for name, (rp, _) in res.items():
        okk = True
        ps = [q for q in rp if q not in STRESS]
        for a in ps:
            for b in ps:
                ia, ib = allpaths.get(a, PATHS.get(a)), allpaths.get(b, PATHS.get(b))
                for t in range(min(len(rp[a]), len(rp[b]))):
                    if np.allclose(ia[:t + 1], ib[:t + 1]) and not np.array_equal(rp[a][t], rp[b][t]):
                        okk = False
        na[name] = okk
    out['nonanticipative'] = na
    out['PI'] = PI
    out['policies'] = met
    out['P4_first'] = first4.tolist(); out['star'] = L.D[star].tolist()
    return out


def run(seed):
    try:
        t0 = time.time()
        c, fp, B, meta = make(seed)
        objF = StableObjective(c, fp, TRAIN, M12)
        L = Lattice(c, fp, meta['stratum'], objF)
        res = dict(meta=meta, N=int(L.N), enum_time=time.time() - t0)
        S0g = np.zeros((c.n_sites, 2), int)
        S0i = S0g.copy(); S0i[meta['incumbent_site'], 1] = 1
        res['greenfield'] = run_variant(c, fp, meta, L, S0g, objF)
        res['incumbent'] = run_variant(c, fp, meta, L, S0i, objF)
        res['runtime'] = time.time() - t0
        return res
    except Exception:
        return dict(meta=dict(seed=seed), error=traceback.format_exc())


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in range(50001, 50061) if not (out / f'inst_{s}.json').exists()]
    if len(sys.argv) > 3:
        seeds = [int(x) for x in sys.argv[3].split(',')]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(run, seeds):
            sd = r['meta']['seed']
            (out / f'inst_{sd}.json').write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (int(x) if isinstance(x, (np.integer,)) else float(x))))
            if 'error' in r:
                print(sd, 'ERROR', r['error'][-600:], flush=True)
            else:
                g = r['greenfield']
                print(sd, r['meta']['regime'], r['meta']['stratum'], 'fc', r['meta']['fc'], 'N', r['N'], 'E1', g['E1_zero_cost_compatible'],
                      'PFC', {k: round(v, 4) for k, v in g['PFC'].items()}, 'gapEX', {k: round(v['gap_EX'], 4) for k, v in g['policies'].items() if not k.startswith('P4x')},
                      round(r['runtime']), flush=True)
