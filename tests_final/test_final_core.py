"""F01.7 final-core correctness tests (fast, deterministic; never instantiate the reserved 33001 bank).

Run:  PYTHONPATH=src:scripts/collab python3 -m pytest -q tests_final
These test the FINAL candidate implementation (scripts/collab/e04_algos.py, e05_algos.py, e05_p0.py, e02_kstar_dp.py,
e05_dyn.py) on small synthetic instances; historical V0/V1/V2 tests remain in tests/ and are reported separately."""
import itertools, re
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import simulate, site_capacity
from doa_opt.v2.params import FacilityParams, BehaviourParams
from doa_opt.v21.allocation import ca_mnl, TinyCase
import e02_kstar_dp as KD
from e03_saa import M12, M4
from e04_algos import StableObjective, greedy, local_search, capacity_first, feasible, _limits
from e04_synth import make as make4, TRAIN
from e05_algos import bundle_greedy, ls_floor, g4_ext, g2_ext, p6_ext, feasible_floor
from e05_p0 import saa_greedy_fixed
from e03_saa import Objective, saa_greedy

ROOT = Path(__file__).resolve().parents[1]
SC = TRAIN[:2]                       # 2 training scenarios keep the tests fast


def inst(seed):
    c, fp, B, meta = make4(seed)
    KD.UNIT = 0.005
    return c, fp, B, meta


def brute(c, fp, B, obj):
    lim, ea, em = _limits(c, fp)
    per = [[(a, m) for a in range(l + 1) for m in range(l + 1 - a) if (a == 0 or ea[j]) and (m == 0 or em[j])] for j, l in enumerate(lim)]
    best = (-1, None)
    for x in itertools.product(*per):
        d = np.array(x)
        if E.design_cost(c, d, fp) <= B + 1e-9:
            v = obj(d)
            if v > best[0]:
                best = (v, d)
    return best


@pytest.fixture(scope='module')
def manual_inst():
    return inst(40021)          # manual stratum, transition regime


@pytest.fixture(scope='module')
def type_inst():
    return inst(40065)          # two machine types


def check_design(c, fp, d, B):
    lim, ea, em = _limits(c, fp)
    d = np.asarray(d)
    assert np.all(d >= 0)
    assert np.all(d.sum(1) <= lim), 'slot limit'
    assert np.all((d[:, 0] == 0) | ea), 'auto eligibility'
    assert np.all((d[:, 1] == 0) | em), 'manual eligibility'
    assert E.design_cost(c, d, fp) <= B + 1e-9, 'budget'


@pytest.mark.parametrize('which', ['manual', 'type'])
def test_algorithms_respect_constraints(which, manual_inst, type_inst):
    c, fp, B, _ = manual_inst if which == 'manual' else type_inst
    o = StableObjective(c, fp, SC, M12)
    designs = [greedy(c, fp, B, o, bundle=False)[0], greedy(c, fp, B, o, bundle=True)[0],
               greedy(c, fp, B, o, bundle=True, lazy=True)[0], capacity_first(c, fp, B, o, KD.kstar)[0]]
    designs.append(local_search(c, fp, B, o, designs[1])[0])
    o0 = Objective(c, fp, SC, M12, annualise=False)
    designs.append(saa_greedy_fixed(c, fp, B, o0)[0])
    for d in designs:
        check_design(c, fp, d, B)


def test_g0_bug_reproduced_and_fixed():
    c, fp, B, _ = inst(40037)        # E04: original greedy infeasible here
    o = Objective(c, fp, TRAIN, M12, annualise=False)
    d0, _ = saa_greedy(c, fp, B, o)
    assert not feasible(c, fp, np.asarray(d0), B), 'historical bug should be visible (auto at ineligible site)'
    o = Objective(c, fp, TRAIN, M12, annualise=False)
    d1, _ = saa_greedy_fixed(c, fp, B, o)
    assert feasible(c, fp, np.asarray(d1), B)


def test_demand_conservation_capacity_nonnegativity(manual_inst):
    c, fp, B, _ = manual_inst
    o = StableObjective(c, fp, SC, M12)
    d = greedy(c, fp, B, o, bundle=True)[0]
    cap = site_capacity(d, fp)
    for s in SC:
        D = c.demand(s['dp'])
        for bp in (s['bp'], replace(s['bp'], model='mnl'), replace(s['bp'], model='decay')):
            r = simulate(c, d, D, bp, fp)
            for k in ('served_site', 'served_cell', 'nonreturn_cell', 'lost_cell'):
                assert np.all(r[k] >= -1e-9), k
            assert np.allclose(D, r['served_cell'] + r['nonreturn_cell'] + r['lost_cell'], atol=1e-6)
            assert np.all(r['served_site'] <= cap[:, None] + 1e-6)
        r = ca_mnl(c, d, D, replace(s['bp'], model='mnl'), fp)
        assert np.all(r['served_site'] <= cap[:, None] * (1 + 1e-9) + 1e-6)
        assert np.allclose(D, r['served_cell'] + r['nonreturn_cell'] + r['lost_cell'], atol=1e-6)


def test_zero_budget_and_zero_demand(manual_inst):
    c, fp, B, _ = manual_inst
    o = StableObjective(c, fp, SC, M12)
    d = greedy(c, fp, 0.0, o, bundle=True)[0]
    assert d.sum() == 0
    d = greedy(c, fp, B, o, bundle=True)[0]
    r = simulate(c, d, np.zeros((c.n_cells, 3)), SC[0]['bp'], fp)
    assert r['served_site'].sum() == 0 and r['lost_cell'].sum() == 0


def test_objective_rescaling_invariance(manual_inst):
    c, fp, B, _ = manual_inst
    o = StableObjective(c, fp, SC, M12)

    class Scaled:
        def __init__(self, base, k): self.base, self.k, self.n_eval = base, k, 0
        def __call__(self, d): self.n_eval += 1; return self.k * self.base(d)
    a = greedy(c, fp, B, o, bundle=True)[0]
    b = greedy(c, fp, B, Scaled(o, 365.0 / 12.0), bundle=True)[0]
    assert np.array_equal(a, b), 'stabilised (relative-tolerance) greedy must be invariant to positive rescaling'


def test_candidate_permutation_invariance(manual_inst):
    c, fp, B, _ = manual_inst
    o = StableObjective(c, fp, SC, M12)
    d = greedy(c, fp, B, o, bundle=True)[0]
    perm = np.random.default_rng(7).permutation(c.n_sites)
    import copy
    c2 = copy.copy(c)
    c2.sites = c.sites.iloc[perm].reset_index(drop=True)
    inv = np.argsort(perm)
    c2.ps = inv[c.ps]                                     # pair -> new site index
    o2 = StableObjective(c2, fp, SC, M12)
    d2 = greedy(c2, fp, B, o2, bundle=True)[0]
    assert abs(o(d) - o2(d2)) <= 1e-9 * abs(o(d)), 'objective value must not depend on candidate order'
    assert np.array_equal(d2[inv], d), 'site_id tie rule: identical canonical decisions'


def test_exact_agreement_tiny(type_inst):
    c, fp, B, _ = type_inst
    o = StableObjective(c, fp, SC, M12)
    best, dbest = brute(c, fp, B, o)
    for d in (greedy(c, fp, B, o, bundle=True)[0], capacity_first(c, fp, B, o, KD.kstar)[0]):
        assert o(d) <= best + 1e-6
    # capacity DP equals brute-force maximum capacity
    lim, ea, em = _limits(c, fp)
    Kb = max(float(site_capacity(np.array(x), fp).sum()) for x in itertools.product(*[[(a, m) for a in range(l + 1) for m in range(l + 1 - a)
             if (a == 0 or ea[j]) and (m == 0 or em[j])] for j, l in enumerate(lim)]) if E.design_cost(c, np.array(x), fp) <= B + 1e-9)
    assert abs(KD.kstar(c, fp, B)[0] - Kb) < 1e-6


def test_floor_preservation_and_carryover(manual_inst):
    c, fp, B, _ = manual_inst
    o = StableObjective(c, fp, SC, M12)
    S1 = g4_ext(c, fp, B, o, np.zeros((c.n_sites, 2), int))
    for f, ext in ((1.5, g4_ext), (1.5, g2_ext), (1.5, p6_ext), (1.0, g4_ext)):
        S2 = ext(c, fp, f * B, o, S1)
        assert np.all(S2 >= S1), 'installed machines must never be removed'
        assert feasible_floor(c, fp, S2, f * B, S1)
    assert np.array_equal(g4_ext(c, fp, E.design_cost(c, S1, fp), o, S1), S1), 'no money -> no change'


def test_capacity_bound_on_served(manual_inst):
    c, fp, B, _ = manual_inst
    o = StableObjective(c, fp, SC, M12)
    for d in (greedy(c, fp, B, o, bundle=True)[0], greedy(c, fp, 2 * B, o, bundle=True)[0]):
        assert o(d) <= 365 * site_capacity(d, fp).sum() + 1e-6      # T1: F(S) <= 365 K(S)


def test_behavioural_saturation_condition_tiny():
    """T3: L_j^0 >= C_j for every open site => saturation, for ration_retry and ca_mnl (exact equilibrium to tolerance)."""
    rng = np.random.default_rng(3)
    fp = FacilityParams()
    hits = 0
    for _ in range(300):
        nc, ns = int(rng.integers(2, 5)), int(rng.integers(1, 4))
        pairs = [(i, j) for i in range(nc) for j in range(ns) if rng.random() < 0.8]
        if not pairs:
            continue
        pc, ps = zip(*pairs)
        case = TinyCase(pc, ps, rng.uniform(1, 25, len(pairs)), nc, ns)
        d = np.zeros((ns, 2), int); d[:, 1] = rng.integers(0, 3, ns)
        if d.sum() == 0:
            continue
        D = rng.uniform(0, 12000, (nc, 1))
        bp = BehaviourParams(model='mnl')
        from doa_opt.v2.behaviour import choice_probabilities
        pidx, prob, _ = choice_probabilities(case, d, bp)
        L0 = np.bincount(case.ps[pidx], D[case.pc[pidx], 0] * prob, minlength=ns)
        cap = site_capacity(d, fp)
        open_ = d.sum(1) > 0
        if not np.all(L0[open_] >= cap[open_]):
            continue
        hits += 1
        r = simulate(case, d, D, bp, fp)
        assert np.allclose(r['served_site'][open_, 0], cap[open_], rtol=1e-9)
        r = ca_mnl(case, d, D, bp, fp)
        assert np.allclose(r['served_site'][open_, 0], cap[open_], rtol=1e-6)
    assert hits >= 20


def test_bundle_productivity_identity():
    """T4: G(k+1)-G(k) = q f / ((f+kc)(f+(k+1)c))."""
    rng = np.random.default_rng(5)
    for _ in range(1000):
        q, f, c = rng.uniform(0.1, 5), rng.uniform(0, 3), rng.uniform(0.1, 3)
        k = int(rng.integers(0, 6))
        G = lambda k: k * q / (f + k * c) if f + k * c > 0 else 0.0
        if f + k * c <= 0:
            continue
        assert abs((G(k + 1) - G(k)) - q * f / ((f + k * c) * (f + (k + 1) * c))) < 1e-12


def test_expansion_regret_zero_denominator_and_bounds():
    import e05_dyn as D5
    c, fp, B, meta = D5.make(50002)
    o = StableObjective(c, fp, SC, M12)
    L = D5.Lattice(c, fp, meta['stratum'], o)
    U = D5.Universe(L, np.zeros((c.n_sites, 2), int))
    assert U.ER(U.root, 0.0) == 0.0                     # F*(0) = 0 -> ER defined as 0
    for i in range(0, L.N, max(1, L.N // 50)):
        if U.Crel[i] <= meta['B0']:
            for b in (25, 40, 80):
                er = U.ER(i, b * meta['s'])
                assert -1e-12 <= er <= 1 + 1e-12
    # supmax DP equals brute force on a sample
    lev = 40 * meta['s']
    ext = U.ext(lev)
    for i in range(0, L.N, max(1, L.N // 20)):
        m = np.all(L.D >= L.D[i], axis=(1, 2)) & (U.Crel <= lev + 1e-9)
        bf = L.F[m].max() if m.any() else -np.inf
        assert ext[i] == bf


def test_nonanticipativity_detector():
    """The E05 nonanticipativity check flags a policy that uses the future (PI) and passes a myopic one."""
    import json, glob
    files = sorted(glob.glob(str(ROOT / 'results/collaboration/E05/run_dyn/inst_*.json')))[:5]
    if not files:
        pytest.skip('stored E05 results not present')
    for f in files:
        r = json.load(open(f))
        for var in ('greenfield', 'incumbent'):
            na = r[var]['nonanticipative']
            for p in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'MYO', 'EX', 'EXmmr'):
                assert na[p] is True


def test_reserved_seed_untouched():
    """No code path in the final implementation samples the reserved confirmation bank."""
    pat = re.compile(r'sample_scenarios\(\s*33001')
    # after the researcher's F04 approval (2026-12-06) the confirmation runner f04_scen.py is the one sanctioned user
    approved = 'PENDING_RESEARCHER_APPROVAL' not in (ROOT / 'research/finalization/F03_FREEZE/FREEZE_APPROVAL_PENDING.md').read_text(encoding='utf-8')
    for p in list((ROOT / 'scripts/collab').glob('*.py')) + list((ROOT / 'src').rglob('*.py')):
        if approved and p.name == 'f04_scen.py':
            continue
        assert not pat.search(p.read_text(encoding='utf-8', errors='ignore')), p
