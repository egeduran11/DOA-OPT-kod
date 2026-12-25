"""F04 pre-confirmation correctness tests (declared in F03 COMPUTATIONAL_BUDGET.md). They use only exploratory
seeds (40001, 50001) and never instantiate the reserved bank 33001 or the confirmation ranges 70001-70300 /
71001-71330 (generator design is checked via the index arithmetic only)."""
import json, re, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts' / 'collab')]
import f04_budget as FB  # noqa: E402

E05 = ROOT / 'results/collaboration/E05/run_dyn'
E04 = ROOT / 'results/collaboration/E04/run_synth'


def test_withdrawal_amount_rules():
    assert FB.withdrawal_amount('withdraw_frac', 0.5, 4.0, 1.0) == (2.0, 'OK')
    w, st = FB.withdrawal_amount('withdraw', 10.0, 4.0, 0.5)          # 5 > 4
    assert w is None and st.startswith('INFEASIBLE')
    assert FB.withdrawal_amount('withdraw', 10.0, 5.0, 0.5) == (5.0, 'OK')   # boundary w = r
    w, st = FB.withdrawal_amount('withdraw', 1.0, -1.0, 1.0)
    assert w is None and st.startswith('ACCOUNTING_VIOLATION')


def test_stress_path_accounting_toy():
    """toy: 1 site, unit cost 1 per machine, policy buys as many machines as affordable."""
    cost = lambda S: float(S.sum())
    pol = lambda S, t, h, B, o: np.maximum(S, np.full_like(S, int(np.floor(B + 1e-9))))
    seq, incs, st = FB.stress_path((('add', 2.5), ('withdraw_frac', 0.5), ('add', 1.0)), 1.0, 0.0, cost, pol, np.zeros((1, 1), int), None)
    assert st == 'OK' and incs == [2.5, -0.25, 1.0]
    assert [int(s.sum()) for s in seq] == [2, 2, 3]
    B = np.cumsum(incs)
    assert all(B[t] - cost(seq[t]) >= -1e-9 for t in range(3))             # r_t >= 0
    seq, incs, st = FB.stress_path((('add', 2.5), ('withdraw', 1.0), ('add', 1.0)), 1.0, 0.0, cost, pol, np.zeros((1, 1), int), None)
    assert seq == [] and st.startswith('INFEASIBLE') and 'stage 1' in st  # 1.0 > r_0 = 0.5


def test_generators_default_reproduce_exploratory():
    import e04_synth as G4, e05_dyn as G5
    assert (G4.GEN_BASE, G4.GEN_CYCLE, G5.GEN_BASE, G5.GEN_CYCLE) == (40001, None, 50001, None)
    m5 = G5.make(50001)[3]
    old5 = json.loads((E05 / 'inst_50001.json').read_text())['meta']
    assert json.loads(json.dumps(m5, default=float)) == old5
    m4 = G4.make(40001)[3]
    old4 = json.loads((E04 / 'inst_40001.json').read_text())['meta']
    assert json.loads(json.dumps(m4, default=float)) == old4


def test_confirmation_design_index():
    """index arithmetic only: seed s in the confirmation range maps to the exploratory design cell (s-base) mod cycle."""
    for base, cyc, ref in ((70001, 72, 40001), (71001, 60, 50001)):
        for s in (base, base + 1, base + cyc, base + 2 * cyc + 17):
            i = (s - base) % cyc
            assert 0 <= i < cyc and (ref + i) - ref == i
    # balance of the declared designs
    reg4 = lambda i: (['scarcity', 'transition', 'access'][i // 20] if i < 60 else ['scarcity', 'transition', 'access'][(i - 60) // 4])
    counts = {}
    for s in range(70001, 70301):
        counts[reg4((s - 70001) % 72)] = counts.get(reg4((s - 70001) % 72), 0) + 1
    assert min(counts['scarcity'], counts['access']) >= 89                  # H2 requirement (89 per regime)


@pytest.mark.slow
def test_dyn_default_regression_and_confirm_mode():
    import e05_dyn as D
    old = json.loads((E05 / 'inst_50001.json').read_text())
    new = json.loads(json.dumps(D.run(50001), default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
    for v in ('greenfield', 'incumbent'):
        assert abs(new[v]['EX_value'] - old[v]['EX_value']) <= 1e-9 * old[v]['EX_value']
        for pol, m in old[v]['policies'].items():
            assert abs(new[v]['policies'][pol]['exp_cum'] - m['exp_cum']) <= 1e-9 * m['exp_cum']
    saved = (dict(D.PATHS), D.STRESS, D.CONFIRM)
    try:
        D.PATHS = dict(D.PATHS, declining=(20, 10, 5)); D.STRESS = {'wh': FB.WITHDRAW_HALF, 'w10': FB.WITHDRAW_10}; D.CONFIRM = True
        r = D.run(50001)
        assert 'error' not in r, r.get('error')
        for v in ('greenfield', 'incumbent'):
            R = r[v]
            assert all(R['nonanticipative'].values())
            for pol in ('P2', 'P2m', 'P4', 'P5', 'P6'):
                m = R['policies'][pol]
                assert m['paths']['declining']['feasible']
                wh = m['paths']['wh']
                assert wh['stress_status'] == 'OK' and wh['feasible'] and wh['unspent'] >= -1e-9
                assert m['paths']['w10']['stress_status'].startswith(('OK', 'INFEASIBLE'))
            # P2m: best present value inside P4's pool => its first stage is at least as good now as P4's
            assert R['policies']['P2m']['paths']['none']['init'] >= R['policies']['P4']['paths']['none']['init'] - 1e-6
    finally:
        D.PATHS, D.STRESS, D.CONFIRM = saved


def test_reserved_ranges_unopened():
    """Before approval: no confirmation output anywhere. After approval (2026-12-06): outputs only under results/confirmation/F04."""
    approved = 'PENDING_RESEARCHER_APPROVAL' not in (ROOT / 'research/finalization/F03_FREEZE/FREEZE_APPROVAL_PENDING.md').read_text(encoding='utf-8')
    res = ROOT / 'results'
    pat = re.compile(r'inst_(7000[1-9]|700[1-9]\d|70[1-2]\d\d|70300|710\d\d|71[1-2]\d\d|713[0-2]\d|71330)\.json$')
    hits = [p for p in res.rglob('inst_*.json') if pat.search(p.name)]
    assert not [p for p in hits if not (approved and 'confirmation/F04' in p.as_posix())]
    for f in (ROOT / 'scripts').rglob('*.py'):
        if approved and f.name == 'f04_scen.py':
            continue
        assert not re.search(r'sample_scenarios\(\s*33001', f.read_text(encoding='utf-8')), f
