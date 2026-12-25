"""F04 pre-check: budget accounting for policy-dependent withdrawal paths (F03 amendment, ChatGPT review).

Accounting per stage t (abstract units, raw = path units x s):
    r_t = r_{t-1} + b_t - w_t - c_t,  with 0 <= w_t <= r_{t-1}
where b_t is new money, w_t a withdrawal of UNSPENT funds and c_t the spending of stage t.
Equivalently, with B_t = cumulative net new money and C0 the incumbent cost: r_t = C0 + B_t - cost(S_t).
A requested withdrawal larger than r_{t-1} is reported as INFEASIBLE (never turned into a negative balance), and
the path is not evaluated further. Installed machines are never removed (S_t = max(step, S_{t-1})).
Withdrawal paths depend on the policy's own spending, so they lie OUTSIDE the probability set used by EX/P5 and
are reported as stress paths (no gap_EX, no PI regret).
"""
import numpy as np

EPS = 1e-9

# path specifications, in path units (multiplied by the instance scale s)
WITHDRAW_HALF = (('add', 20.0), ('withdraw_frac', 0.5), ('add', 30.0))   # always feasible by construction
WITHDRAW_10 = (('add', 20.0), ('withdraw', 10.0), ('add', 30.0))          # INFEASIBLE whenever 10*s > r_0


def withdrawal_amount(kind, value, r_prev, s):
    """Return (w, status). status is 'OK' or an INFEASIBLE message."""
    if r_prev < -EPS:
        return None, f'ACCOUNTING_VIOLATION: negative balance before withdrawal (r={r_prev:.6g})'
    w = value * max(r_prev, 0.0) if kind == 'withdraw_frac' else value * s
    if w < -EPS:
        return None, 'INVALID: negative withdrawal'
    if w > r_prev + EPS:
        return None, f'INFEASIBLE: requested withdrawal {w:.6g} exceeds unspent funds {r_prev:.6g}'
    return w, 'OK'


def stress_path(spec, s, C0, cost, pol, S_root, o):
    """Simulate one policy on a withdrawal path with explicit accounting.
    Returns (sequence of states, realized net increments, status)."""
    S = S_root.copy(); B = 0.0; seq = []; incs = []
    for t, (kind, value) in enumerate(spec):
        r_prev = C0 + B - cost(S)
        if kind == 'add':
            inc = value * s
        else:
            w, st = withdrawal_amount(kind, value, r_prev, s)
            if w is None:
                return [], incs, st + f' at stage {t}'
            inc = -w
        B += inc; incs.append(inc)
        S = np.maximum(pol(S, t, tuple(incs), B, o), S)
        r = C0 + B - cost(S)
        if r < -EPS:
            return [], incs, f'ACCOUNTING_VIOLATION: balance {r:.6g} < 0 after stage {t}'
        seq.append(S.copy())
    return seq, incs, 'OK'
