"""E02 Phase A: EXACT capacity bound K*(B) by dynamic programming.

Cost and capacity in V2 do not depend on location: a site's cost is 0.2 (+0.3 if it holds an automated
machine) plus 1.15 per automated and 0.65 per manual machine (horizon opex included), and every site of a class
has the same machine limit and type eligibility. Hence K*(B) depends only on how many sites of each class are
used with which (n_auto, n_manual) configuration: a bounded multiple-choice knapsack, solved exactly here.
All costs are integer multiples of 0.05 budget units, so a budget grid of 0.05 is exact (verified at runtime).
Returns K* and one optimal configuration count per class (locations are NOT determined by K*).
"""
from __future__ import annotations
import numpy as np

UNIT = 0.05


def _units(x):
    u = x / UNIT
    assert abs(u - round(u)) < 1e-9, x
    return int(round(u))


def class_table(case, fp):
    s = case.sites
    g = s.groupby(['max_machines', 'auto_eligible', 'manual_eligible']).size()
    return [(int(M), bool(a), bool(m), int(n)) for (M, a, m), n in g.items()]


def configs(M, ea, em, fp):
    out = []
    for a in range(M + 1):
        for m in range(M + 1 - a):
            if a + m == 0 or (a and not ea) or (m and not em):
                continue
            cost = fp.site_cost['manual'] + (fp.site_cost['auto'] - fp.site_cost['manual']) * (a > 0) \
                + a * fp.new_machine_cost('auto') + m * fp.new_machine_cost('manual')
            out.append((a, m, _units(cost), a * fp.capacity_day('auto') + m * fp.capacity_day('manual')))
    return out


def kstar(case, fp, budget):
    Bu = _units(budget) if abs(budget / UNIT - round(budget / UNIT)) < 1e-9 else int(budget / UNIT)
    NEG = -1e18
    total = np.zeros(Bu + 1)          # best capacity with budget <= b over processed classes
    choice_log = []
    for (M, ea, em, n) in class_table(case, fp):
        cf = configs(M, ea, em, fp)
        # f[k][b]: best capacity using exactly <= k sites of this class within budget b (unbounded by config, bounded by k)
        f = np.zeros((n + 1, Bu + 1))
        arg = np.full((n + 1, Bu + 1), -1, int)
        for k in range(1, n + 1):
            f[k] = f[k - 1]
            for ci, (a, m, cu, cap) in enumerate(cf):
                if cu > Bu:
                    continue
                cand = np.full(Bu + 1, NEG)
                cand[cu:] = f[k - 1][:Bu + 1 - cu] + cap
                better = cand > f[k] + 1e-9
                f[k][better] = cand[better]
                arg[k][better] = ci
            if np.allclose(f[k], f[k - 1]):
                f, arg = f[:k + 1], arg[:k + 1]
                n = k
                break
        fc = f[n]
        # max-plus convolution with previous classes
        new = np.full(Bu + 1, NEG)
        split = np.zeros(Bu + 1, int)
        for b in range(Bu + 1):
            v = total[:b + 1][::-1] + fc[:b + 1]     # total[b - x] + fc[x]
            x = int(np.argmax(v)); new[b] = v[x]; split[b] = x
        choice_log.append(dict(cls=(M, ea, em), f=f, arg=arg, cf=cf, split=split, prev=total.copy(), n=n))
        total = new
    # backtrack
    b = Bu
    plan = []
    for L in reversed(choice_log):
        x = L['split'][b]
        k, bb = L['n'], x
        cnt = {}
        while k > 0 and bb >= 0:
            ci = L['arg'][k][bb]
            if ci < 0:
                k -= 1
                continue
            a, m, cu, cap = L['cf'][ci]
            cnt[(a, m)] = cnt.get((a, m), 0) + 1
            bb -= cu; k -= 1
        plan.append(dict(max_machines=L['cls'][0], auto_eligible=L['cls'][1], manual_eligible=L['cls'][2],
                         configs={f'{a}A+{m}M': v for (a, m), v in cnt.items()}))
        b -= x
    return float(total[Bu]), plan[::-1]
