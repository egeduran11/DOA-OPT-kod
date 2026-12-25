"""E04 Phase B: abstract fixed-charge models, enumeration-verified counterexamples and a guarantee check.

Abstract model (no geography): sites j with opening cost f_j, machine cost c_j, slot limit M_j, machine capacity q_j,
and a demand cap. Two collection functions:
  separable : Q(n) = sum_j min(q_j n_j, d_j)                      (local demand caps, disjoint catchments)
  pooled    : demand pools P_k with members; Q = sum_k min(D_k, sum_{j in P_k} q_j n_j) where a site may belong to
              one pool (overlapping catchments are modelled by several sites drawing on one pool).
Individual greedy (G1): best DeltaQ / DeltaCost over single-machine additions. Bundle greedy (G2): best over all
increments (j, +k), k = 1..remaining slots. Ties: larger DeltaQ, then smaller site index. Stop when no affordable
action has DeltaQ > 0.
"""
import itertools, json, sys
import numpy as np


def cost(n, f, c):
    return float(sum(f[j] * (n[j] > 0) + c[j] * n[j] for j in range(len(n))))


def Q_sep(n, q, d):
    return float(sum(min(q[j] * n[j], d[j]) for j in range(len(n))))


def Q_pool(n, q, pools, D):
    return float(sum(min(D[k], sum(q[j] * n[j] for j in P)) for k, P in enumerate(pools)))


def greedy(Qf, f, c, M, B, bundle):
    n = [0] * len(f); spent = 0.0
    while True:
        best = None
        cur = Qf(n)
        for j in range(len(f)):
            for k in (range(1, M[j] - n[j] + 1) if bundle else ([1] if n[j] < M[j] else [])):
                m = list(n); m[j] += k
                dc = cost(m, f, c) - cost(n, f, c)
                if spent + dc > B + 1e-12:
                    continue
                dq = Qf(m) - cur
                if dq <= 1e-12:
                    continue
                key = (dq / dc, dq, -j)
                if best is None or key > best[0]:
                    best = (key, m, dc)
        if best is None:
            return n, Qf(n)
        n, spent = best[1], spent + best[2]


def opt(Qf, f, c, M, B):
    best = (-1, None)
    for n in itertools.product(*[range(m + 1) for m in M]):
        if cost(n, f, c) <= B + 1e-12:
            v = Qf(list(n))
            if v > best[0]:
                best = (v, list(n))
    return best


def chatgpt_example():
    f, c, M, B = [1.0, 0.5], [1.0, 1.0], [3, 1], 4.0          # site B: total cost 1.5, one machine
    Qf = lambda n: float(sum(n))
    return dict(individual=greedy(Qf, f, c, M, B, False), bundle=greedy(Qf, f, c, M, B, True), optimum=opt(Qf, f, c, M, B))


def search(rng, n_inst, kind):
    """random small instances; record the worst ratios for G1, G2 and the modified G2 (max with best single bundle)."""
    worst = dict(G1=(1.0, None), G2=(1.0, None), G2mod=(1.0, None), G2_below_G1=[])
    for it in range(n_inst):
        S = rng.integers(2, 5)
        f = rng.choice([0.0, 0.1, 0.3, 0.6, 1.0], S) * rng.uniform(0.5, 2.0)
        c = rng.uniform(0.5, 2.0, S)
        M = rng.integers(1, 4, S).tolist()
        q = rng.uniform(0.5, 2.0, S)
        B = float(rng.uniform(1.0, 8.0))
        if kind == 'saturated':
            Qf = lambda n, q=q: float(sum(q[j] * n[j] for j in range(len(n))))
        elif kind == 'separable':
            d = rng.uniform(0.3, 4.0, S)
            Qf = lambda n, q=q, d=d: Q_sep(n, q, d)
        else:
            K = rng.integers(1, S + 1)
            memb = rng.integers(0, K, S)
            pools = [[j for j in range(S) if memb[j] == k] for k in range(K)]
            D = rng.uniform(0.5, 5.0, K)
            Qf = lambda n, q=q, pools=pools, D=D: Q_pool(n, q, pools, D)
        o, _ = opt(Qf, f, c, M, B)
        if o <= 1e-9:
            continue
        g1 = greedy(Qf, f, c, M, B, False)[1]
        g2 = greedy(Qf, f, c, M, B, True)[1]
        single = max([Qf([k if i == j else 0 for i in range(S)]) for j in range(S) for k in range(1, M[j] + 1)
                      if cost([k if i == j else 0 for i in range(S)], f, c) <= B + 1e-12] + [0.0])
        inst = dict(f=f.round(3).tolist(), c=c.round(3).tolist(), M=M, q=q.round(3).tolist(), B=round(B, 3), opt=o, G1=g1, G2=g2)
        for name, v in (('G1', g1), ('G2', g2), ('G2mod', max(g2, single))):
            if v / o < worst[name][0] - 1e-12:
                worst[name] = (v / o, inst)
        if g2 < g1 - 1e-9 and len(worst['G2_below_G1']) < 3:
            worst['G2_below_G1'].append(inst)
        worst.setdefault('count_G2_below_G1', 0)
        worst['count_G2_below_G1'] += int(g2 < g1 - 1e-9)
        worst.setdefault('count_G2_above_G1', 0)
        worst['count_G2_above_G1'] += int(g2 > g1 + 1e-9)
        worst.setdefault('n', 0); worst['n'] += 1
    return worst


def knapsack_counterexample():
    """bundle greedy alone has no constant-factor guarantee even when fully saturated (classic knapsack trap)."""
    f, c, M, B = [0.0, 0.0], [1.0, 10.0], [1, 1], 10.0
    q = [2.0, 19.0]
    Qf = lambda n: float(q[0] * n[0] + q[1] * n[1])
    return dict(instance=dict(f=f, c=c, M=M, q=q, B=B), G2=greedy(Qf, f, c, M, B, True), optimum=opt(Qf, f, c, M, B))


if __name__ == '__main__':
    rng = np.random.default_rng(20261205)
    out = dict(chatgpt_example=chatgpt_example(), knapsack_trap=knapsack_counterexample())
    for kind in ('saturated', 'separable', 'pooled'):
        out[kind] = search(rng, 4000, kind)
    s = json.dumps(out, indent=1, default=float)
    print(s[:6000])
    open(sys.argv[1], 'w').write(s)
