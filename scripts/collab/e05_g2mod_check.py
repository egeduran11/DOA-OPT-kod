"""E05 P1: numerical check of the theorem G2mod >= OPT/2 (single machine type per site, saturated separable model).
Model: F(k) = sum_j q_j k_j, cost = sum_j [k_j>0] f_j + c_j k_j, k_j <= M_j, budget B.
G2 = ratio greedy over affordable bundle increments (ties -> larger value gain); G2mod = max(G2, best single affordable bundle).
Also checks the proof's key step: G2 >= value of the density-ordered full-bundle prefix P."""
import itertools, json, random
from pathlib import Path


def opt(I, B):
    best = 0.0
    for k in itertools.product(*[range(s['M'] + 1) for s in I]):
        c = sum((s['f'] if x else 0) + s['c'] * x for s, x in zip(I, k))
        if c <= B + 1e-12:
            best = max(best, sum(s['q'] * x for s, x in zip(I, k)))
    return best


def g2(I, B):
    k = [0] * len(I); spent = 0.0; val = 0.0
    while True:
        best = None
        for j, s in enumerate(I):
            for dk in range(1, s['M'] - k[j] + 1):
                dc = (s['f'] if k[j] == 0 else 0) + s['c'] * dk
                if spent + dc > B + 1e-12:
                    continue
                dv = s['q'] * dk
                key = (dv / dc, dv)
                if best is None or key > best[0]:
                    best = (key, j, dk, dc, dv)
        if best is None:
            return val
        _, j, dk, dc, dv = best
        k[j] += dk; spent += dc; val += dv


def best_single(I, B):
    return max([s['q'] * min(s['M'], int((B - s['f']) // s['c'] + 1e-9)) for s in I if s['f'] + s['c'] <= B + 1e-12] + [0.0])


def prefix(I, B):
    cap = [dict(s, M=min(s['M'], int((B - s['f']) // s['c'] + 1e-9))) for s in I if s['f'] + s['c'] <= B + 1e-12]
    cap = sorted(cap, key=lambda s: -(s['q'] * s['M']) / (s['f'] + s['c'] * s['M']))
    spent = val = 0.0
    for s in cap:
        cst = s['f'] + s['c'] * s['M']
        if spent + cst > B + 1e-12:
            break
        spent += cst; val += s['q'] * s['M']
    return val


rng = random.Random(51001)
worst, n, viol, pre_viol = 1.0, 0, 0, 0
wi = None
for it in range(20000):
    m = rng.randint(2, 5)
    I = [dict(f=round(rng.choice([0, rng.uniform(0, 2)]), 3), c=round(rng.uniform(0.5, 2), 3), M=rng.randint(1, 3), q=round(rng.uniform(0.5, 2), 3)) for _ in range(m)]
    B = round(rng.uniform(1, 8), 3)
    o = opt(I, B)
    if o <= 0:
        continue
    n += 1
    g = g2(I, B); gm = max(g, best_single(I, B)); r = gm / o
    if r < worst:
        worst, wi = r, dict(I=I, B=B, opt=o, G2=g, G2mod=gm)
    viol += r < 0.5 - 1e-12
    pre_viol += g < prefix(I, B) - 1e-9
# tight family: ratio -> 1/2
eps = 1e-3
T = [dict(f=0, c=1 + eps, M=1, q=1 + 2 * eps), dict(f=0, c=1, M=1, q=1), dict(f=0, c=1, M=1, q=1)]
tight = dict(I=T, B=2, opt=opt(T, 2), G2=g2(T, 2), G2mod=max(g2(T, 2), best_single(T, 2)))
out = dict(n=n, worst_ratio=worst, worst_instance=wi, violations=int(viol), prefix_violations=int(pre_viol), tight_example=tight,
           tight_ratio=tight['G2mod'] / tight['opt'])
Path('results/collaboration/E05/run_math').mkdir(parents=True, exist_ok=True)
json.dump(out, open('results/collaboration/E05/run_math/g2mod_check.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('worst_instance', 'tight_example')}, indent=1))
