"""E05 Phase H: real sequential investment case (Muratpasa C2 primary; Kemer / C1 reduced). See E05_PREREGISTRATION.json.
Budgets: B0 = 20 abstract units; paths in units (s = 1). n = 4 training scenarios. Extension operators: lazy bundle
greedy (+ proxy-screened local search with committed machines fixed, cap 300 evaluations).
    PYTHONPATH=src:scripts/collab python3 scripts/collab/e05_real.py OUT workers
"""
import json, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import e02_kstar_dp as KD
from e04_real import case, training
from e03_saa import M4, M12
from e04_algos import StableObjective, capacity_first, local_search
from e05_algos import bundle_greedy, ls_floor, sub_of, _no_money
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import FacilityParams

PATHS = {'none': (20, 0, 0), 'gradual': (20, 10, 10), 'early': (20, 60, 0), 'late': (20, 0, 60), 'irregular': (20, 5, 55), 'demo': (20, 20)}
MAIN = [p for p in PATHS if p != 'demo']
FUT = (25, 30, 40, 80)
DELTA = 0.025
LS_CAP = 300


class Ctx:
    def __init__(self, dist, cfg, scale=1.0):
        self.c = case(dist, cfg); self.fp = FacilityParams(); self.scale = scale
        self.obj = StableObjective(self.c, self.fp, training(4), M12)
        self.proxy = StableObjective(self.c, self.fp, training(1, 'nominal'), M4)
        self.est = StableObjective(self.c, self.fp, training(4), M4)     # inner future-value estimator (P4/P5): same 4 scenarios, 4 months
        self.memo = {}; self.log = []
        self.S0 = np.zeros((self.c.n_sites, 2), int)

    def _m(self, kind, S, B, fn):
        k = (kind, np.asarray(S, dtype=np.int16).tobytes(), round(B, 6))
        if k not in self.memo:
            t0 = time.time()
            self.memo[k] = np.asarray(fn()).copy()
            self.log.append(dict(kind=kind, B=B, sec=round(time.time() - t0, 1), evals=self.obj.n_eval + self.est.n_eval, F=self.obj(self.memo[k])))
            print(kind, B, self.log[-1]['sec'], f"{self.log[-1]['F']:.5g}", flush=True)
        return self.memo[k]

    def B(self, units):
        return units * self.scale

    def g4(self, S, B):
        c, fp = self.c, self.fp
        def f():
            if _no_money(c, fp, B, S):
                return S
            d, _ = bundle_greedy(c, fp, B, self.obj, S, lazy=True)
            d, _ = ls_floor(c, fp, B, self.obj, d, S, max_evals=LS_CAP, proxy=self.proxy)
            return d
        return self._m('g4', S, B, f)

    def g2(self, S, B):
        c, fp = self.c, self.fp
        return self._m('g2', S, B, lambda: S if _no_money(c, fp, B, S) else bundle_greedy(c, fp, B, self.obj, S, lazy=True)[0])

    def g4e(self, S, B):
        c, fp = self.c, self.fp
        def f():
            if _no_money(c, fp, B, S):
                return S
            d, _ = bundle_greedy(c, fp, B, self.est, S, lazy=True)
            d, _ = ls_floor(c, fp, B, self.est, d, S, max_evals=LS_CAP, proxy=self.proxy)
            return d
        return self._m('g4e', S, B, f)

    def g2e(self, S, B):
        c, fp = self.c, self.fp
        return self._m('g2e', S, B, lambda: S if _no_money(c, fp, B, S) else bundle_greedy(c, fp, B, self.est, S, lazy=True)[0])

    def p6(self, S, B):
        c, fp = self.c, self.fp
        def f():
            if _no_money(c, fp, B, S):
                return S
            d, _ = bundle_greedy(c, fp, B, self.obj, S, score='K')
            d, _ = ls_floor(c, fp, B, self.obj, d, S, max_evals=LS_CAP, proxy=self.proxy)
            return d
        return self._m('p6', S, B, f)

    def sub(self, S, target, B):
        return self._m('sub' + str(hash(np.asarray(target, dtype=np.int16).tobytes()) % 10**8), S, B,
                       lambda: sub_of(self.c, self.fp, B, self.obj, S, target))

    def g5(self, B):
        c, fp = self.c, self.fp
        def f():
            d, _ = capacity_first(c, fp, B, self.obj, KD.kstar, proxy=self.proxy)
            d, _ = local_search(c, fp, B, self.obj, d, max_evals=LS_CAP, proxy=self.proxy)
            return d
        return self._m('g5', self.S0, B, f)


def simulate_policy(ctx, step, paths):
    out = {}
    for p in paths:
        incs = PATHS[p]; S = ctx.S0.copy(); B = 0.0; seq = []
        for t, inc in enumerate(incs):
            B += ctx.B(inc)
            S = np.maximum(step(S, t, incs, B), S)
            seq.append(S.copy())
        out[p] = [s.tolist() for s in seq]
    return out


def p4_first(ctx):
    S0 = ctx.S0; B0 = ctx.B(20)
    T = {b: ctx.g4e(S0, ctx.B(b)) for b in FUT}
    pool = [ctx.g4(S0, B0), ctx.p6(S0, B0)] + [ctx.sub(S0, T[b], B0) for b in FUT]
    uniq = {}
    for d in pool: uniq[d.tobytes()] = d
    pool = list(uniq.values())
    o, oe = ctx.obj, ctx.est
    Fnow = max(o(d) for d in pool)
    A = [d for d in pool if o(d) >= (1 - DELTA) * Fnow - 1e-12]
    X = {b: [ctx.g2e(d, ctx.B(b)) for d in A] for b in FUT}
    Fh = {b: max([oe(T[b])] + [oe(x) for x in X[b]]) for b in FUT}
    sc = [max((Fh[b] - oe(X[b][k])) / Fh[b] for b in FUT) for k in range(len(A))]
    k = min(range(len(A)), key=lambda k: (sc[k], -o(A[k]), E.design_cost(ctx.c, A[k], ctx.fp), A[k].tobytes()))
    diag = dict(pool_F=[o(d) for d in pool], A_F=[o(d) for d in A], ER_hat=sc, chosen=k, Fhat={str(b): Fh[b] for b in FUT},
                chosen_is_G4=bool(np.array_equal(A[k], ctx.g4(S0, B0))))
    return A[k], diag


def p5_step_factory(ctx):
    mains = {p: tuple(ctx.B(x) for x in PATHS[p]) for p in MAIN}

    def step(S, t, hist, B):
        h = tuple(ctx.B(x) for x in hist)
        cons = [v for v in mains.values() if len(v) > t + 1 and np.allclose(v[:t + 1], h[:t + 1])]
        if not cons:
            cons = [v for v in mains.values() if len(v) > t + 1]
        fut = [v[t + 1:] for v in cons]
        if not fut:
            return ctx.g4(S, B)
        cands = [ctx.g4(S, B), S.copy()]
        for f in sorted({tuple(f) for f in fut}):
            if sum(f) > 0:
                cands.append(ctx.sub(S, ctx.g4e(S, B + sum(f)), B))
        uniq = {}
        for d in cands: uniq[d.tobytes()] = d
        best = None
        oe = ctx.est
        for d in uniq.values():
            val = oe(d)
            for f in fut:
                cur, b = d, B
                for inc in f:
                    b += inc; cur = ctx.g2e(cur, b); val += oe(cur) / len(fut)
            key = (val, ctx.obj(d), -E.design_cost(ctx.c, d, ctx.fp))
            if best is None or key > best[0]:
                best = (key, d)
        return best[1]
    return step


def run(task):
    try:
        t0 = time.time()
        ctx = Ctx(task['dist'], task['cfg'], task.get('scale', 1.0))
        paths = task['paths']
        res = dict(task=task)
        if task['policy'] == 'P2':
            res['seq'] = simulate_policy(ctx, lambda S, t, h, B: ctx.g4(S, B), paths)
        elif task['policy'] == 'P6':
            res['seq'] = simulate_policy(ctx, lambda S, t, h, B: ctx.p6(S, B), paths)
        elif task['policy'] == 'P4':
            first, diag = p4_first(ctx)
            res['diag'] = diag
            res['seq'] = simulate_policy(ctx, lambda S, t, h, B: first if t == 0 else ctx.g4(S, B), paths)
        elif task['policy'] == 'P5':
            res['seq'] = simulate_policy(ctx, p5_step_factory(ctx), paths)
        elif task['policy'] == 'REF':
            res['refs'] = {str(b): ctx.g4(ctx.S0, ctx.B(b)).tolist() for b in task['budgets']}
            if task.get('g5'):
                res['g5'] = {str(b): ctx.g5(ctx.B(b)).tolist() for b in task['g5']}
        res['memo'] = [dict(kind=k[0], B=k[2], design=v.tolist(), F=ctx.obj(v)) for k, v in ctx.memo.items()]
        res['log'] = ctx.log; res['runtime'] = time.time() - t0; res['evaluations'] = ctx.obj.n_eval; res['evaluations_estimator'] = ctx.est.n_eval
        return res
    except Exception:
        return dict(task=task, error=traceback.format_exc())


def tasks():
    M = 'Muratpaşa'
    T = [dict(id='C2_P4', dist=M, cfg='C2', policy='P4', paths=MAIN + ['demo']),
         dict(id='C2_P2', dist=M, cfg='C2', policy='P2', paths=MAIN + ['demo']),
         dict(id='C2_P5', dist=M, cfg='C2', policy='P5', paths=MAIN),
         dict(id='C2_P6', dist=M, cfg='C2', policy='P6', paths=MAIN + ['demo']),
         dict(id='C2_REF', dist=M, cfg='C2', policy='REF', budgets=[40], g5=[40], paths=[])]
    K = 0.19441709869320303          # Kemer demand / Muratpasa demand (C1, demand-normalised budgets)
    T += [dict(id='Kemer_P2', dist='Kemer', cfg='C1', scale=K, policy='P2', paths=MAIN + ['demo']),
          dict(id='Kemer_P4', dist='Kemer', cfg='C1', scale=K, policy='P4', paths=MAIN + ['demo']),
          dict(id='Kemer_REF', dist='Kemer', cfg='C1', scale=K, policy='REF', budgets=[40], g5=[40], paths=[]),
          dict(id='C1_P2', dist=M, cfg='C1', policy='P2', paths=['demo']),
          dict(id='C1_P4', dist=M, cfg='C1', policy='P4', paths=['demo']),
          dict(id='C1_REF', dist=M, cfg='C1', policy='REF', budgets=[40], paths=[])]
    return T


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    T = [t for t in tasks() if not (out / f"{t['id']}.json").exists()]
    if len(sys.argv) > 3:
        T = [t for t in T if t['id'] in sys.argv[3].split(',')]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(run, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            print('DONE', r['task']['id'], 'ERR ' + r['error'][-500:] if 'error' in r else round(r['runtime']), flush=True)
