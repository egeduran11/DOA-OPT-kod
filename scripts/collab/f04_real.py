"""F04 block 4 (descriptive case studies) + D2 (Aksu controlled growth scenario).
Districts: Muratpasa, Kemer, Kas, Kumluca, Ibradi (all mandatory). Configuration C1 (<= 2 machines per site) for
every district: C2 is a Muratpasa-specific site rule and would not apply elsewhere (declared deviation-free choice:
the protocol does not fix the configuration; C1 is the only one defined for all districts).
Budgets demand-normalised: scale = nominal annual demand(district) / nominal annual demand(Muratpasa).
Per district: REF = G1, G4/SABIO, G5 at 20/40/80 units; policies P2 and P6 over the 6 probability-set paths
(none, gradual, early, late, irregular, declining) and the withdraw_half stress path (explicit accounting).
Ibradi (4 sites): additionally the exact optimum by enumeration at 20/40/80.
D2 (Aksu): P2 and P6 over the same 6 paths with constant demand and with demand x1.00/x1.10/x1.20 by period.
Usage: python f04_real.py OUTDIR WORKERS   (blocked until approval)"""
import itertools, json, sys, time, traceback
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from f04_gate import require_approval
import e02_kstar_dp as KD
from e03_saa import M4, M12
from e04_real import case, training
from e04_algos import StableObjective, greedy, local_search, capacity_first
from e05_algos import bundle_greedy, ls_floor, _no_money
from doa_opt.v2 import evaluate as E
from doa_opt.v2.params import FacilityParams, DemandParams

PATHS = {'none': (20, 0, 0), 'gradual': (20, 10, 10), 'early': (20, 60, 0), 'late': (20, 0, 60), 'irregular': (20, 5, 55), 'declining': (20, 10, 5)}
WITHDRAW_HALF = (('add', 20.0), ('withdraw_frac', 0.5), ('add', 30.0))
DISTRICTS = ['Muratpaşa', 'Kemer', 'Kaş', 'Kumluca', 'İbradı']
CFG, LS_CAP = 'C1', 300
GROWTH = (1.00, 1.10, 1.20)


def nominal_demand(dist):
    c = case(dist, CFG)
    return float((np.asarray(c.demand(DemandParams())) * E.DAYS[None, :]).sum())


class Ctx:
    def __init__(self, dist, scale, mult=1.0):
        self.c = case(dist, CFG); self.fp = FacilityParams(); self.scale = scale
        tr = [dict(s, dp=replace(s['dp'], alpha=s['dp'].alpha * mult)) for s in training(4)]
        nom = [dict(s, dp=replace(s['dp'], alpha=s['dp'].alpha * mult)) for s in training(1, 'nominal')]
        self.obj = StableObjective(self.c, self.fp, tr, M12)
        self.proxy = StableObjective(self.c, self.fp, nom, M4)
        self.memo = {}; self.log = []
        self.S0 = np.zeros((self.c.n_sites, 2), int)

    def _m(self, kind, S, B, fn):
        k = (kind, np.asarray(S, dtype=np.int16).tobytes(), round(B, 6))
        if k not in self.memo:
            t0 = time.time(); self.memo[k] = np.asarray(fn()).copy()
            self.log.append(dict(kind=kind, B=B, sec=round(time.time() - t0, 1)))
        return self.memo[k]

    def g4(self, S, B):
        c, fp = self.c, self.fp
        def f():
            if _no_money(c, fp, B, S):
                return S
            d, _ = bundle_greedy(c, fp, B, self.obj, S, lazy=True)
            return ls_floor(c, fp, B, self.obj, d, S, max_evals=LS_CAP, proxy=self.proxy)[0]
        return self._m('g4', S, B, f)

    def p6(self, S, B):
        c, fp = self.c, self.fp
        def f():
            if _no_money(c, fp, B, S):
                return S
            d, _ = bundle_greedy(c, fp, B, self.obj, S, score='K')
            return ls_floor(c, fp, B, self.obj, d, S, max_evals=LS_CAP, proxy=self.proxy)[0]
        return self._m('p6', S, B, f)

    def g1(self, B):
        return self._m('g1', self.S0, B, lambda: greedy(self.c, self.fp, B, self.obj, bundle=False, lazy=True)[0])

    def g5(self, B):
        def f():
            d, _ = capacity_first(self.c, self.fp, B, self.obj, KD.kstar, proxy=self.proxy)
            return local_search(self.c, self.fp, B, self.obj, d, max_evals=LS_CAP, proxy=self.proxy)[0]
        return self._m('g5', self.S0, B, f)

    def exact(self, B):
        lim = self.c.sites.max_machines.values; best = (-1, None)
        per = [[(a, m) for a in range(l + 1) for m in range(l + 1 - a)] for l in lim]
        for x in itertools.product(*per):
            d = np.array(x)
            if E.design_cost(self.c, d, self.fp) <= B + 1e-9:
                v = self.obj(d)
                if v > best[0]:
                    best = (v, d)
        return best[1]


def summarise(ctx, d, B):
    d = np.asarray(d)
    return dict(design=d.tolist(), F=ctx.obj(d), cost=E.design_cost(ctx.c, d, ctx.fp), budget=B, machines=int(d.sum()),
                sites=int((d.sum(1) > 0).sum()), PA15=float(E.accessibility(ctx.c, d, taus=(15,))[0]['pa_res_15']))


def run_path(ctxs, step, incs_or_spec, scale):
    """ctxs: one Ctx per period (same district; growth -> different demand). Returns per-period records."""
    c0 = ctxs[0]; S = c0.S0.copy(); B = 0.0; recs = []; status = 'OK'
    spec = incs_or_spec if isinstance(incs_or_spec[0], tuple) else tuple(('add', float(x)) for x in incs_or_spec)
    for t, (kind, val) in enumerate(spec):
        r_prev = B - E.design_cost(c0.c, S, c0.fp)
        if kind == 'add':
            inc = val * scale
        else:
            w = val * max(r_prev, 0.0)
            if w > r_prev + 1e-9:
                return recs, f'INFEASIBLE at stage {t}'
            inc = -w
        B += inc
        ctx = ctxs[min(t, len(ctxs) - 1)]
        S = np.maximum(step(ctx, S, B), S)
        r = B - E.design_cost(c0.c, S, c0.fp)
        if r < -1e-9:
            return recs, f'ACCOUNTING_VIOLATION at stage {t}'
        rec = summarise(ctx, S, B); rec.update(increment=inc, unspent=r); recs.append(rec)
    return recs, status


def run(task):
    try:
        t0 = time.time(); dist, scale = task['dist'], task['scale']
        steps = {'P2': lambda ctx, S, B: ctx.g4(S, B), 'P6': lambda ctx, S, B: ctx.p6(S, B)}
        res = dict(task=task)
        if task['kind'] == 'REF':
            ctx = Ctx(dist, scale)
            res['ref'] = {str(b): {m: summarise(ctx, getattr(ctx, m.lower())(b * scale), b * scale) for m in ('G1', 'G5')} for b in (20, 40, 80)}
            for b in (20, 40, 80):
                res['ref'][str(b)]['G4'] = summarise(ctx, ctx.g4(ctx.S0, b * scale), b * scale)
            if task.get('exact'):
                for b in (20, 40, 80):
                    res['ref'][str(b)]['EXACT'] = summarise(ctx, ctx.exact(b * scale), b * scale)
        else:
            mults = GROWTH if task.get('growth') else (1.0,)
            ctxs = [Ctx(dist, scale, m) for m in mults]
            step = steps[task['kind']]
            res['paths'] = {}
            for p, incs in PATHS.items():
                recs, st = run_path(ctxs, step, incs, scale); res['paths'][p] = dict(records=recs, status=st)
            recs, st = run_path(ctxs, step, WITHDRAW_HALF, scale); res['paths']['withdraw_half'] = dict(records=recs, status=st, stress=True)
        res['runtime'] = time.time() - t0
        return res
    except Exception:
        return dict(task=task, error=traceback.format_exc())


def tasks():
    base = nominal_demand('Muratpaşa')
    T = []
    for d in DISTRICTS + ['Aksu']:
        sc = nominal_demand(d) / base
        # DEVIATION D-F04-1 (declared before any Ibradi result): demand-normalised budgets fall below the cost of a single
        # site in Ibradi (scale 0.0054 -> B0 = 0.11 < 0.85), so nothing could be bought. Floor: B0 = 20 units -> 1.7
        # abstract units (the E04 Ibradi budget), i.e. scale >= 0.085.
        sc = max(sc, 1.7 / 20)
        if d != 'Aksu':
            T.append(dict(id=f'{d}_REF', dist=d, scale=sc, kind='REF', exact=(d == 'İbradı')))
            T += [dict(id=f'{d}_{k}', dist=d, scale=sc, kind=k) for k in ('P2', 'P6')]
        else:
            T += [dict(id=f'Aksu_{k}_{g}', dist=d, scale=sc, kind=k, growth=(g == 'growth')) for k in ('P2', 'P6') for g in ('constant', 'growth')]
    return T


if __name__ == '__main__':
    require_approval()
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    T = [t for t in tasks() if not (out / f"{t['id']}.json").exists()]
    T.sort(key=lambda t: t['scale'])          # small districts first
    (out / 'tasks.json').write_text(json.dumps(tasks(), ensure_ascii=False, indent=1))
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(run, T):
            (out / f"{r['task']['id']}.json").write_text(json.dumps(r, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            print('DONE', r['task']['id'], 'ERR ' + r['error'][-600:] if 'error' in r else round(r['runtime']), flush=True)
