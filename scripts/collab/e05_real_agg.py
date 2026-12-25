"""E05 real-geography aggregation: per-path cumulative values, demo-path comparison, certified ER intervals.
Certified bounds (valid in every regime because served volume <= capacity):
   F*(B) <= 365 K*(B)  and  F*_ext(S,B) <= 365 K*_ext(S,B)
   =>  max(0, 1 - 365 K*_ext(S,B) / F_best(B))  <=  ER(S,B)  <=  1 - F(T) / (365 K*(B))   for any found T >= S, C(T) <= B
K* and K*_ext by an exact multiple-choice knapsack DP over sites (cost grid 0.05)."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from e04_real import case, evaluate_banks
from doa_opt.v2 import evaluate as E
from doa_opt.v2.behaviour import site_capacity
from doa_opt.v2.params import FacilityParams
from e04_algos import _limits

root = Path('results/collaboration/E05'); tab = root / 'tables'; tab.mkdir(exist_ok=True)
UNIT = 0.05
MAIN = ['none', 'gradual', 'early', 'late', 'irregular']
PATHS = {'none': (20, 0, 0), 'gradual': (20, 10, 10), 'early': (20, 60, 0), 'late': (20, 0, 60), 'irregular': (20, 5, 55), 'demo': (20, 20)}
FUT = (25, 30, 40, 80)


def kcap_ext(c, fp, S, budget_new):
    """max added daily capacity over T >= S with design_cost(T) - design_cost(S) <= budget_new (exact DP)."""
    lim, ea, em = _limits(c, fp)
    nb = int(round(budget_new / UNIT + 1e-9))
    V = np.zeros(nb + 1)
    ca, cm = fp.new_machine_cost('auto'), fp.new_machine_cost('manual')
    ka, km = fp.capacity_day('auto'), fp.capacity_day('manual')
    sc = fp.site_cost
    S = np.asarray(S)
    for j in range(c.n_sites):
        sa, sm = S[j]
        base = (sc['auto'] if sa > 0 else sc['manual']) if (sa + sm) > 0 else 0.0
        opts = []
        for a in range(sa, lim[j] + 1):
            for m in range(sm, lim[j] + 1 - a):
                if (a > sa and not ea[j]) or (m > sm and not em[j]) or (a == sa and m == sm):
                    continue
                site = (sc['auto'] if a > 0 else sc['manual'])
                cost = site - base + (a - sa) * ca + (m - sm) * cm
                opts.append((int(round(cost / UNIT)), (a - sa) * ka + (m - sm) * km))
        if not opts:
            continue
        new = V.copy()
        for cu, g in opts:
            if cu <= nb:
                new[cu:] = np.maximum(new[cu:], V[:nb + 1 - cu] + g)
        V = new
    return float(V[nb])


def load(prefix):
    R = {}
    for p in glob.glob(str(root / 'run_real' / f'{prefix}_*.json')):
        r = json.load(open(p))
        if 'error' in r:
            print('ERROR in', p, r['error'][-300:]); continue
        R[r['task']['policy']] = r
    return R


def analyse(prefix, dist, cfg, scale, banks_for_demo=False):
    R = load(prefix)
    if not R:
        return None
    c = case(dist, cfg); fp = FacilityParams()
    Fv = {}
    for r in R.values():
        for m in r['memo']:
            Fv[np.asarray(m['design'], dtype=np.int16).tobytes()] = m['F']
    from e04_algos import StableObjective
    from e04_real import training
    from e03_saa import M12
    obj = StableObjective(c, fp, training(4), M12)
    def F(d):
        k = np.asarray(d, dtype=np.int16).tobytes()
        if k not in Fv:
            Fv[k] = obj(np.asarray(d))
        return Fv[k]
    designs = [np.frombuffer(k, dtype=np.int16).reshape(c.n_sites, 2).astype(int) for k in Fv]
    cost = {k: E.design_cost(c, np.frombuffer(k, dtype=np.int16).reshape(c.n_sites, 2), fp) for k in Fv}
    def Fbest(B, S=None):
        best = 0.0
        for k, v in Fv.items():
            if cost[k] <= B + 1e-9 and (S is None or np.all(np.frombuffer(k, dtype=np.int16).reshape(c.n_sites, 2) >= S)):
                best = max(best, v)
        return best
    rows = []
    for pol, r in R.items():
        if 'seq' not in r:
            continue
        for p, seq in r['seq'].items():
            Fs = [F(d) for d in seq]
            fin = np.asarray(seq[-1])
            rows.append(dict(district=dist, cfg=cfg, policy=pol, path=p, F=Fs, cum=float(sum(Fs)), init=Fs[0], final=Fs[-1],
                             machines=int(fin.sum()), sites=int((fin.sum(1) > 0).sum()), cost=E.design_cost(c, fin, fp),
                             budget=float(sum(PATHS[p]) * scale), PA15=E.accessibility(c, fin, taus=(15,))[0]['pa_res_15']))
    df = pd.DataFrame(rows)
    # certified ER intervals for each policy's first-stage network
    K0 = {b: kcap_ext(c, fp, np.zeros((c.n_sites, 2), int), b * scale) for b in FUT}
    er = []
    firsts = {}
    for pol, r in R.items():
        if 'seq' in r and r['seq']:
            firsts[pol] = np.asarray(next(iter(r['seq'].values()))[0])
    for pol, S1 in firsts.items():
        KS = float(site_capacity(S1, fp).sum())
        for b in FUT:
            B = b * scale
            fb = Fbest(B); fe = Fbest(B, S1)
            kx = KS + kcap_ext(c, fp, S1, B - E.design_cost(c, S1, fp))
            er.append(dict(district=dist, cfg=cfg, policy=pol, B=b, F_S1=F(S1), Fbest=fb, Fbest_ext=fe, ER_hat=(fb - fe) / fb if fb else None,
                           ER_lb=max(0.0, 1 - 365 * kx / fb) if fb else None, ER_ub=1 - fe / (365 * K0[b]) if K0[b] else None,
                           Kstar=K0[b], Kext=kx))
    out = dict(paths=df, er=pd.DataFrame(er))
    if banks_for_demo and 'P2' in R and 'P4' in R:
        ev = {}
        nets = {'P2_stage1': R['P2']['seq']['demo'][0], 'P2_stage3': R['P2']['seq']['demo'][1],
                'P4_stage1': R['P4']['seq']['demo'][0], 'P4_stage3': R['P4']['seq']['demo'][1]}
        if 'REF' in R:
            nets['REF_G4_40'] = R['REF']['refs'].get('40')
            if R['REF'].get('g5'):
                nets['REF_G5_40'] = R['REF']['g5'].get('40')
        for k, d in nets.items():
            if d is None:
                continue
            e = evaluate_banks(c, np.asarray(d), fp)
            ev[k] = dict(F_train=F(d), machines=int(np.asarray(d).sum()), sites=int((np.asarray(d).sum(1) > 0).sum()),
                         PA15=E.accessibility(c, np.asarray(d), taus=(15,))[0]['pa_res_15'], **{b: e[b]['mean'] for b in e})
        out['demo'] = ev
    return out


if __name__ == '__main__':
    res = {}
    for prefix, dist, cfg, scale in (('C2', 'Muratpaşa', 'C2', 1.0), ('Kemer', 'Kemer', 'C1', 0.19441709869320303), ('C1', 'Muratpaşa', 'C1', 1.0)):
        a = analyse(prefix, dist, cfg, scale, banks_for_demo='--banks' in sys.argv)
        if a is None:
            continue
        a['paths'].to_csv(tab / f'E05_real_{prefix}_paths.csv', index=False)
        a['er'].to_csv(tab / f'E05_real_{prefix}_ER_intervals.csv', index=False)
        piv = a['paths'].pivot_table(index='path', columns='policy', values='cum')
        print(prefix, '\n', (piv / 1e6).round(3))
        print(a['er'].round(4).to_string())
        if 'demo' in a:
            json.dump(a['demo'], open(tab / f'E05_real_{prefix}_demo_eval.json', 'w'), indent=1)
            print(json.dumps(a['demo'], indent=1))
