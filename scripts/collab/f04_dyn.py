"""F04 block 2 (H1, H6, D1): fresh dynamic synthetic instances, seeds 71001-71330, E05 design cell = (seed-71001) mod 60.
Probability set: the 5 E05 paths + declining (20,10,5), uniform. Stress (outside the probability set):
withdraw half of unspent funds; request a fixed withdrawal of 10 (reported INFEASIBLE when 10*s > r_0). P2m = matched
myopic comparator for H6. Usage: python f04_dyn.py OUTDIR WORKERS   (blocked until the protocol is approved)"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from f04_gate import require_approval
import e05_dyn as D
import f04_budget as FB
SEEDS = range(71001, 71331)


def configure():
    D.GEN_BASE, D.GEN_CYCLE = 71001, 60
    D.PATHS = dict(D.PATHS, declining=(20, 10, 5))
    D.STRESS = {'withdraw_half': FB.WITHDRAW_HALF, 'withdraw_10': FB.WITHDRAW_10}
    D.CONFIRM = True


if __name__ == '__main__':
    require_approval()
    configure()
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in SEEDS if not (out / f'inst_{s}.json').exists()]
    with ProcessPoolExecutor(int(sys.argv[2]), initializer=configure) as ex:
        for r in ex.map(D.run, seeds):
            sd = r['meta']['seed']
            (out / f'inst_{sd}.json').write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (int(x) if isinstance(x, np.integer) else float(x))))
            print(sd, 'ERROR' if 'error' in r else 'ok', flush=True)
