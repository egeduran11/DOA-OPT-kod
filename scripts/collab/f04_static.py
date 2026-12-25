"""F04 block 1 (H2, H3): fresh static synthetic instances, seeds 70001-70300, E04 design cell = (seed-70001) mod 72.
Usage: python f04_static.py OUTDIR WORKERS   (blocked until the protocol is approved)"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from f04_gate import require_approval
import e04_synth as G
SEEDS = range(70001, 70301)

if __name__ == '__main__':
    require_approval()
    G.GEN_BASE, G.GEN_CYCLE = 70001, 72
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in SEEDS if not (out / f'inst_{s}.json').exists()]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for r in ex.map(G.run, seeds):
            sd = r.get('seed', r.get('meta', {}).get('seed'))
            (out / f'inst_{sd}.json').write_text(json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x)))
            print(sd, 'ERROR' if 'error' in r else 'ok', flush=True)
