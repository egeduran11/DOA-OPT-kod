"""E01 extension (exploratory, added after seeing the main results and labelled as such): capacity multipliers 4x and 8x
at budget 40, to locate the concentration-to-dispersion transition that did not occur within 0.25x-2x."""
import json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import e01_run as X
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
T = [dict(exp='B_ext', method='behaviour_greedy', budget=40, cap=c, beta=1.0) for c in (4.0, 8.0)]
for t in T: t['id'] = f"{t['exp']}_{t['method']}_B{t['budget']}_cap{t['cap']}_beta{t['beta']}"
(out / 'config.json').write_text(json.dumps(dict(tasks=T, note=__doc__), indent=1))
with ProcessPoolExecutor(2) as ex:
    for r in ex.map(X.run_task, T):
        (out / f"{r['task']['id']}.json").write_text(json.dumps(r, default=float)); print(r['task']['id'], 'error' in r)
