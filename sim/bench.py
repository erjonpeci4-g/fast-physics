"""How long one simulation takes, at several mesh sizes, one at a time on one processor core. Run it when the laptop is quiet.

FP_PIN=0 FP_CPUS=1 ./solvers.sh python -m sim.bench      -> results/speed_solver.json
"""
import json, tempfile, time
from pathlib import Path
import numpy as np
from .run_cases import main_pair
from .shapes import cases

LEVELS = (1., .5, .35, .25)


def main():
    ok = lambda c: all(json.loads(Path(d, c['id'] + '.json').read_text())['ok'] for d in ('data/cases', *(f'data/coarse/{f}' for f in LEVELS[1:])))
    test = [c for c in cases() if c['split'] == 'test' and ok(c)]         # only cases that settle on every mesh, which favours the solver
    pick = [test[i] for i in np.random.default_rng(1).choice(len(test), 8, replace=False)]
    out = {}
    with tempfile.TemporaryDirectory(dir='/dev/shm') as d:          # once for nothing: compiles FEniCSx forms, fills caches
        main_pair(pick[0], d, .25)
    for f in LEVELS:
        t, cells = [], []
        for c in pick:
            with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
                s = time.perf_counter()
                _, i, _ = main_pair(c, d, f)
                t.append(time.perf_counter() - s)
                cells.append(i['cells'])
        out[f] = dict(median_s=float(np.median(t)), min_s=min(t), max_s=max(t), cells=int(np.median(cells)))
        print(f, out[f], flush=True)
    cpu = next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    Path('results/speed_solver.json').write_text(json.dumps(dict(cases=[c['id'] for c in pick], processor=cpu, cores=1, load=open('/proc/loadavg').read().split()[0], levels=out), indent=1))


if __name__ == '__main__':
    main()
