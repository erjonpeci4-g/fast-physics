"""Does a second run give the same thing? Trains network 0 again and simulates six cases again, then compares.

./gpu_run.sh python -m ml.train --name repeat --seeds 0 --epochs 150 && ./gpu_run.sh python -m ml.repeat      networks
./solvers.sh python -m ml.repeat --simulations                                                               simulations
Both write into results/repeat.json.
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np

OUT = Path('results/repeat.json')
SAME_WIND, SAME_ERROR = .01, .001        # two networks may differ by 1% of the wind and by 0.1 points in their error


def networks():
    from . import data
    from .predict import Networks
    _, x, y = data.load(keep=lambda i: i['split'] == 'val')
    solid = x[..., 2] > 0
    a, b = (Networks([f'runs/{n}/seed0/weights.npz'])(x)['y'] for n in ('final', 'repeat'))
    ea, eb, d = data.errors(a, y, solid), data.errors(b, y, solid), data.errors(a, b, solid)
    r = dict(first_error=float(ea['wind'].mean()), second_error=float(eb['wind'].mean()), wind_apart=float(d['wind'].mean()), heat_apart=float(d['heat'].mean()), identical=bool((a == b).all()))
    return dict(r, passes=r['wind_apart'] < SAME_WIND and abs(r['first_error'] - r['second_error']) < SAME_ERROR)


def simulations():
    from sim.run_cases import main_pair
    from sim.shapes import cases
    test = [c for c in cases() if c['split'] == 'test' and c['re'] < 36]
    worst = 0
    for c in [test[i] for i in np.random.default_rng(2).choice(len(test), 6, replace=False)]:
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            pic = main_pair(c, d)[0]
        old = np.load(f"data/cases/{c['id']}.npz")
        worst = max(worst, *(float(abs(pic[k] - old[k]).max()) for k in 'uvT'))
    return dict(cases=6, largest_difference_anywhere=worst, passes=worst < 1e-3)


if __name__ == '__main__':
    k = 'simulations' if '--simulations' in sys.argv else 'networks'
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out[k] = simulations() if k == 'simulations' else networks()
    OUT.write_text(json.dumps(out, indent=1))
    print(k, out[k])
