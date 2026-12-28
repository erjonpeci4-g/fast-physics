"""How far apart are two independent solvers on the same cases? That is the honest floor: a network trained on one of them cannot be
called better than this.

It also measures how wrong the same solvers get on coarser, faster meshes, so the network can be compared at equal error.

python -m sim.compare      -> results/solver_floor.json and results/coarse.json
"""
import json
from pathlib import Path
import numpy as np
from ml.data import errors, pressure_scale


def pairs(folder):
    """(other info, main info, other picture, main picture, solid) for every case both have; and how many the other could not solve."""
    out, lost = [], 0
    pic = lambda q, re: np.stack([q['u'] - ~q['solid'], q['v'], q['p'] / pressure_scale(re), q['T']], -1)
    for f in sorted(Path(folder).glob('*.json')):
        g = Path('data/cases') / f.name
        other, m = json.loads(f.read_text()), json.loads(g.read_text())
        if not m['ok']:
            continue
        if not other['ok']:
            lost += 1
            continue
        z, w = np.load(g.with_suffix('.npz')), np.load(f.with_suffix('.npz'))
        out.append((other, m, pic(w, m['re']), pic(z, m['re']), z['solid']))
    return out, lost


def coarse():
    out = {}
    for d in sorted(Path('data/coarse').iterdir(), key=lambda d: -float(d.name)):
        p, lost = pairs(d)
        e = errors(*(np.stack([q[i] for q in p]) for i in (2, 3, 4)))
        out[d.name] = dict(cases=len(p), did_not_settle=lost, cells=int(np.median([q[0]['cells'] for q in p])),
                           **{k: dict(mean=float(v.mean()), median=float(np.median(v)), worst=float(v.max())) for k, v in e.items()})
        print(d.name, out[d.name]['cells'], 'cells, lost', lost, 'wind', round(out[d.name]['wind']['mean'], 4), 'heat', round(out[d.name]['heat']['mean'], 4))
    Path('results/coarse.json').write_text(json.dumps(out, indent=1))


def main():
    p, _ = pairs('data/checks')
    rows = [dict(id=m['id'], re=m['re'], cd=abs(o['cd'] / m['cd'] - 1), nu=abs(o['nu'] / m['nu'] - 1)) for o, m, *_ in p]
    e = errors(*(np.stack([q[i] for q in p]) for i in (2, 3, 4)))
    for i, r in enumerate(rows):
        r.update({k: float(v[i]) for k, v in e.items()})
    keys = ('wind', 'wind_rel', 'wind_p99', 'heat', 'heat_rel', 'heat_p99', 'cd', 'nu')
    out = dict(cases=len(rows), summary={k: dict(mean=float(np.mean([r[k] for r in rows])), worst=float(max(r[k] for r in rows)),
                                                 worst_case=max(rows, key=lambda r: r[k])['id']) for k in keys}, per_case=rows)
    Path('results/solver_floor.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['summary'], indent=1))
    if Path('data/coarse').exists():
        coarse()


if __name__ == '__main__':
    main()
