"""How far apart are two independent solvers on the same cases? That is the honest floor: a network trained on one of them cannot be
called better than this.

python -m sim.compare      -> results/solver_floor.json
"""
import json
from pathlib import Path
import numpy as np
from ml.data import errors, pressure_scale


def main():
    rows, a, b, solid = [], [], [], []
    for f in sorted(Path('data/checks').glob('*.json')):
        other, main_ = json.loads(f.read_text()), Path('data/cases') / f.name
        if not other['ok'] or not json.loads(main_.read_text())['ok']:
            continue
        m = json.loads(main_.read_text())
        z, w = np.load(main_.with_suffix('.npz')), np.load(f.with_suffix('.npz'))
        pic = lambda q: np.stack([q['u'] - ~q['solid'], q['v'], q['p'] / pressure_scale(m['re']), q['T']], -1)
        rows.append(dict(id=m['id'], re=m['re'], cd=abs(other['cd'] / m['cd'] - 1), nu=abs(other['nu'] / m['nu'] - 1)))
        a.append(pic(w)); b.append(pic(z)); solid.append(z['solid'])
    e = errors(np.stack(a), np.stack(b), np.stack(solid))
    for i, r in enumerate(rows):
        r.update({k: float(v[i]) for k, v in e.items()})
    keys = ('wind', 'wind_rel', 'wind_p99', 'heat', 'heat_rel', 'heat_p99', 'cd', 'nu')
    out = dict(cases=len(rows), summary={k: dict(mean=float(np.mean([r[k] for r in rows])), worst=float(max(r[k] for r in rows)),
                                                 worst_case=max(rows, key=lambda r: r[k])['id']) for k in keys}, per_case=rows)
    Path('results/solver_floor.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['summary'], indent=1))


if __name__ == '__main__':
    main()
