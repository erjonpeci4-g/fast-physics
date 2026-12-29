"""Difficult shapes, picked after the test, only to see whether the warning finds the bad answers. The networks and limits are the same as in the test.

python -m ml.hard     -> results/hard.json
"""
import json
from pathlib import Path
import numpy as np
from . import data
from .predict import named
from .score import summary, warning


def main():
    t = json.loads(Path('results/trust.json').read_text())
    tx = data.load(keep=lambda i: i['split'] == 'train')[1]
    rows, x, y = data.load('data/hard')
    r = named('final')(x)
    e = data.errors(r['y'], y, x[..., 2] > 0)
    w, s, flag = warning(rows, x, y, r, e, tx, t)
    tried = len(list(Path('data/hard').glob('*.json')))
    fam = np.array([i['family'] for i in rows])
    out = dict(cases=len(rows), no_steady_answer=tried - len(rows), errors=summary(e, rows, np.random.default_rng(0)), warning=w,
               by_family={f: dict(cases=int((fam == f).sum()), wind=float(e['wind'][fam == f].mean()), heat=float(e['heat'][fam == f].mean()), flagged=int(flag[fam == f].sum())) for f in dict.fromkeys(fam)},
               per_case=[dict(id=i['id'], re=i['re'], wind=float(e['wind'][k]), heat=float(e['heat'][k]), score=float(s[k]), flagged=bool(flag[k])) for k, i in enumerate(rows)])
    Path('results/hard.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('cases', 'no_steady_answer', 'warning', 'by_family')}, indent=1))
    print({k: (round(v['mean'], 4), round(v['worst'], 4), v['worst_case']) for k, v in out['errors'].items()})


if __name__ == '__main__':
    main()
