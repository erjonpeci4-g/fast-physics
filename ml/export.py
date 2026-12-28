"""Copies what the app needs: the final networks (16-bit) and the example simulations (16-bit).

python -m ml.export
"""
import json
from pathlib import Path
import numpy as np

APP = Path('app')


def main():
    (APP / 'model').mkdir(parents=True, exist_ok=True)
    (APP / 'examples').mkdir(exist_ok=True)
    for f in sorted(Path('runs/final').glob('seed*/weights.npz')):
        z = np.load(f)
        np.savez_compressed(APP / 'model' / f'{f.parent.name}.npz', **{k: z[k] if k == 'info' else z[k].astype('f2') for k in z.files})
    for f in sorted(Path('data/examples').glob('*.json')):
        i = json.loads(f.read_text())
        if i['ok']:
            z = np.load(f.with_suffix('.npz'))
            np.savez_compressed(APP / 'examples' / f'{f.stem}.npz', outline=z['outline'], solid=z['solid'], **{k: z[k].astype('f2') for k in 'uvT'},
                                nu=i['nu'], cd=i['cd'], seconds=i['flow_mesh_s'] + i['flow_solve_s'] + i['heat_s'])


if __name__ == '__main__':
    main()
