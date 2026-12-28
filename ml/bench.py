"""How long the network takes for one shape, from outline to answer, warning included.

python -m ml.bench      -> adds a line to results/speed_network.json, named after the device it ran on
"""
import json, os, time
from pathlib import Path
import jax
import numpy as np
from sim.shapes import cases
from . import data
from .predict import named


def main():
    test = [c for c in cases() if c['split'] == 'test'][::4]
    nets = named('final')
    look = lambda c: data.inputs(data.signed_distance(np.array(c['outline'])), c['re'])
    nets(look(test[0])[None])
    t = []
    for c in test:
        s = time.perf_counter()
        nets(look(c)[None])
        t.append(time.perf_counter() - s)
    x = np.stack([look(c) for c in test])[np.arange(200) % len(test)]
    nets(x[:20])
    s = time.perf_counter()
    nets(x)
    many = (time.perf_counter() - s) / len(x)
    name = f'{jax.devices()[0].device_kind}, {os.environ.get("FP_LABEL", "")}'
    f = Path('results/speed_network.json')
    out = json.loads(f.read_text()) if f.exists() else {}
    out[name] = dict(one_shape_median_s=float(np.median(t)), one_shape_max_s=max(t), per_shape_in_bulk_s=many, load=os.getloadavg()[0] if hasattr(os, 'getloadavg') else None)
    f.write_text(json.dumps(out, indent=1))
    print(name, out[name])


if __name__ == '__main__':
    main()
