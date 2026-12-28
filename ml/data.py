"""Turns the simulations into arrays, and an outline into what the network sees."""
import json
from pathlib import Path
import numpy as np

NX, NY = 192, 96
X0, X1, Y0, Y1 = -1.5, 4.5, -1.5, 1.5
X, Y = np.meshgrid(X0 + (np.arange(NX) + .5) * (X1 - X0) / NX, Y0 + (np.arange(NY) + .5) * (Y1 - Y0) / NY)
FIELDS = ('u', 'v', 'p', 'T')


def signed_distance(outline):
    """Distance from every picture point to the outline: negative inside the shape."""
    a = np.asarray(outline, float)
    d, inside = np.full(X.shape, np.inf), np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(a, np.roll(a, -1, 0)):
        ex, ey = x1 - x0, y1 - y0
        t = np.clip(((X - x0) * ex + (Y - y0) * ey) / (ex * ex + ey * ey + 1e-30), 0, 1)
        d = np.minimum(d, np.hypot(X - x0 - t * ex, Y - y0 - t * ey))
        if y0 != y1:
            inside ^= ((y0 > Y) != (y1 > Y)) & (X < (Y - y0) * ex / ey + x0)
    return np.where(inside, -d, d).astype('f4')


def inputs(sdf, re):
    """Channels: distance (two scales), solid, speed, place. Shape (NY, NX, 6)."""
    return np.stack([np.clip(sdf, -.5, 3), np.exp(-np.maximum(sdf, 0) * 6), (sdf < 0).astype('f4'),
                     np.full_like(sdf, (np.log(re) - 2.6) / .7), X.astype('f4') / 3 - .5, Y.astype('f4') / 1.5], -1).astype('f4')


def pressure_scale(re):
    """Slow air is stickier, so pressure in units of wind speed squared grows as speed falls."""
    return .5 + 4 / np.asarray(re, 'f4')


def load(folder='data/cases', keep=lambda i: True):
    """Every finished case that `keep` accepts, in a fixed order."""
    rows, x, y = [], [], []
    for f in sorted(Path(folder).glob('*.json')):
        i = json.loads(f.read_text())
        if not i['ok'] or not keep(i):
            continue
        z = np.load(f.with_suffix('.npz'))
        s = signed_distance(z['outline'])
        i['outline'] = z['outline']
        rows.append(i)
        x.append(inputs(s, i['re']))
        y.append(np.stack([z['u'] - (s >= 0), z['v'], z['p'] / pressure_scale(i['re']), z['T']], -1))    # u as the change from free wind
    return rows, np.stack(x), np.stack(y).astype('f4')


def errors(pred, true, solid):
    """Per case, over the air in the picture. Speeds are in wind speeds and heat in units of the part's extra temperature."""
    air = ~solid
    dv = np.hypot(pred[..., 0] - true[..., 0], pred[..., 1] - true[..., 1])
    dT = np.abs(pred[..., 3] - true[..., 3])
    dp = np.abs(pred[..., 2] - true[..., 2])
    size = np.hypot(true[..., 0], true[..., 1])
    rms = lambda a: np.sqrt((a**2 * air).sum((1, 2)) / air.sum((1, 2)))
    top = lambda a: np.array([np.quantile(q[m], .99) for q, m in zip(a, air)])
    return dict(wind=rms(dv), wind_rel=rms(dv) / rms(size), wind_p99=top(dv), heat=rms(dT), heat_rel=rms(dT) / rms(true[..., 3]), heat_p99=top(dT), pressure=rms(dp))
