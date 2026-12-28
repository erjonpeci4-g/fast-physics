"""What you can do without a neural network. Both get the same mirrored copies of the training cases as the network.

nearest:  take the simulated cases whose shape and speed look most alike and blend them
smooth:   compress the pictures (PCA) and fit a smooth curve through the cases (kernel ridge regression)
Their settings are chosen on the validation cases, never on the test.

python -m ml.baselines      -> results/baselines.json
"""
import json
from pathlib import Path
import numpy as np
from . import data


def mirrored(x, y):
    fx, fy = x[:, ::-1].copy(), y[:, ::-1].copy()
    fx[..., 5] *= -1
    fy[..., 1] *= -1
    return np.concatenate([x, fx]), np.concatenate([y, fy])


def look(x):
    """The shape as numbers to compare: its distance field near the part, on a coarser picture, plus the speed."""
    s = np.concatenate([x[..., 0], x[..., 1]], 1)[:, ::4, ::4].reshape(len(x), -1)
    return s / np.sqrt(s.shape[1]), x[:, 0, 0, 3]


def finish(y, x):
    solid = x[..., 2] > 0
    y = y.copy()
    y[solid] = (0, 0, 0, 1)
    return y


class Nearest:
    def __init__(self, x, y, k, weight):
        self.s, self.r = look(x)
        self.y, self.k, self.weight = y, k, weight

    def distance(self, x):
        s, r = look(x)
        return np.sqrt((((s[:, None] - self.s[None])**2).sum(-1) if len(s) < 40 else
                        (s**2).sum(1)[:, None] + (self.s**2).sum(1) - 2 * s @ self.s.T).clip(0) + (self.weight * (r[:, None] - self.r))**2)

    def __call__(self, x):
        d = self.distance(x)
        i = np.argsort(d, 1)[:, :self.k]
        w = 1 / (np.take_along_axis(d, i, 1) + 1e-6)
        w /= w.sum(1, keepdims=True)
        return finish(np.einsum('nk,nk...->n...', w, self.y[i]).astype('f4'), x)


class Smooth:
    known = None

    def __init__(self, x, y, parts, weight, width, ridge):
        s, r = look(x)
        self.weight, self.width = weight, width
        self.a = np.c_[s, weight * r]
        flat = y.reshape(len(y), -1)
        self.mean = flat.mean(0)
        g = flat - self.mean
        if Smooth.known is None or Smooth.known[0] is not y:             # the slow part, the same for every setting
            Smooth.known = (y, *np.linalg.eigh(g @ g.T))
        _, val, vec = Smooth.known
        keep = np.argsort(-val)[:parts]
        coef = vec[:, keep] * np.sqrt(val[keep].clip(1e-12))
        self.basis = (vec[:, keep] / np.sqrt(val[keep].clip(1e-12))).T @ g
        K = self.kernel(self.a, self.a)
        self.c = np.linalg.solve(K + ridge * np.eye(len(K)), coef)

    def kernel(self, a, b):
        d = ((a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T).clip(0)
        return np.exp(-np.sqrt(d) / self.width) * (1 + np.sqrt(d) / self.width)

    def __call__(self, x):
        s, r = look(x)
        out = self.mean + self.kernel(np.c_[s, self.weight * r], self.a) @ self.c @ self.basis
        return finish(out.reshape(len(x), *x.shape[1:3], 4).astype('f4'), x)


def fit(best, x, y):
    x, y = mirrored(x, y)
    return Nearest(x, y, **best['nearest']['settings']), Smooth(x, y, **best['smooth']['settings'])


def main():
    _, x, y = data.load(keep=lambda i: i['split'] == 'train')
    _, vx, vy = data.load(keep=lambda i: i['split'] == 'val')
    solid = vx[..., 2] > 0
    mx, my = mirrored(x, y)
    score = lambda m: {k: float(v.mean()) for k, v in data.errors(m(vx), vy, solid).items()}
    best = {}
    options = dict(nearest=[(Nearest, dict(k=k, weight=w)) for k in (1, 2, 3, 5, 8) for w in (.05, .1, .2, .4)],
                   smooth=[(Smooth, dict(parts=p, weight=w, width=s, ridge=r)) for p in (100, 200, 400) for w in (.03, .1, .3) for s in (.7, 1.5, 3., 6.)
                           for r in (1e-6, 1e-5, 1e-4, 1e-3)])
    for name, tries in options.items():
        got = [(score(m(mx, my, **s)), s) for m, s in tries]
        e, s = min(got, key=lambda g: g[0]['wind_rel'] + g[0]['heat_rel'])
        best[name] = dict(settings=s, validation=e)
        print(name, s, e, flush=True)
    Path('results/baselines.json').write_text(json.dumps(best, indent=1))


if __name__ == '__main__':
    main()
