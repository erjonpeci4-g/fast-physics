"""Loads the trained networks and answers for a batch of shapes: the average answer and how much the networks disagree."""
from pathlib import Path
import jax, jax.numpy as jnp
import numpy as np
from . import net, train

SIGN_X, SIGN_Y = jnp.array([1, 1, 1, 1, 1, -1.]), jnp.array([1, -1., 1, 1])


@jax.jit
def _run(ps, x):
    """Every network looks at the case and at its mirror image; a perfect network would say the same twice."""
    def one(p):
        a, ta = net.apply(p, x)
        b, tb = net.apply(p, x[:, ::-1] * SIGN_X)
        return jnp.stack([a, b[:, ::-1] * SIGN_Y]), jnp.stack([ta, tb])
    y, t = jax.lax.map(one, ps)                        # (networks, 2, cases, ...)
    y, t = y.reshape(-1, *y.shape[2:]), t.reshape(-1, *t.shape[2:])
    m = y.mean(0)
    wind = jnp.sqrt(((y[..., :2] - m[..., :2])**2).sum(-1).mean(0))
    heat = y[..., 3].std(0)
    return m, wind, heat, t.mean(0), t.std(0)


class Networks:
    def __init__(self, files):
        self.files = [Path(f) for f in files]
        ps = [train.load(f) for f in self.files]
        self.ps = jax.tree.map(lambda *a: jnp.stack(a), *ps)

    def __call__(self, x, batch=20):
        parts = [jax.tree.map(np.asarray, _run(self.ps, jnp.asarray(x[i:i + batch]))) for i in range(0, len(x), batch)]
        y, wind, heat, tot, tot_spread = (np.concatenate(p) for p in zip(*parts))
        return dict(y=y, wind_spread=wind, heat_spread=heat, cd=np.exp(tot[:, 0]), nu=np.exp(tot[:, 1]), cd_spread=tot_spread[:, 0], nu_spread=tot_spread[:, 1])


def named(name):
    return Networks(sorted(Path('runs', name).glob('seed*/weights.npz')))
