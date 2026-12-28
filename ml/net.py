"""The network: a U-Net written directly in JAX. Input: the shape and the speed. Output: air speed (two directions), pressure,
temperature, and two totals (drag, heat lost)."""
import json
import jax, jax.numpy as jnp
import numpy as np
from jax import lax

WIDTHS = (24, 48, 80, 112, 128)


def conv(p, x, stride=1):
    k = p['w'].shape[0]
    x = jnp.pad(x, ((0, 0), (k // 2,) * 2, (k // 2,) * 2, (0, 0)), mode='edge') if k > 1 else x
    return lax.conv_general_dilated(x, p['w'], (stride, stride), 'VALID', dimension_numbers=('NHWC', 'HWIO', 'NHWC')) + p['b']


def norm(p, x, groups=8):
    n, h, w, c = x.shape
    g = x.reshape(n, h, w, groups, c // groups)
    m, v = g.mean((1, 2, 4), keepdims=True), g.var((1, 2, 4), keepdims=True)
    return ((g - m) / jnp.sqrt(v + 1e-5)).reshape(x.shape) * p['s'] + p['o']


def block(p, x):
    h = conv(p['c1'], jax.nn.gelu(norm(p['n1'], x)))
    h = conv(p['c2'], jax.nn.gelu(norm(p['n2'], h)))
    return (conv(p['skip'], x) if 'skip' in p else x) + h


def apply(p, x):
    """x (n, 96, 192, 6) -> pictures (n, 96, 192, 4), totals (n, 2)"""
    solid = x[..., 2:3]
    h, kept = conv(p['in'], x), []
    for d in p['down']:
        h = block(d['b'], h)
        kept.append(h)
        h = conv(d['half'], h, 2) if 'half' in d else h
    h = block(p['mid'], kept.pop())
    totals = h.mean((1, 2)) @ p['tot']['w'] + p['tot']['b']
    for d in p['up']:
        k = kept.pop()
        h = jax.image.resize(h, k.shape[:3] + h.shape[3:], 'bilinear')
        h = block(d, jnp.concatenate([h, k], -1))
    y = conv(p['out'], jax.nn.gelu(norm(p['n'], h)))
    # what we know for certain: no air inside the part, and the part has its own temperature
    return jnp.concatenate([y[..., :3] * (1 - solid), y[..., 3:] * (1 - solid) + solid], -1), totals


def init(key, inputs=6, outputs=4, widths=WIDTHS):
    keys = iter(jax.random.split(key, 200))

    def c(k, a, b, gain=1.):
        return dict(w=jax.random.normal(next(keys), (k, k, a, b)) * gain / jnp.sqrt(k * k * a), b=jnp.zeros(b))

    n = lambda a: dict(s=jnp.ones(a), o=jnp.zeros(a))

    def blk(a, b):
        d = dict(n1=n(a), c1=c(3, a, b), n2=n(b), c2=c(3, b, b, .1))
        return d | (dict(skip=c(1, a, b)) if a != b else {})

    down, a = [], widths[0]
    for i, w in enumerate(widths):
        d = dict(b=blk(a, w))
        if i < len(widths) - 1:
            d['half'] = c(3, w, w)
        down.append(d)
        a = w
    up = []
    for w in widths[-2::-1]:
        up.append(blk(a + w, w))
        a = w
    return dict(**{'in': c(3, inputs, widths[0])}, down=down, mid=blk(widths[-1], widths[-1]), up=up, n=n(widths[0]), out=c(3, widths[0], outputs, .1),
                tot=dict(w=jnp.zeros((widths[-1], 2)), b=jnp.zeros(2)))


def size(p):
    return sum(a.size for a in jax.tree.leaves(p))


def save(p, path, info):
    leaves = jax.tree_util.tree_flatten_with_path(p)[0]
    np.savez(path, info=json.dumps(info), **{jax.tree_util.keystr(k): np.asarray(v, 'f4') for k, v in leaves})


def load(path):
    z = np.load(path)
    like = jax.eval_shape(init, jax.random.key(0))
    return jax.tree_util.tree_map_with_path(lambda k, _: jnp.asarray(z[jax.tree_util.keystr(k)], 'f4'), like)
