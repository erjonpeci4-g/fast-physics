"""Trains one network, or several at once with different starting points (seeds).

python -m ml.train --name final --seeds 0 1 2 3 4
python -m ml.train --name no-blob --leave-out blob      the network never sees that family, to learn how wrong it gets on new ones
Saves a checkpoint every few epochs and continues from it.
"""
import argparse, json, pickle, time
from pathlib import Path
import jax, jax.numpy as jnp
import numpy as np
import optax
from . import data, net

RUNS = Path('runs')


def totals(rows):
    return np.log(np.array([[r['cd'], r['nu']] for r in rows], 'f4'))


def loss_fn(p, x, y, t):
    out, tot = net.apply(p, x)
    air = 1 - x[..., 2:3]
    w = air * (1 + 2 * x[..., 1:2])                                # points close to the part count up to three times
    size = (w * jnp.stack([y[..., 0]**2 + y[..., 1]**2] * 2 + [y[..., 2]**2, y[..., 3]**2], -1)).sum((1, 2))
    rel = (w * (out - y)**2).sum((1, 2)) / size                    # each case and quantity counts equally, relative to its own size
    return (rel * jnp.array([1., 1., .5, 1.])).sum(-1).mean() + .1 * ((tot - t)**2).sum(-1).mean()


def flip(x, y):
    """The mirror image of a case is also a correct case: y and the sideways speed change sign."""
    return x[:, ::-1] * jnp.array([1, 1, 1, 1, 1, -1.]), y[:, ::-1] * jnp.array([1, -1., 1, 1])


def make_optimiser(a, steps):
    lr = optax.warmup_cosine_decay_schedule(0. if a.warmup else a.lr, a.lr, a.warmup, steps, a.lr * .01)
    parts = [optax.clip_by_global_norm(a.clip)] if a.clip else []
    return optax.chain(*parts, optax.adamw(lr, b2=.99, weight_decay=a.decay))


def main():
    q = argparse.ArgumentParser()
    q.add_argument('--name', required=True)
    q.add_argument('--seeds', type=int, nargs='+', default=[0])
    q.add_argument('--leave-out', default='')
    q.add_argument('--epochs', type=int, default=200)
    q.add_argument('--batch', type=int, default=8)
    q.add_argument('--lr', type=float, default=2e-3)
    q.add_argument('--warmup', type=int, default=200)
    q.add_argument('--clip', type=float, default=1.)
    q.add_argument('--decay', type=float, default=1e-4)
    q.add_argument('--ema', type=float, default=.998)
    q.add_argument('--fraction', type=float, default=1., help='share of the training shapes to use')
    q.add_argument('--every', type=int, default=10)
    a = q.parse_args()
    print('running on', jax.devices(), flush=True)
    keep = lambda i: i['split'] == 'train' and i['family'] != a.leave_out and int(i['shape'][-2:]) < 24 * a.fraction
    rows, x, y = data.load(keep=keep)
    vrows, vx, vy = data.load(keep=lambda i: i['split'] == 'val' and i['family'] != a.leave_out)
    x, y, t = map(jnp.asarray, (x, y, totals(rows)))
    vx = jnp.asarray(vx)
    per_epoch = len(rows) // a.batch
    opt = make_optimiser(a, a.epochs * per_epoch)

    @jax.jit
    def epoch(state, key):
        def step(s, ik):
            i, k = ik
            p, o, e = s
            bx, by = x[i], y[i]
            f = jax.random.bernoulli(k, .5, (a.batch, 1, 1, 1))
            fx, fy = flip(bx, by)
            l, g = jax.value_and_grad(loss_fn)(p, jnp.where(f, fx, bx), jnp.where(f, fy, by), t[i])
            u, o = opt.update(g, o, p)
            p = optax.apply_updates(p, u)
            e = jax.tree.map(lambda m, n: a.ema * m + (1 - a.ema) * n, e, p)
            return (p, o, e), (l, optax.global_norm(g))
        k1, k2 = jax.random.split(key)
        order = jax.random.permutation(k1, len(rows))[:per_epoch * a.batch].reshape(per_epoch, a.batch)
        return jax.lax.scan(step, state, (order, jax.random.split(k2, per_epoch)))

    predict = jax.jit(net.apply)
    for seed in a.seeds:
        d = RUNS / a.name / f'seed{seed}'
        d.mkdir(parents=True, exist_ok=True)
        if (d / 'weights.npz').exists():
            continue
        key = jax.random.key(1000 + seed)
        p = net.init(jax.random.key(seed))
        state, start, log = (p, opt.init(p), p), 0, []
        if (d / 'resume.pkl').exists():
            state, start, log = pickle.loads((d / 'resume.pkl').read_bytes())
            state = jax.tree.map(jnp.asarray, state)
        print(f'{a.name} seed {seed}: {net.size(p):,} numbers to learn, {len(rows)} training cases, from epoch {start}', flush=True)
        t0 = time.time()
        for n in range(start, a.epochs):
            state, (l, g) = epoch(state, jax.random.fold_in(key, n))
            log.append(dict(epoch=n, loss=float(l.mean()), worst=float(l.max()), grad=float(g.mean()), grad_max=float(g.max()), s=round(time.time() - t0, 1)))
            if (n + 1) % a.every == 0 or n + 1 == a.epochs:
                out = np.concatenate([np.asarray(predict(state[2], vx[i:i + 20])[0]) for i in range(0, len(vx), 20)])
                e = data.errors(out, vy, np.asarray(vx[..., 2] > 0))
                log[-1].update(val_wind=float(e['wind'].mean()), val_wind_worst=float(e['wind'].max()), val_heat=float(e['heat'].mean()))
                print(json.dumps({k: round(v, 5) for k, v in log[-1].items()}), flush=True)
                (d / 'log.json').write_text(json.dumps(log))
                (d / 'resume.pkl').write_bytes(pickle.dumps((jax.tree.map(np.asarray, state), n + 1, log)))
        save(state[2], d / 'weights.npz', dict(vars(a), seed=seed, train_cases=len(rows), seconds=log[-1]['s']))
        (d / 'resume.pkl').unlink(missing_ok=True)


def save(p, path, info):
    leaves = jax.tree_util.tree_flatten_with_path(p)[0]
    np.savez(path, info=json.dumps(info), **{jax.tree_util.keystr(k): np.asarray(v, 'f4') for k, v in leaves})


def load(path):
    z = np.load(path)
    like = jax.eval_shape(net.init, jax.random.key(0))
    return jax.tree_util.tree_map_with_path(lambda k, _: jnp.asarray(z[jax.tree_util.keystr(k)]), like)


if __name__ == '__main__':
    main()
