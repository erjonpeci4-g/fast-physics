"""The warning: where, and for which shapes, should the network not be believed?

Several networks answer, each also for the mirror image. Where they disagree, they are guessing. How much disagreement means how much
error is learned on families the networks had never seen (each family is left out of training once), because that is what a
drawn shape is. Nothing here looks at the test.

python -m ml.trust     -> results/trust.json
"""
import json
from pathlib import Path
import numpy as np
from . import data

SEEN = ['ellipse', 'rectangle', 'triangle', 'polygon', 'blob']
SPOT_LIMIT = .10            # a spot is wrong when it is off by more than 10% of the wind speed (or of the temperature difference)
CASE_LIMIT = .05            # a case is bad when its typical (RMS) error is over 5%
CAUGHT = .90                # share of bad cases the warning should catch on the left-out families


def spot_errors(p, y):
    return np.hypot(p[..., 0] - y[..., 0], p[..., 1] - y[..., 1]), np.abs(p[..., 3] - y[..., 3])


def curve(spread, error, bins=40):
    """For each amount of disagreement, the error that 9 out of 10 spots stay under. Never goes down."""
    q = np.unique(np.quantile(spread, np.linspace(0, 1, bins + 1)))
    i = np.clip(np.searchsorted(q, spread, 'right') - 1, 0, len(q) - 2)
    n = np.bincount(i, minlength=len(q) - 1)
    top = np.array([np.quantile(error[i == k], .9) if n[k] else 0 for k in range(len(n))])
    mid = np.array([spread[i == k].mean() if n[k] else 0 for k in range(len(n))])
    return dict(spread=mid.tolist(), error=np.maximum.accumulate(top).tolist())


def expected(c, spread):
    s, e = np.array(c['spread']), np.array(c['error'])
    out = np.interp(spread, s, e)
    return np.where(spread > s[-1], e[-1] * spread / s[-1], out)


def case_score(r, solid):
    air = ~solid
    rms = lambda a: np.sqrt((a**2 * air).sum((1, 2)) / air.sum((1, 2)))
    return np.maximum(rms(r['wind_spread']), rms(r['heat_spread']))


def auc(score, bad):
    """Chance that a bad case gets a higher score than a good one. 0.5 is guessing."""
    a, b = score[bad], score[~bad]
    return float((a[:, None] > b).mean() + .5 * (a[:, None] == b).mean()) if len(a) and len(b) else None


def rank_corr(a, b):
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(r(a), r(b))[0, 1])


def left_out():
    """Predictions for every training family by the networks that never saw it."""
    from .baselines import look, mirrored
    from .predict import named
    out = []
    for f in SEEN:
        rows, x, y = data.load(keep=lambda i: i['split'] == 'train' and i['family'] == f)
        ox, _ = mirrored(data.load(keep=lambda i: i['split'] == 'train' and i['family'] != f)[1], y[:1])
        r = named(f'no-{f}')(x)
        (a, ra), (b, rb) = look(x), look(ox)
        r['far'] = np.sqrt((a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T + (.2 * (ra[:, None] - rb))**2).min(1)
        out.append((f, rows, x, y, r))
    return out


def main():
    groups = left_out()
    solid = np.concatenate([g[2][..., 2] > 0 for g in groups])
    y = np.concatenate([g[3] for g in groups])
    r = {k: np.concatenate([g[4][k] for g in groups]) for k in groups[0][4]}
    e = data.errors(r['y'], y, solid)
    worst = np.maximum(e['wind'], e['heat'])
    bad, s = worst > CASE_LIMIT, case_score(r, solid)
    fam = np.concatenate([[g[0]] * len(g[1]) for g in groups])
    limit = float(np.quantile(s[bad], 1 - CAUGHT))
    ew, eh = spot_errors(r['y'], y)
    keep = ~solid & (np.random.default_rng(0).random(solid.shape) < .2)
    out = dict(spot_limit=SPOT_LIMIT, case_limit=CASE_LIMIT, wind=curve(r['wind_spread'][keep], ew[keep]), heat=curve(r['heat_spread'][keep], eh[keep]),
               case_score_limit=limit,
               left_out=dict(cases=len(s), bad=int(bad.sum()), caught=int((bad & (s > limit)).sum()), false_alarms=int((~bad & (s > limit)).sum()),
                             auc_disagreement=auc(s, bad), auc_distance_to_known_shapes=auc(r['far'], bad), rank_correlation=rank_corr(s, worst),
                             by_family={f: dict(cases=int((fam == f).sum()), bad=int(bad[fam == f].sum()), wind=float(e['wind'][fam == f].mean()), heat=float(e['heat'][fam == f].mean())) for f in SEEN}))
    Path('results/trust.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['left_out'], indent=1), 'limit', limit)


if __name__ == '__main__':
    main()
