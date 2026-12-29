"""Scores the test once. Everything that can be chosen was fixed before, in results/baselines.json, results/trust.json and runs/final.

python -m ml.score      -> results/test.json (refuses to run twice unless told --again)
"""
import json, sys
from pathlib import Path
import numpy as np
from . import data, trust
from .baselines import fit, look, mirrored
from .predict import named


def ranges(v, groups, rng):
    """95% range of the mean, drawing whole shapes again and again (cases of one shape are not independent)."""
    names = np.unique(groups)
    m = [np.concatenate([v[groups == g] for g in rng.choice(names, len(names))]).mean() for _ in range(2000)]
    return [float(q) for q in np.quantile(m, (.025, .975))]


def summary(e, rows, rng):
    shape = np.array([r['shape'] for r in rows])
    return {k: dict(mean=float(v.mean()), range=ranges(v, shape, rng), median=float(np.median(v)), worst=float(v.max()), worst_case=rows[int(v.argmax())]['id'])
            for k, v in e.items()}


def warning(rows, x, y, r, e, tx, t):
    """How well the warning, exactly as fixed in results/trust.json, points at the wrong cases and the wrong spots."""
    solid = x[..., 2] > 0
    worst = np.maximum(e['wind'], e['heat'])
    bad, s = worst > t['case_limit'], trust.case_score(r, solid)
    flag = s > t['case_score_limit']
    mx, _ = mirrored(tx, np.zeros((1, *y.shape[1:]), 'f4'))
    (a, ra), (b, rb) = look(x), look(mx)
    far = np.sqrt(((a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T).clip(0) + (.2 * (ra[:, None] - rb))**2).min(1)
    ew, eh = trust.spot_errors(r['y'], y)
    lw, lh = trust.expected(t['wind'], r['wind_spread']), trust.expected(t['heat'], r['heat_spread'])
    air, lim = ~solid, t['spot_limit']
    wrong, marked = ((ew > lim) | (eh > lim)) & air, ((lw > lim) | (lh > lim)) & air
    order = np.argsort(s)
    out = dict(bad_cases=int(bad.sum()), caught=int((bad & flag).sum()), good_cases=int((~bad).sum()), false_alarms=int((~bad & flag).sum()),
                          missed=[rows[k]['id'] for k in np.where(bad & ~flag)[0]], auc_disagreement=trust.auc(s, bad), auc_distance_to_known_shapes=trust.auc(far, bad),
                          rank_correlation=trust.rank_corr(s, worst),
                          mean_error_trusted=float(worst[~flag].mean()) if (~flag).any() else None, worst_error_trusted=float(worst[~flag].max()) if (~flag).any() else None,
                          mean_error_flagged=float(worst[flag].mean()) if flag.any() else None,
                          keep_most_trusted_half=float(worst[order[:len(s) // 2]].mean()), least_trusted_half=float(worst[order[len(s) // 2:]].mean()),
                          spots=dict(wrong_share=float(wrong.sum() / air.sum()), marked_share=float(marked.sum() / air.sum()), wrong_and_marked=float((wrong & marked).sum() / max(1, wrong.sum())),
                                     marked_and_wrong=float((wrong & marked).sum() / max(1, marked.sum())), error_under_estimate_wind=float((ew <= lw)[air].mean()), error_under_estimate_heat=float((eh <= lh)[air].mean())))
    return out, s, flag


def main():
    out_file = Path('results/test.json')
    if out_file.exists() and '--again' not in sys.argv:
        sys.exit('The test was already scored. Scoring again and choosing the better run would be cheating.')
    rng = np.random.default_rng(0)
    _, tx, ty = data.load(keep=lambda i: i['split'] == 'train')
    rows, x, y = data.load(keep=lambda i: i['split'] == 'test')
    solid = x[..., 2] > 0
    near, smooth = fit(json.loads(Path('results/baselines.json').read_text()), tx, ty)
    t = json.loads(Path('results/trust.json').read_text())
    r = named('final')(x)
    pred = dict(network=r['y'], nearest=near(x), smooth=smooth(x), nothing=np.where(solid[..., None], [0, 0, 0, 1.], 0 * y).astype('f4'))
    err = {k: data.errors(p, y, solid) for k, p in pred.items()}
    unseen = np.array([i['family'] not in trust.SEEN for i in rows])
    speed = np.array([i['speed'] for i in rows])
    groups = {'all': np.ones(len(rows), bool), 'known families, new shapes': ~unseen, 'new families': unseen,
              **{f'speed: {s}': speed == s for s in ('seen', 'gap', 'outside')},
              'new families at normal speeds': unseen & (speed != 'outside'),
              **{f'family: {f}': np.array([i['family'] == f for i in rows]) for f in sorted({i['family'] for i in rows})}}
    pick = lambda e, m: {k: v[m] for k, v in e.items()}
    out = dict(cases=len(rows), shapes=len({i['shape'] for i in rows}),
               errors={n: {g: summary(pick(e, m), [i for i, k in zip(rows, m) if k], rng) for g, m in groups.items()} for n, e in err.items()})

    cd, nu = (np.array([i[k] for i in rows]) for k in ('cd', 'nu'))
    out['totals'] = {k: dict(mean=float(abs(p / q - 1).mean()), worst=float(abs(p / q - 1).max())) for k, p, q in (('drag', r['cd'], cd), ('heat lost', r['nu'], nu))}
    i = np.argmin(near.distance(x), 1) % len(tx)
    trow = data.load(keep=lambda i: i['split'] == 'train')[0]
    out['totals_nearest'] = {n: dict(mean=float(abs(np.array([trow[j][k] for j in i]) / q - 1).mean())) for n, k, q in (('drag', 'cd', cd), ('heat lost', 'nu', nu))}

    e = err['network']
    out['warning'], s, flag = warning(rows, x, y, r, e, tx, t)
    out['per_case'] = [dict(id=i['id'], re=i['re'], wind=float(e['wind'][k]), heat=float(e['heat'][k]), nearest=float(err['nearest']['wind'][k]), smooth=float(err['smooth']['wind'][k]),
                            score=float(s[k]), flagged=bool(flag[k])) for k, i in enumerate(rows)]
    out_file.write_text(json.dumps(out, indent=1))
    for n in pred:
        print(n, {g: (round(out['errors'][n][g]['wind']['mean'], 4), round(out['errors'][n][g]['heat']['mean'], 4)) for g in list(groups)[:7]})
    print(json.dumps({k: out[k] for k in ('totals', 'totals_nearest', 'warning')}, indent=1))


if __name__ == '__main__':
    main()
