"""The shapes, and the list of cases to simulate.

Every shape is a closed outline (counter-clockwise points), centred on its centroid and scaled so its longest
extent is 1. In the app, 1 means one millimetre. The wind blows from left to right.
"""
import numpy as np

SEEN = ['ellipse', 'rectangle', 'triangle', 'polygon', 'blob']            # families the network trains on
UNSEEN = ['airfoil', 'halfdisc', 'cross', 'lshape', 'star', 'arrow']      # families it only meets in the test


def area_centroid(p):
    x, y = p.T
    x1, y1 = np.roll(p, -1, 0).T
    c = x * y1 - x1 * y
    a = c.sum() / 2
    return a, np.array([((x + x1) * c).sum(), ((y + y1) * c).sum()]) / (6 * a)


def extent(p):
    return np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)).max()


def normalise(p):
    p = np.asarray(p, float)
    a, c = area_centroid(p)
    if a < 0:
        p = p[::-1]
    return (p - c) / extent(p)


def turn(p, angle):
    c, s = np.cos(angle), np.sin(angle)
    return p @ np.array([[c, s], [-s, c]])


def make(family, rng):
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    angle = rng.uniform(0, 2 * np.pi)
    if family == 'ellipse':
        p = np.c_[np.cos(t), rng.uniform(.25, 1) * np.sin(t)]
    elif family == 'rectangle':
        h = rng.uniform(.2, 1)
        p = np.array([[-1, -h], [1, -h], [1, h], [-1, h]])
    elif family == 'triangle':
        while True:                      # no needles: every corner at least 25 degrees
            p = rng.uniform(-1, 1, (3, 2))
            v = [np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
                 for a, b in ((p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]) for i in range(3))]
            if min(v) > np.radians(25):
                break
    elif family == 'polygon':
        n = rng.integers(5, 9)
        a = np.arange(n) * 2 * np.pi / n
        p = np.c_[np.cos(a), rng.uniform(.5, 1) * np.sin(a)]
    elif family == 'blob':
        while True:
            r = 1 + sum(rng.normal(0, .32 / k) * np.cos(k * t + rng.uniform(0, 2 * np.pi)) for k in range(2, 6))
            if r.min() > .3:
                break
        p = np.c_[r * np.cos(t), r * np.sin(t)]
    elif family == 'airfoil':            # NACA 4-digit, thick, blunt tail so the mesh stays sane
        m, d = rng.uniform(0, .08), rng.uniform(.18, .35)
        x = (1 - np.cos(np.linspace(0, np.pi, 40))) / 2 * .97
        y = 5 * d * (.2969 * np.sqrt(x) - .126 * x - .3516 * x**2 + .2843 * x**3 - .1015 * x**4)
        c = np.where(x < .4, m / .16 * (.8 * x - x**2), m / .36 * (.2 + .8 * x - x**2))
        p = np.r_[np.c_[x, c - y], np.c_[x, c + y][-1:0:-1]]
        angle = rng.uniform(-.45, .45) + (np.pi if rng.random() < .25 else 0)
    elif family == 'halfdisc':
        a = np.linspace(-np.pi / 2, np.pi / 2, 49)
        p = np.c_[np.cos(a) * rng.uniform(.6, 1.2), np.sin(a)]
    elif family == 'cross':
        w = rng.uniform(.22, .4)
        q = np.array([[1, -w], [1, w], [w, w], [w, 1]])
        p = np.concatenate([turn(q[:3], k * np.pi / 2) for k in range(4)])
    elif family == 'lshape':
        w, h = rng.uniform(.25, .45), rng.uniform(.6, 1)
        p = np.array([[0, 0], [1, 0], [1, w], [w, w], [w, h], [0, h]])
    elif family == 'star':
        n, r = rng.integers(4, 7), rng.uniform(.45, .65)
        a = np.arange(2 * n) * np.pi / n
        p = np.c_[np.cos(a), np.sin(a)] * np.where(np.arange(2 * n) % 2, r, 1)[:, None]
    elif family == 'arrow':
        n = rng.uniform(.15, .45)
        p = np.array([[1, 0], [-.8, .75], [-n, 0], [-.8, -.75]])
    else:
        raise ValueError(family)
    return normalise(turn(p, angle))


def cylinder(n=240):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[np.cos(t), np.sin(t)] / 2


# Speeds are Reynolds numbers (speed x size / stickiness of air). For 1 mm in air, 10 means 0.15 m/s.
TRAIN_RE, GAP, OUTSIDE = (5., 35.), (15., 20.), ((3., 4.), (39., 44.))


def seen_speed(rng):
    """Log-uniform between 5 and 35, skipping 15 to 20, which is kept for the test."""
    while True:
        re = np.exp(rng.uniform(*np.log(TRAIN_RE)))
        if not GAP[0] < re < GAP[1]:
            return re


def cases(seed=2026):
    """The whole study as a list of dicts. The split is by shape: all speeds of a shape stay together."""
    rng, out = np.random.default_rng(seed), []

    def add(split, family, i, speeds, p):
        for k, (kind, re) in enumerate(speeds):
            out.append(dict(id=f'{split}-{family}-{i:02d}-{k}', split=split, family=family, shape=f'{split}-{family}-{i:02d}',
                            speed=kind, re=round(float(re), 3), outline=p.round(6).tolist()))

    for split, n in (('train', 24), ('val', 4)):
        for f in SEEN:
            for i in range(n):
                add(split, f, i, [('seen', seen_speed(rng)) for _ in range(3)], make(f, rng))
    for split, families, n in (('test', SEEN, 5), ('test', UNSEEN, 5)):
        for f in families:
            for i in range(n):
                slow_or_fast = OUTSIDE[i % 2]
                add(split, f, i, [('seen', seen_speed(rng)), ('gap', rng.uniform(*GAP)), ('outside', rng.uniform(*slow_or_fast))],
                    make(f, rng))
    return out


# What the app offers. Speeds in metres per second for a part of 1 mm; Re = speed x 0.001 / 0.000015.
STOPS = (.08, .12, .18, .26, .36, .5, .62)          # .26 lies in the gap of the training speeds, .62 beyond them


def re_of(wind):
    return wind * 1e-3 / 1.5e-5


def examples():
    a = np.linspace(-np.pi / 2, np.pi / 2, 49)
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    x = (1 - np.cos(np.linspace(0, np.pi, 40))) / 2 * .97
    y = 1.2 * (.2969 * np.sqrt(x) - .126 * x - .3516 * x**2 + .2843 * x**3 - .1015 * x**4)
    w = .3
    plus = np.concatenate([turn(np.array([[1, -w], [1, w], [w, w]]), k * np.pi / 2) for k in range(4)])
    s = np.arange(10) * np.pi / 5
    return dict(round=normalise(np.c_[np.cos(t), np.sin(t)]),
                chip=normalise(turn(np.array([[-1, -.55], [1, -.55], [1, .55], [-1, .55]]), .3)),
                wing=normalise(turn(np.r_[np.c_[x, -y], np.c_[x, y][-1:0:-1]], -.2)),
                wedge=normalise([[-.6, 0], [.6, -.6], [.6, .6]]),
                moon=normalise(turn(np.c_[np.cos(a), np.sin(a)], np.pi)),
                plus=normalise(turn(plus, .35)),
                star=normalise(turn(np.c_[np.cos(s), np.sin(s)] * np.where(np.arange(10) % 2, .5, 1)[:, None], .2)),
                arrow=normalise(turn(np.array([[1, 0], [-.8, .75], [-.3, 0], [-.8, -.75]]), np.pi)))


def example_cases():
    return [dict(id=f'{n}-{k}', split='example', family=n, shape=n, speed=str(w), re=re_of(w), outline=p.tolist())
            for n, p in examples().items() for k, w in enumerate(STOPS)]



def band(path, w):
    """A strip of width w along a line of points: hooks, zigzags, cups."""
    p = np.asarray(path, float)
    d = np.gradient(p, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None] * w / 2
    return np.r_[p + n, (p - n)[::-1]]


def hard_cases():
    """Shapes picked to be difficult after the test had been scored, to see whether the warning finds bad answers. Never used to choose anything."""
    t = lambda a, b, n=60: np.linspace(np.radians(a), np.radians(b), n)
    arc = lambda a, b, r=1.: np.c_[r * np.cos(t(a, b)), r * np.sin(t(a, b))]
    spiral = np.c_[(1 - .75 * np.linspace(0, 1, 120)) * np.cos(t(0, 500, 120)), (1 - .75 * np.linspace(0, 1, 120)) * np.sin(t(0, 500, 120))]
    wave = np.c_[np.linspace(-1, 1, 90), .3 * np.sin(np.linspace(-1.5 * np.pi, 1.5 * np.pi, 90))]
    comb = [[-1, -.5], [1, -.5], [1, .6], [.75, .6], [.75, -.2], [.12, -.2], [.12, .6], [-.12, .6], [-.12, -.2], [-.75, -.2], [-.75, .6], [-1, .6]]
    key = [[-1, -.35], [-.3, -.35], [-.3, -.08], [1, -.08], [1, .4], [.82, .4], [.82, .08], [-.3, .08], [-.3, .35], [-1, .35]]
    plate = lambda h: np.array([[-1, -h], [1, -h], [1, h], [-1, h]])
    a = {'thin plate': (plate(.05), (0, 45, 90)), 'plate': (plate(.12), (25, 70)), 'cup': (band(arc(60, 300), .16), (0, 90, 180)), 'deep cup': (band(arc(35, 325), .16), (0, 180, 230)),
         'hook': (band(np.r_[[[1.2, 1.], [.7, 1.]], arc(95, 270)], .18), (0, 180)), 'spiral': (band(spiral, .13), (0, 120)), 'wave': (band(wave, .12), (0, 90)),
         'comb': (comb, (0, 90, 270)), 'key': (key, (0, 180)), 'needle': ([[-1, 0], [1, -.09], [1, .09]], (0, 180, 60))}
    return [dict(id=f"{n.replace(' ', '-')}-{d}-{re}", split='hard', family=n, shape=f"{n.replace(' ', '-')}-{d}", speed=str(re), re=float(re),
                 outline=normalise(turn(np.array(p, float), np.radians(d))).tolist()) for n, (p, ds) in a.items() for d in ds for re in (8, 20, 33)]


if __name__ == '__main__':
    import collections
    c = cases()
    print(len(c), collections.Counter((x['split'], x['speed']) for x in c))
