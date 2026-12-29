"""Checks that need no simulation software: shapes, splits, the picture maths, the app's own rules."""
import base64, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml import data, trust                     # noqa: E402
from sim import shapes                         # noqa: E402

sys.path.insert(0, str(ROOT / 'app'))
import server                                  # noqa: E402

CASES = shapes.cases()


def test_no_shape_is_in_two_splits():
    where, seen = defaultdict(set), {}
    for c in CASES:
        where[c['shape']].add(c['split'])
        key = json.dumps(c['outline'])
        assert seen.setdefault(key, c['shape']) == c['shape']       # no two shapes are secretly the same
    assert all(len(s) == 1 for s in where.values())


def test_new_families_and_speeds_never_reach_training():
    for c in CASES:
        if c['split'] != 'test':
            assert c['family'] in shapes.SEEN and 5 <= c['re'] <= 35 and not 15 < c['re'] < 20


def test_cases_are_the_same_every_time():
    assert CASES == shapes.cases()


@pytest.mark.parametrize('c', CASES[::13], ids=lambda c: c['id'])
def test_outline_is_centred_one_across_and_simple(c):
    p = np.array(c['outline'])
    area, middle = shapes.area_centroid(p)
    assert area > .05 and abs(middle).max() < 1e-4 and abs(shapes.extent(p) - 1) < 1e-4
    assert not server.crosses(p)


def test_distance_of_a_circle():
    d = data.signed_distance(shapes.cylinder(720))
    assert abs(d - (np.hypot(data.X, data.Y) - .5)).max() < 1e-3


def test_mirror_image_of_the_inputs():
    from ml.baselines import mirrored
    p = np.array(CASES[0]['outline'])
    x = data.inputs(data.signed_distance(p), 12.)[None]
    want = data.inputs(data.signed_distance((p * [1, -1])[::-1]), 12.)
    got = mirrored(x, np.zeros((1, 96, 192, 4), 'f4'))[0][1]
    assert abs(got - want).max() < 1e-4


def test_errors_ignore_the_inside_and_see_the_outside():
    solid = np.zeros((1, 96, 192), bool)
    solid[:, :48] = True
    a = np.ones((1, 96, 192, 4), 'f4')
    b = a.copy()
    b[:, :48] += 9
    assert data.errors(b, a, solid)['wind'][0] == 0
    b[:, 48:, :, 0] += .3
    assert abs(data.errors(b, a, solid)['wind'][0] - .3) < 1e-6


def test_warning_score():
    s, bad = np.array([1, 2, 3, 4.]), np.array([0, 0, 1, 1], bool)
    assert trust.auc(s, bad) == 1 and trust.auc(-s, bad) == 0 and trust.auc(s * 0, bad) == .5
    c = trust.curve(np.linspace(0, 1, 4000), np.linspace(0, 2, 4000))
    e = trust.expected(c, np.linspace(0, 3, 50))
    assert (np.diff(e) >= 0).all() and e[-1] > 5


def test_drawn_line_becomes_a_clean_outline():
    t = np.linspace(0, 2 * np.pi, 300)
    p = server.clean((np.c_[np.cos(t) * 40 + 200, np.sin(t) * 25 + 90]).tolist())
    assert p.shape == (96, 2) and abs(shapes.extent(p) - 1) < 1e-6 and abs(shapes.area_centroid(p)[1]).max() < 1e-6


@pytest.mark.parametrize('bad', [[], [[0, 0], [1, 1]], [[0, 0]] * 9, [[0, 0], [1, 1], [1, 0], [0, 1]], [[0, 0], [1, .001], [2, 0]],
                                 [[0, 0], [float('nan'), 1], [1, 0]], 'hello', [[1, 2, 3]] * 5])
def test_bad_drawings_get_a_plain_answer(bad):
    with pytest.raises(ValueError):
        server.clean(bad)


needs_model = pytest.mark.skipif(not list((ROOT / 'app/model').glob('*.npz')) or not (ROOT / 'results/trust.json').exists(), reason='no trained networks here')


@pytest.fixture(scope='module')
def app():
    return server.App()


@needs_model
def test_every_example_is_close_to_its_simulation_or_marked(app):
    for name in server.NAMES:
        for stop in range(len(server.STOPS)):
            r = app.answer(dict(example=name, stop=stop))
            s = r['simulation']
            assert (s is None) == r['swinging'] == ((name, stop) == ('moon', 6)), (name, stop)       # the one example with no steady flow
            if s is None:
                continue
            if r['trusted']:
                assert max(s['off_wind'], s['off_heat']) < .05, (name, stop)


def dumbbell():
    """Found by a reviewer: at 0.5 m/s its simulation never settles, yet the networks agree with each other."""
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    p = np.c_[np.cos(t), (.18 + .35 * np.cos(t)**2) * np.sign(np.sin(t)) * abs(np.sin(t))**.6]
    return shapes.turn(p, np.radians(70)).tolist()


@needs_model
def test_drawn_shapes_say_when_the_air_may_swing(app):
    for stop, wind in enumerate(server.STOPS):
        r = app.answer(dict(points=dumbbell(), stop=stop))
        assert r['may_swing'] == (wind >= .5) and r['simulation'] is None, wind
        assert not app.answer(dict(example='chip', stop=stop))['may_swing']      # its simulation settled and is shown beside it


def test_the_swing_note_starts_below_every_unsettled_case():
    folders = [ROOT / 'data' / d for d in ('cases', 'examples', 'hard')]
    if not all(f.exists() for f in folders):
        pytest.skip('no simulations here')
    re = {c['id']: c['re'] for c in CASES + shapes.example_cases() + shapes.hard_cases()}
    slowest = min(re[f.stem] for d in folders for f in d.glob('*.json') if not json.loads(f.read_text())['ok']) * server.AIR_STICKINESS / server.SIZE
    assert server.SWINGS_FROM <= slowest


def test_the_page_never_says_trust_when_the_air_may_swing():
    page = (ROOT / 'app/page.html').read_text(encoding='utf-8')
    assert "now.may_swing?'Right only if the air stays steady':'You can trust this estimate'" in page
    assert page.count('You can trust this estimate') == 1


@needs_model
def test_mirrored_drawing_gives_the_mirrored_answer(app):
    p = np.array(app.examples['chip'])
    a, b = app.estimate(p, 2), app.estimate((p * [1, -1])[::-1], 2)
    u, v = (np.frombuffer(base64.b64decode(r['u']), '<f2').reshape(96, 192).astype(float) for r in (a, b))
    assert abs(u - v[::-1]).max() < .02
    assert abs(a['heat'] / b['heat'] - 1) < .01


@needs_model
def test_same_question_same_answer(app):
    a, b = app.estimate(app.examples['star'], 3), app.estimate(app.examples['star'], 3)
    assert all(a[k] == b[k] for k in a if k != 'seconds')
