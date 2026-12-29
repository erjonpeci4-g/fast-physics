"""The local app: answers a drawn shape with the network, and shows the stored full simulations of the examples."""
import base64, json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ml import data, trust            # noqa: E402
from ml.predict import Networks       # noqa: E402

PORT = 8046
STOPS = (.08, .12, .18, .26, .36, .5, .62)           # metres per second
AIR_STICKINESS, SIZE, AIR_CONDUCTS = 1.5e-5, 1e-3, .026
SWINGS_FROM = .45               # the slowest wind at which one of the study's shapes found no steady flow was 0.459 m/s
NAMES = dict(round='Round', chip='Chip', wing='Wing', wedge='Wedge', moon='Half moon', plus='Plus', star='Star', arrow='Arrow')
TYPES = {'.html': 'text/html; charset=utf-8', '.woff2': 'font/woff2'}


class Unusable(ValueError):
    """Said to the person as it is."""


def clean(points):
    """A drawn line -> an outline like the ones the simulations use: one closed loop, centred, 1 across."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 5000 or not np.isfinite(p).all():
        raise Unusable('Draw one closed shape.')
    q = np.r_[p, p[:1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if s[-1] <= 0:
        raise Unusable('Draw one closed shape.')
    p = np.c_[[np.interp(np.arange(96) * s[-1] / 96, s, q[:, k]) for k in (0, 1)]].T
    for _ in range(2):                                 # takes out the shake of the hand
        p = (np.roll(p, 1, 0) + 2 * p + np.roll(p, -1, 0)) / 4
    return check(p)


def crosses(p):
    a, b = p, np.roll(p, -1, 0)
    side = lambda o, d, q: (d[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (d[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
    A, B, C, D = a[:, None], b[:, None], a[None], b[None]
    hit = (side(A, B, C) * side(A, B, D) < 0) & (side(C, D, A) * side(C, D, B) < 0)
    return bool(hit.any())


def check(p):
    if crosses(p):
        raise Unusable('The line crosses itself. Draw one simple loop.')
    x, y = p.T
    x1, y1 = np.roll(p, -1, 0).T
    c = x * y1 - x1 * y
    area = c.sum() / 2
    size = np.sqrt(((p[:, None] - p[None])**2).sum(-1)).max()
    if abs(area) < .08 * size**2:
        raise Unusable('That shape is too thin. Draw something fuller.')
    middle = np.array([((x + x1) * c).sum(), ((y + y1) * c).sum()]) / (6 * area)
    return ((p if area > 0 else p[::-1]) - middle) / size


def pack(a):
    return base64.b64encode(np.asarray(a, '<f2').tobytes()).decode()


class App:
    def __init__(self):
        self.nets = Networks(sorted((HERE / 'model').glob('*.npz')))
        self.trust = json.loads((HERE.parent / 'results/trust.json').read_text())
        self.examples = {}
        for n in NAMES:
            files = [HERE / 'examples' / f'{n}-{k}.npz' for k in range(len(STOPS))]
            if any(f.exists() for f in files):
                self.examples[n] = np.load(next(f for f in files if f.exists()))['outline']
        round_ = self.examples.get('round')
        t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        round_ = np.c_[np.cos(t), np.sin(t)] / 2 if round_ is None else round_
        self.round_heat = [float(self.ask(round_, w)[0]['nu'][0]) for w in STOPS]

    def ask(self, outline, wind):
        re = wind * SIZE / AIR_STICKINESS
        x = data.inputs(data.signed_distance(outline), re)[None]
        t = time.perf_counter()
        r = self.nets(x)
        return r, x, time.perf_counter() - t

    def estimate(self, outline, stop):
        wind = STOPS[stop]
        r, x, seconds = self.ask(outline, wind)
        solid = x[..., 2] > 0
        y = r['y'][0]
        doubt = np.maximum(trust.expected(self.trust['wind'], r['wind_spread'][0]), trust.expected(self.trust['heat'], r['heat_spread'][0]))
        doubt[solid[0]] = 0
        return dict(outline=np.round(outline, 4).tolist(), u=pack(y[..., 0] + ~solid[0]), v=pack(y[..., 1]), T=pack(y[..., 3]), doubt=pack(doubt),
                    limit=self.trust['spot_limit'], trusted=bool(trust.case_score(r, solid)[0] <= self.trust['case_score_limit']),
                    heat=float(r['nu'][0] * AIR_CONDUCTS), against_round=float(r['nu'][0] / self.round_heat[stop] - 1), seconds=seconds)

    def simulated(self, name, stop, guess):
        f = HERE / 'examples' / f'{name}-{stop}.npz'
        if not f.exists():
            return None
        z = np.load(f)
        solid, y = z['solid'], np.stack([z['u'] - ~z['solid'], z['v'], z['u'] * 0, z['T']], -1)
        g = np.stack([np.frombuffer(base64.b64decode(guess[k]), '<f2').reshape(solid.shape) for k in ('u', 'v', 'T')], -1).astype(float)
        e = data.errors(np.stack([g[..., 0] - ~solid, g[..., 1], 0 * y[..., 2], g[..., 2]], -1)[None], y[None], solid[None])
        return dict(u=pack(z['u']), v=pack(z['v']), T=pack(z['T']), seconds=float(z['seconds']), heat=float(z['nu'] * AIR_CONDUCTS), off_wind=float(e['wind'][0]), off_heat=float(e['heat'][0]))

    def answer(self, q):
        stop = int(q['stop'])
        if not 0 <= stop < len(STOPS):
            raise Unusable('That wind speed is not on the dial.')
        if q.get('example') in self.examples:
            r = self.estimate(self.examples[q['example']], stop)
            s = self.simulated(q['example'], stop, r)
            return dict(r, simulation=s, swinging=s is None, may_swing=False)       # the study found no steady flow there
        return dict(self.estimate(clean(q['points']), stop), simulation=None, swinging=False, may_swing=STOPS[stop] >= SWINGS_FROM)


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind='application/json', code=200):
            body = json.dumps(body).encode() if not isinstance(body, bytes) else body
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/api/state':
                return self.send(dict(stops=STOPS, examples=[dict(id=n, name=NAMES[n], outline=np.round(p, 4).tolist()) for n, p in app.examples.items()]))
            f = HERE / ('page.html' if self.path == '/' else self.path.lstrip('/'))
            if f.suffix not in TYPES or f.parent not in (HERE, HERE / 'fonts') or not f.exists():
                return self.send({'error': 'Not found'}, code=404)
            self.send(f.read_bytes(), TYPES[f.suffix])

        def do_POST(self):
            try:
                n = int(self.headers.get('Content-Length', 0))
                if self.path != '/api/estimate' or n > 500_000:
                    return self.send({'error': 'Not found'}, code=404)
                self.send(app.answer(json.loads(self.rfile.read(n))))
            except Unusable as e:
                self.send({'error': str(e)}, code=400)
            except (KeyError, TypeError, ValueError):
                self.send({'error': 'Draw one closed shape.'}, code=400)

        def log_message(self, *a):
            pass
    return Handler


def serve(port=PORT):
    s = ThreadingHTTPServer(('127.0.0.1', port), make_handler(App()))
    print(f'Fast Physics: http://127.0.0.1:{port}', flush=True)
    s.serve_forever()


if __name__ == '__main__':
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else PORT)
