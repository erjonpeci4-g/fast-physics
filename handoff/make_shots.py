"""Takes the pictures in handoff/shots from the running app.

python app/server.py, then: uv run --no-project --with playwright==1.49.1 python handoff/make_shots.py
"""
import math
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).parent / 'shots'


def cup():
    """A cup drawn by hand, open towards the wind."""
    a = [math.radians(d) for d in range(-120, 121, 6)]
    wobble = lambda i: 1 + .015 * math.sin(i * 1.7)
    outer = [(1.12 * wobble(i) * math.cos(t), 1.12 * wobble(i) * math.sin(t)) for i, t in enumerate(a)]
    inner = [(.86 * wobble(i) * math.cos(t), .86 * wobble(i) * math.sin(t)) for i, t in enumerate(a)]
    return outer + inner[::-1]


def pebble():
    return [((1.05 + .22 * math.sin(2 * t + .6) + .1 * math.cos(3 * t)) * math.cos(t), (.78 + .15 * math.cos(t)) * math.sin(t)) for t in (i * math.pi / 40 for i in range(80))]


def dumbbell():
    q = []
    for i in range(120):
        t, a = i * math.pi / 60, math.radians(70)
        x, y = math.cos(t), (.18 + .35 * math.cos(t)**2) * math.copysign(abs(math.sin(t))**.6, math.sin(t))
        q.append((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)))
    return q


with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport=dict(width=1600, height=1000))
    said = []
    page.on('console', lambda m: said.append(m.text) if m.type == 'error' else None)
    page.on('pageerror', lambda e: said.append(str(e)))

    def ready():
        page.wait_for_timeout(300)
        page.wait_for_function("document.querySelector('#t1').textContent && document.querySelector('#say').textContent != 'Estimating'")
        page.wait_for_timeout(3500)

    def shot(name):
        ready()
        page.screenshot(path=OUT / f'{name}.png')
        print(name, '|', page.inner_text('#say'), '|', page.inner_text('#more'))

    def example(name, stop):
        page.click(f'#shapes button:has-text("{name}")')
        page.fill('#wind', str(stop))

    def draw(points):
        page.click('#draw')
        page.wait_for_timeout(300)
        r = page.locator('#c1').bounding_box()
        at = lambda q: (r['x'] + r['width'] * .27 + q[0] * r['height'] * .2, r['y'] + r['height'] * .5 - q[1] * r['height'] * .2)
        page.mouse.move(*at(points[0]))
        page.mouse.down()
        for q in points[1:]:
            page.mouse.move(*at(q))
        page.mouse.up()

    page.goto('http://127.0.0.1:8046')
    ready()
    example('Wedge', 4)
    shot('1-wedge-beside-simulation')
    example('Star', 6)
    shot('2-star-unsure-spots')
    example('Half moon', 6)
    shot('3-half-moon-no-steady-answer')
    page.fill('#wind', '3')
    ready()
    draw(pebble())
    shot('4-drawn-shape')
    draw(cup())
    shot('5-drawn-cup-not-trusted')
    page.fill('#wind', '5')
    ready()
    draw(dumbbell())
    shot('6-drawn-dumbbell-air-may-swing')
    page.set_viewport_size(dict(width=390, height=844))
    page.goto('http://127.0.0.1:8046')
    ready()
    example('Star', 5)
    ready()
    page.screenshot(path=OUT / 'phone.png', full_page=True)
    print('wider than the phone:', page.evaluate('document.documentElement.scrollWidth>innerWidth'), 'errors:', said)
    b.close()
