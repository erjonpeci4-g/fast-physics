"""Builds dist/fast-physics.zip: the app, the trained networks and the example simulations. No simulation software, no training data."""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ['start.py', 'requirements.txt', 'README.md', 'PLAN.md', 'EXPLAIN.md', 'SKILLS.md', 'handoff/shots/2-star-unsure-spots.png', 'results/trust.json', 'app/server.py', 'app/page.html',
         'ml/__init__.py', 'ml/data.py', 'ml/net.py', 'ml/predict.py', 'ml/trust.py',
         *(p.relative_to(HERE).as_posix() for d in ('app/fonts', 'app/model', 'app/examples') for p in sorted((HERE / d).iterdir()))]

out = HERE / 'dist/fast-physics.zip'
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(HERE / f, f'fast-physics/{f}')
print(out, f'{out.stat().st_size / 2**20:.1f} MB')
