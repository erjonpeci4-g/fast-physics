"""Simulates every case of the study, saves each one as it finishes, and skips what is already there.

python -m sim.run_cases                 all cases with OpenFOAM and FEniCSx      -> data/cases/<id>.npz
python -m sim.run_cases --check         a fixed subset again with SU2 and Elmer  -> data/checks/<id>.npz
python -m sim.run_cases --coarse        test cases on coarser meshes, to compare speed at equal error -> data/coarse/
python -m sim.run_cases --examples      the shapes shown in the app at every speed of its dial
python -m sim.run_cases --hard          difficult shapes, to test the warning    -> data/hard/
"""
import argparse, json, tempfile, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from . import grid
from .shapes import cases, example_cases, hard_cases

DATA = Path('data')


def fields(outline, wind, temperature):
    """The picture the network learns: solid, u, v, p, T."""
    solid, u, v, p = grid.picture(outline, wind)
    X, Y = grid.centres()
    T = temperature(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
    T[solid] = 1
    bad = np.isnan(T)
    T[bad] = 1                              # slivers right at a corner
    return dict(solid=solid, u=u.astype('f4'), v=v.astype('f4'), p=p.astype('f4'), T=T.astype('f4')), int(bad.sum())


def main_pair(case, work, fine=1., wall=.03):
    from . import heat_fenics, openfoam
    p = np.array(case['outline'])
    f = openfoam.flow(p, case['re'], work, fine, wall=wall)
    t = time.perf_counter()
    wind = grid.Wind(p, f)
    T, h = heat_fenics.heat(p, case['re'], wind, work, fine, wall=wall)
    heat_s = time.perf_counter() - t
    pic, slivers = fields(p, wind, lambda xy: heat_fenics.at(T, xy))
    if h['low'] < -.02 or h['high'] > 1.02:
        raise RuntimeError(f'temperature outside its limits: {h["low"]:.3f} to {h["high"]:.3f}')
    return pic, dict(cd=f['cd'], nu=h['nu'], cells=f['cells'], iterations=f['iterations'], flow_mesh_s=f['mesh_s'], flow_solve_s=f['solve_s'],
                     heat_s=heat_s, slivers=slivers, low=h['low'], high=h['high']), wind


def check_pair(case, work):
    """Airflow again with SU2. Heat again with Elmer, on the same OpenFOAM wind, so only the heat solver differs."""
    from scipy.interpolate import LinearNDInterpolator
    from . import heat_elmer, openfoam, su2
    p = np.array(case['outline'])
    s = su2.flow(p, case['re'], work)
    if not s['settled']:
        raise openfoam.NotSteady('SU2 did not settle')
    wind = grid.Wind(p, openfoam.flow(p, case['re'], work))
    nodes, T, h = heat_elmer.heat(p, case['re'], wind, work)
    pic, _ = fields(p, grid.Wind(p, s), LinearNDInterpolator(nodes, T))
    return pic, dict(cd=s['cd'], nu=h['nu'], su2_s=s['total_s'], elmer_s=h['total_s'])


def one(job):
    case, mode, folder, fine = job
    from .openfoam import NotSteady
    t = time.time()
    out = Path(folder) / case['id']
    try:
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            pic, info = (check_pair(case, d) if mode == 'check' else main_pair(case, d, fine)[:2])
        info.update({k: case[k] for k in ('id', 'split', 'family', 'shape', 'speed', 're')}, ok=True, total_s=time.time() - t)
        np.savez_compressed(out.with_suffix('.tmp.npz'), outline=np.array(case['outline']), **pic)
        out.with_suffix('.tmp.npz').replace(out.with_suffix('.npz'))
    except NotSteady as e:
        info = dict(id=case['id'], ok=False, why=f'no steady flow: {e}', total_s=time.time() - t)
    except Exception as e:
        info = dict(id=case['id'], ok=False, why=f'{type(e).__name__}: {str(e)[-600:]}', total_s=time.time() - t)
    out.with_suffix('.json').write_text(json.dumps(info))
    return info


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--check', action='store_true')
    a.add_argument('--examples', action='store_true')
    a.add_argument('--hard', action='store_true')
    a.add_argument('--coarse', type=float, nargs='*')
    a.add_argument('--workers', type=int, default=3)
    a.add_argument('--limit', type=int)
    a.add_argument('--minutes', type=float, default=80)
    a = a.parse_args()
    todo = cases()
    jobs = []
    if a.check:                      # one speed of every fourth training shape, and one speed of every test shape
        pick = [c for c in todo if (c['split'] == 'train' and int(c['shape'][-2:]) % 6 == 0 and c['id'].endswith('-0'))
                or (c['split'] == 'test' and c['id'].endswith(f"-{int(c['shape'][-2:]) % 3}"))]
        jobs = [(c, 'check', DATA / 'checks', 1.) for c in pick]
    elif a.examples:
        jobs = [(c, 'main', DATA / 'examples', 1.) for c in example_cases()]
    elif a.hard:
        jobs = [(c, 'main', DATA / 'hard', 1.) for c in hard_cases()]
    elif a.coarse is not None:
        jobs = [(c, 'coarse', DATA / f'coarse/{f}', f) for f in a.coarse for c in todo if c['split'] == 'test']
    else:
        rng = np.random.default_rng(0)       # shuffled, so stopping early still leaves every family covered
        jobs = [(todo[i], 'main', DATA / 'cases', 1.) for i in rng.permutation(len(todo))]
    for _, _, d, _ in jobs:
        d.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in jobs if not (j[2] / f"{j[0]['id']}.json").exists()][:a.limit]
    print(f'{len(jobs)} to do', flush=True)
    start, bad = time.time(), 0
    # ProcessPoolExecutor with max_tasks_per_child hung here once its first workers had retired; Pool replaces them
    with get_context('spawn').Pool(a.workers, maxtasksperchild=20) as pool:
        for n, r in enumerate(pool.imap_unordered(one, jobs), 1):
            bad += not r['ok']
            if not r['ok'] or n % 25 == 0 or n <= 3:
                print(f"{n}/{len(jobs)} {time.time() - start:.0f}s {r['id']} " + (f"{r['total_s']:.1f}s" if r['ok'] else r['why']), flush=True)
            if time.time() - start > a.minutes * 60:
                print('stopped at the time limit; run again to continue')
                return
    print(f'done, {bad} failed')


if __name__ == '__main__':
    main()
