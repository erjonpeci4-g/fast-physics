"""Proves each solver on problems with a known answer before anything is built on it.

python -m sim.validate      (inside the solver container; a few minutes, three at a time) -> results/validation.json
"""
import json, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import gmsh
import numpy as np
from . import heat_elmer, heat_fenics, mesh, openfoam, su2
from .grid import Wind
from .shapes import cylinder

# Ghia, Ghia and Shin (1982): air speed on the vertical centre line of a box whose lid slides, Re = 100
GHIA = np.array([[.0547, -.03717], [.0625, -.04192], [.0703, -.04775], [.1016, -.06434], [.1719, -.10150], [.2813, -.15662],
                 [.4531, -.21090], [.5, -.20581], [.6172, -.13641], [.7344, .00332], [.8516, .23151], [.9531, .68717],
                 [.9609, .73722], [.9688, .78871], [.9766, .84123]])
# Round cylinder in open air, ranges over published studies. Drag: Dennis and Chang 1970, Fornberg 1980, Taira and Colonius 2007,
# Linnick and Fasel 2005. Heat (Nusselt number, Pr 0.7): Biswas and Sarkar, Jafroudi and Yang, Apelt and Ledwich, arXiv 2303.17562.
CYLINDER = {20: dict(cd=(2.00, 2.06), nu=(2.43, 2.46)), 40: dict(cd=(1.498, 1.54), nu=(3.20, 3.26))}


def plane(path, holes, tags, h):
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    g, ids = gmsh.model.geo, []
    for pts in holes:
        p = [g.addPoint(x, y, 0, h) for x, y in pts]
        ids.append([g.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])])
    s = g.addPlaneSurface([g.addCurveLoop(i) for i in ids])
    g.synchronize()
    for tag, (k, js) in tags.items():
        gmsh.model.addPhysicalGroup(1, [ids[k][j] for j in js], tag, f'b{tag}')
    gmsh.model.addPhysicalGroup(2, [s], 9, 'air')
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 1)
    gmsh.model.mesh.generate(2)
    gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
    gmsh.write(str(path))
    gmsh.finalize()


SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def cavity_openfoam(n, d):
    d = Path(d) / 'cav'
    openfoam.control(d, 5000, 'fixed')
    openfoam.numerics(d, 1e-7)
    openfoam.write(d, 'system/blockMeshDict', 'dictionary', f'''
vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 .1) (1 0 .1) (1 1 .1) (0 1 .1));
blocks (hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1)); edges ();
boundary ( lid {{ type wall; faces ((3 7 6 2)); }} fixed {{ type wall; faces ((0 4 7 3) (2 6 5 1) (1 5 4 0)); }}
 frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }} );
''')
    openfoam.physics(d, .01, dict(lid=('type fixedValue; value uniform (1 0 0);', 'type zeroGradient;'),
                                  fixed=('type noSlip;', 'type zeroGradient;'), frontAndBack=('type empty;', 'type empty;')))
    f = d / '0/U'
    f.write_text(f.read_text().replace('internalField uniform (1 0 0)', 'internalField uniform (0 0 0)'))
    openfoam.sh('blockMesh', d)
    r = openfoam.solve(d, 5000)
    assert r['settled']
    U = openfoam.foam_field(d / str(r['iterations']) / 'U')[:, 0].reshape(n, n)
    mid = U[:, n // 2 - 1:n // 2 + 1].mean(1) if n % 2 == 0 else U[:, n // 2]
    return rms(np.interp(GHIA[:, 0], np.r_[0, (np.arange(n) + .5) / n, 1], np.r_[0, mid, 1]) - GHIA[:, 1])


def cavity_su2(n, d):
    from scipy.interpolate import LinearNDInterpolator
    d = Path(d)
    plane(d / 'm.msh', [SQUARE], {1: (0, [2]), 2: (0, [0, 1, 3])}, 1 / n)
    nodes, tri, lines = mesh.read_msh2(d / 'm.msh')
    su2.write_su2_mesh(nodes, tri, lines, {1: 'lid', 2: 'fixed'}, d / 'm.su2')
    r = su2.run(d, .01, '''MARKER_HEATFLUX= ( lid, 0.0, fixed, 0.0 )
SURFACE_MOVEMENT= MOVING_WALL
MARKER_MOVING= ( lid )
SURFACE_TRANSLATION_RATE= 1.0 0.0 0.0
MARKER_MONITORING= ( fixed )''')
    u = LinearNDInterpolator(r['xy'], r['u'])(np.full(len(GHIA), .5), GHIA[:, 0])
    return rms(u - GHIA[:, 1])


def exact_heat(solver, h, d):
    """Two problems with exact answers: a ring (hot inside, cold outside) and a steady wind through a square."""
    d, out = Path(d), {}
    a = np.linspace(0, 2 * np.pi, int(5 / h) * 2, endpoint=False)
    ring = [np.c_[np.cos(a), np.sin(a)], np.c_[np.cos(a), np.sin(a)] / 4]
    ring_t = lambda x: np.log(np.hypot(x[0], x[1])) / np.log(.25)
    P = 20.
    wind_t = lambda x: np.expm1(P * x[0]) / np.expm1(P)
    blow = lambda xy: np.tile([1., 0.], (len(xy), 1))
    for name, loops, tags, exact, k, wind, fixed in (
            ('ring', ring, {1: (1, range(len(a))), 2: (0, range(len(a)))}, ring_t, 1., None, {1: 1., 2: 0.}),
            ('wind', [SQUARE], {1: (0, [3]), 2: (0, [1]), 3: (0, [0, 2])}, wind_t, 1 / P, blow, {1: 0., 2: 1.})):
        e = d / f'{name}'
        e.mkdir()
        plane(e / 'm.msh', loops, tags, h)
        if solver == 'fenics':
            msh, facets = heat_fenics.read(e / 'm.msh')
            T, q = heat_fenics.solve(msh, facets, wind, k, fixed)
            xy, T = T.function_space.tabulate_dof_coordinates()[:, :2], T.x.array
        else:
            xy, T, q = heat_elmer.run(e, k, fixed, wind)
        out[name] = rms(T - exact(xy.T))
        if name == 'ring':
            out['ring heat flow, off by'] = float(abs(q[1] / (2 * np.pi / np.log(4)) - 1))
    return out


def round_cylinder(re_number, fine, d):
    p = cylinder()
    f = openfoam.flow(p, re_number, d, fine)
    s = su2.flow(p, re_number, d, fine)
    w = Wind(p, f)
    _, h = heat_fenics.heat(p, re_number, w, d, fine)
    _, _, e = heat_elmer.heat(p, re_number, w, d, fine)
    return dict(cells=f['cells'], openfoam_cd=f['cd'], su2_cd=s['cd'], su2_settled=s['settled'], fenicsx_nu=h['nu'] / np.pi, elmer_nu=e['nu'] / np.pi,
                seconds=dict(openfoam=round(f['solve_s'], 1), su2=round(s['total_s'], 1), fenicsx=round(h['solve_s'], 1), elmer=round(e['total_s'], 1)))


def open_air(re_number, d):
    """The published numbers are for a cylinder with nothing around it, so the borders move four times further away."""
    normal, mesh.BOX = mesh.BOX, (-40., 60., -40., 40.)
    try:
        return round_cylinder(re_number, 1., d)
    finally:
        mesh.BOX = normal


CHECKS = {}
for h in (.1, .05, .025):
    CHECKS[f'exact heat, fenicsx, h={h}'] = (exact_heat, 'fenics', h)
    CHECKS[f'exact heat, elmer, h={h}'] = (exact_heat, 'elmer', h)
for n in (20, 40, 80):
    CHECKS[f'sliding lid, openfoam, n={n}'] = (cavity_openfoam, n)
    CHECKS[f'sliding lid, su2, n={n}'] = (cavity_su2, n)
for re_number in (20, 40):
    for fine in (.7, 1., 1.41, 2.):
        CHECKS[f'cylinder, re={re_number}, fine={fine}'] = (round_cylinder, re_number, fine)
    CHECKS[f'open air cylinder, re={re_number}'] = (open_air, re_number)


def do(name):
    f, *a = CHECKS[name]
    t = time.time()
    try:
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            r = f(*a, Path(d))
    except Exception as e:
        r = f'FAILED {type(e).__name__}: {str(e)[-900:]}'
    print(f'{name}: {r}  ({time.time() - t:.0f} s)', flush=True)
    return name, r


def main():
    """Only the checks whose name contains every word given on the command line; results are merged into the file."""
    names = [n for n in CHECKS if all(w in n for w in sys.argv[1:])]
    file = Path('results/validation.json')
    with ProcessPoolExecutor(3, mp_context=get_context('spawn')) as pool:
        new = dict(pool.map(do, names))
    old = json.loads(file.read_text())['checks'] if file.exists() else {}
    old.update(new)
    file.write_text(json.dumps(dict(published=CYLINDER, checks={n: old[n] for n in CHECKS if n in old}), indent=1))
    sys.exit(any(str(r).startswith('FAILED') for r in new.values()))


if __name__ == '__main__':
    main()
