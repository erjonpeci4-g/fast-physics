"""The independent airflow check with SU2 (incompressible, laminar). Different code, different method (values at mesh corners),
different mesh."""
import subprocess, time
from pathlib import Path
import numpy as np
from . import mesh

SU2 = '/opt/mamba/envs/su2/bin/SU2_CFD'


def write_su2_mesh(nodes, tri, lines, names, path):
    with open(path, 'w') as f:
        f.write(f'NDIME= 2\nNELEM= {len(tri)}\n')
        f.writelines(f'5 {a} {b} {c}\n' for a, b, c in tri)
        f.write(f'NPOIN= {len(nodes)}\n')
        f.writelines(f'{x:.12g} {y:.12g}\n' for x, y in nodes)
        f.write(f'NMARK= {len(names)}\n')
        for tag, name in names.items():
            l = lines[lines[:, 0] == tag]
            f.write(f'MARKER_TAG= {name}\nMARKER_ELEMS= {len(l)}\n')
            f.writelines(f'3 {a} {b}\n' for _, a, b in l)


CONFIG = '''
SOLVER= INC_NAVIER_STOKES
KIND_TURB_MODEL= NONE
MATH_PROBLEM= DIRECT
INC_DENSITY_MODEL= CONSTANT
INC_ENERGY_EQUATION= NO
INC_DENSITY_INIT= 1.0
INC_VELOCITY_INIT= ( 1.0, 0.0, 0.0 )
INC_NONDIM= INITIAL_VALUES
VISCOSITY_MODEL= CONSTANT_VISCOSITY
MU_CONSTANT= {mu:.10g}
REF_LENGTH= 1.0
REF_AREA= 1.0
{markers}
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 50
CFL_ADAPT= NO
CONV_NUM_METHOD_FLOW= FDS
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= NONE
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-4
LINEAR_SOLVER_ITER= 10
ITER= {steps}
CONV_FIELD= RMS_PRESSURE, RMS_VELOCITY-X, RMS_VELOCITY-Y
CONV_RESIDUAL_MINVAL= {tol}
CONV_STARTITER= 10
MESH_FILENAME= m.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
OUTPUT_FILES= RESTART_ASCII
RESTART_FILENAME= out
CONV_FILENAME= history
HISTORY_OUTPUT= ITER, RMS_RES, AERO_COEFF
SCREEN_OUTPUT= INNER_ITER, RMS_PRESSURE, RMS_VELOCITY-X, DRAG
OUTPUT_WRT_FREQ= 100000
'''


def run(work, mu, markers, steps=6000, tol=-10):
    work = Path(work)
    (work / 'c.cfg').write_text(CONFIG.format(mu=mu, markers=markers, steps=steps, tol=tol))
    r = subprocess.run([SU2, 'c.cfg'], cwd=work, capture_output=True, text=True, timeout=1500)
    if r.returncode:
        raise RuntimeError((r.stdout + r.stderr)[-2000:])
    settled = 'All convergence criteria satisfied' in r.stdout
    a = np.genfromtxt(work / 'out.csv', delimiter=',', names=True)
    h = np.genfromtxt(work / 'history.csv', delimiter=',', names=True)
    col = {n.lower(): n for n in a.dtype.names}
    get = lambda *k: a[next(col[x] for x in k if x in col)]
    drag = h[next(n for n in h.dtype.names if n.strip('_').upper() == 'CD')][-1]
    return dict(xy=np.c_[get('x'), get('y')], u=get('velocity_x'), v=get('velocity_y'), p=get('pressure'), cd=float(drag),
                iterations=len(h), settled=settled)


def flow(outline, re_number, work, fine=1., wall=.03):
    d = Path(work) / 'su2'
    d.mkdir(parents=True)
    t = time.perf_counter()
    mesh.build(outline, d / 'm.msh', fine, algorithm=5, wall=wall)
    nodes, tri, lines = mesh.read_msh2(d / 'm.msh')
    write_su2_mesh(nodes, tri, lines, {mesh.WALL: 'part', mesh.INLET: 'inlet', mesh.OUTLET: 'outlet', mesh.SIDES: 'sides'}, d / 'm.su2')
    r = run(d, 1 / re_number, '''MARKER_HEATFLUX= ( part, 0.0 )
MARKER_INLET= ( inlet, 300.0, 1.0, 1.0, 0.0, 0.0 )
INC_INLET_TYPE= VELOCITY_INLET
MARKER_OUTLET= ( outlet, 0.0 )
INC_OUTLET_TYPE= PRESSURE_OUTLET
MARKER_SYM= ( sides )
MARKER_MONITORING= ( part )
MARKER_PLOTTING= ( part )''')
    r['total_s'] = time.perf_counter() - t
    return r
