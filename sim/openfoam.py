"""Airflow with OpenFOAM: steady, laminar, incompressible (simpleFoam). Length 1, wind speed 1, viscosity 1/Re."""
import re, subprocess, time
from pathlib import Path
import numpy as np
from . import mesh

BASH = ['bash', '-c']
HEAD = 'FoamFile {{ version 2.0; format ascii; class {0}; object {1}; }}\n'


class NotSteady(Exception):
    """The solver did not settle: at this speed the air behind the shape may never become steady."""


def sh(cmd, cwd, timeout=900):
    r = subprocess.run(BASH + [f'source /usr/lib/openfoam/openfoam2512/etc/bashrc; {cmd}'], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f'{cmd}: {(r.stdout + r.stderr)[-1500:]}')
    return r.stdout


def write(case, name, cls, body):
    p = Path(case) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HEAD.format(cls, p.name) + body)


def foam_field(path):
    t = Path(path).read_text()
    m = re.search(r'internalField\s+nonuniform List<(\w+)>\s*\d+\s*\(', t)
    if not m:
        raise RuntimeError(f'{path} has no field')
    end = t.index('\n)', m.end())
    a = np.array(t[m.end():end].replace('(', ' ').replace(')', ' ').split(), float)
    return a.reshape(-1, 3) if m[1] == 'vector' else a


def control(case, steps, wall_marker='part'):
    write(case, 'system/controlDict', 'dictionary', f'''
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {steps}; deltaT 1;
writeControl timeStep; writeInterval {steps}; writeFormat ascii; writePrecision 9; runTimeModifiable false;
functions {{ drag {{ type forceCoeffs; libs (forces); patches ({wall_marker}); rho rhoInf; rhoInf 1; magUInf 1; lRef 1; Aref 0.1;
 CofR (0 0 0); liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); writeControl timeStep; writeInterval 1; }} }}
''')


def numerics(case, tol, scheme='linearUpwind grad(U)', relax=.95):
    write(case, 'system/fvSchemes', 'dictionary', f'''
ddtSchemes {{ default steadyState; }}
gradSchemes {{ default leastSquares; }}
divSchemes {{ default none; div(phi,U) bounded Gauss {scheme}; div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
''')
    write(case, 'system/fvSolution', 'dictionary', f'''
solvers {{ p {{ solver PCG; preconditioner DIC; tolerance 1e-9; relTol 0.1; }}
 U {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.05; }} }}
SIMPLE {{ consistent yes; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; residualControl {{ p {tol}; U {tol}; }} }}
relaxationFactors {{ equations {{ U {relax}; }} }}
''')


def physics(case, nu, patches):
    """patches: name -> (velocity condition, pressure condition)"""
    write(case, 'constant/transportProperties', 'dictionary', f'transportModel Newtonian; nu {nu:.10g};\n')
    write(case, 'constant/turbulenceProperties', 'dictionary', 'simulationType laminar;\n')
    for name, cls, dim, start, k in (('U', 'volVectorField', '[0 1 -1 0 0 0 0]', '(1 0 0)', 0), ('p', 'volScalarField', '[0 2 -2 0 0 0 0]', '0', 1)):
        body = ' '.join(f'{p} {{ {c[k]} }}' for p, c in patches.items())
        write(case, f'0/{name}', cls, f'dimensions {dim}; internalField uniform {start}; boundaryField {{ {body} }}\n')


def patch_types(case, types):
    f = Path(case) / 'constant/polyMesh/boundary'
    t = f.read_text()
    for name, kind in types.items():
        t = re.sub(rf'(\b{name}\s*\{{[^}}]*?\btype\s+)\w+;(\s*physicalType\s+\w+;)?', rf'\g<1>{kind};', t)
    f.write_text(t)


def solve(case, steps):
    log = sh('simpleFoam', case)
    n = log.count('\nTime = ')
    return dict(iterations=n, settled='SIMPLE solution converged' in log, log=log)


def flow(outline, re_number, work, fine=1., steps=1500, tol=1e-5, wall=.03):
    """Returns cell centres, u, v, p, drag coefficient and what it cost."""
    case = Path(work) / 'foam'
    case.mkdir(parents=True)
    t0 = time.perf_counter()
    mesh.build(outline, case / 'm.msh', fine, extrude=True, wall=wall)
    control(case, steps)
    numerics(case, tol)
    sh('gmshToFoam m.msh', case)
    patch_types(case, dict(part='wall', inlet='patch', outlet='patch', sides='patch', frontAndBack='empty'))
    physics(case, 1 / re_number, dict(
        part=('type noSlip;', 'type zeroGradient;'),
        inlet=('type fixedValue; value uniform (1 0 0);', 'type zeroGradient;'),
        outlet=('type zeroGradient;', 'type fixedValue; value uniform 0;'),
        sides=('type slip;', 'type slip;'),
        frontAndBack=('type empty;', 'type empty;')))
    t1 = time.perf_counter()
    r = solve(case, steps)
    if not r['settled']:                  # once more from the start, with smaller steps
        sh('foamListTimes -rm; rm -rf postProcessing', case)
        numerics(case, tol, relax=.8)
        r = solve(case, steps)
    t2 = time.perf_counter()
    if not r['settled']:
        raise NotSteady(f'not settled after {r["iterations"]} steps')
    last = str(r['iterations'])
    sh('postProcess -func writeCellCentres -latestTime', case)
    U, p, C = foam_field(case / last / 'U'), foam_field(case / last / 'p'), foam_field(case / last / 'C')
    d = np.loadtxt(sorted((case / 'postProcessing/drag').glob('*/coefficient.dat'))[-1], comments='#')
    head = [l for l in open(sorted((case / 'postProcessing/drag').glob('*/coefficient.dat'))[-1]) if l.startswith('# Time')][0][1:].split()
    return dict(xy=C[:, :2], u=U[:, 0], v=U[:, 1], p=p, cd=float(d[-1][head.index('Cd')]), cells=len(p), iterations=r['iterations'],
                mesh_s=t1 - t0, solve_s=t2 - t1)
