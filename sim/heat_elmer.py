"""The independent heat check with Elmer: own mesh, linear stabilised elements, same wind field."""
import re, subprocess, time
from pathlib import Path
import numpy as np
from . import mesh
from .heat_fenics import PRANDTL

SIF = '''
Header
  Mesh DB "." "m"
End
Simulation
  Coordinate System = Cartesian 2D
  Simulation Type = Steady
  Steady State Max Iterations = 1
  Output Intervals = 1
End
Body 1
  Target Bodies(1) = {body}
  Equation = 1
  Material = 1
End
Equation 1
  Active Solvers(1) = 1
{convection}
End
Material 1
  Density = 1.0
  Heat Capacity = 1.0
  Heat Conductivity = {k:.12g}
{wind}
End
Solver 1
  Equation = Heat Equation
  Procedure = "HeatSolve" "HeatSolver"
  Variable = Temperature
  Stabilize = True
  Calculate Loads = True
  Nonlinear System Max Iterations = 1
  Linear System Solver = Direct
  Linear System Direct Method = UMFPACK
End
Solver 2
  Equation = Result
  Exec Solver = After Simulation
  Procedure = "ResultOutputSolve" "ResultOutputSolver"
  Output File Name = "t"
  Output Format = Vtu
  Ascii Output = True
  Single Precision = False
End
{boundaries}
'''


def run(work, k, fixed, wind=None):
    """work holds m.msh. fixed: {boundary tag: temperature, or an Elmer expression}. Returns nodes, temperature, heat per boundary."""
    work = Path(work)
    subprocess.run(['ElmerGrid', '14', '2', 'm.msh', '-out', 'm'], cwd=work, check=True, capture_output=True)
    nodes = np.loadtxt(work / 'm/mesh.nodes')[:, 2:4]
    body = int(open(work / 'm/mesh.elements').readline().split()[1])     # without this Elmer says ALL DONE and returns zeros
    conv = mat = ''
    if wind is not None:
        np.savetxt(work / 'wind.dat', wind(nodes), fmt='%.12g')
        conv = '  Convection = Constant'
        mat = '\n'.join(f'  Convection Velocity {i} = Variable Coordinate 1\n    Real Procedure "/opt/elmer/velocity_from_file.so" "Wind{c}"' for i, c in ((1, 'X'), (2, 'Y')))
    tags = list(fixed)
    bcs = '\n'.join(f'Boundary Condition {i}\n  Target Boundaries(1) = {t}\n  Temperature = {v}\nEnd'
                    for i, (t, v) in enumerate(fixed.items(), 1))
    sif = SIF.format(body=body, k=k, convection=conv, wind=mat, boundaries=bcs)
    (work / 'c.sif').write_text(sif)
    r = subprocess.run(['ElmerSolver', 'c.sif'], cwd=work, capture_output=True, text=True, timeout=900)
    if 'ALL DONE' not in r.stdout:
        raise RuntimeError((r.stdout + r.stderr)[-2500:])
    out = next((work / 'm').glob('*.vtu'), None) or next(work.glob('*.vtu'))
    T, load = read_vtu(out, 'temperature'), read_vtu(out, 'temperature loads')
    assert np.allclose(read_vtu(out, None).reshape(-1, 3)[:, :2], nodes, atol=1e-5)      # same nodes, same order
    assert np.ptp(T) > .5, 'Elmer returned an empty field'
    edges = np.loadtxt(work / 'm/mesh.boundary', dtype=int)          # id, boundary tag, parents, type, two nodes
    return nodes, T, {tag: float(load[np.unique(edges[edges[:, 1] == tag][:, 5:7]) - 1].sum()) for tag in tags}


def read_vtu(path, name):
    """One array of Elmer's text output (its own .result file comes out without values in this build)."""
    tag = f'Name="{name}"' if name else 'NumberOfComponents="3"'       # the coordinates have no name
    m = re.search(rf'<DataArray type="Float64"[^>]*?{tag}[^>]*>(.*?)</DataArray>', Path(path).read_text(), re.S)
    return np.array(m[1].split(), float)


def heat(outline, re_number, wind, work, fine=1., wall=.03):
    d = Path(work) / 'elmer'
    d.mkdir(parents=True)
    t = time.perf_counter()
    mesh.build(outline, d / 'm.msh', fine * 1.5, algorithm=5, wall=wall)   # linear elements need a finer mesh
    nodes, T, q = run(d, 1 / (re_number * PRANDTL), {mesh.WALL: 1., mesh.INLET: 0.}, wind)
    return nodes, T, dict(nu=float(q[mesh.WALL]) * re_number * PRANDTL, nodes=len(nodes), total_s=time.perf_counter() - t)
