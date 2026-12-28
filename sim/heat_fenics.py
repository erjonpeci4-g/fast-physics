"""Heat carried by the wind, with FEniCSx: the shape is held at 1, the arriving air is 0.
Solves  wind . grad T = 1/(Re Pr) laplace T  with quadratic elements."""
import time
from pathlib import Path
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import fem, geometry
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import assemble_matrix, create_vector
from . import mesh

PRANDTL = .71          # air


def read(path):
    data = gmshio.read_from_msh(str(path), MPI.COMM_SELF, gdim=2)
    return data.mesh, data.facet_tags


def solve(msh, facets, wind, diffusivity, fixed, order=2, source=None):
    """fixed: {tag: value or function(x)}. Returns the temperature and the heat leaving through each fixed boundary."""
    V = fem.functionspace(msh, ('Lagrange', order))
    T, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    k = fem.Constant(msh, PETSc.ScalarType(diffusivity))
    a = k * ufl.inner(ufl.grad(T), ufl.grad(v)) * ufl.dx
    if wind is not None:
        W = fem.functionspace(msh, ('Lagrange', 1, (2,)))
        w = fem.Function(W)
        w.x.array[:] = wind(W.tabulate_dof_coordinates()[:, :2]).ravel()
        a += ufl.dot(w, ufl.grad(T)) * v * ufl.dx
    form = fem.form(a)
    bcs, dofs = [], {}
    for tag, value in fixed.items():
        d = fem.locate_dofs_topological(V, 1, facets.find(tag))
        g = fem.Function(V)
        g.interpolate(value) if callable(value) else g.x.array.__setitem__(slice(None), value)
        bcs.append(fem.dirichletbc(g, d))
        dofs[tag] = d
    A0 = assemble_matrix(form); A0.assemble()
    A = assemble_matrix(form, bcs=bcs); A.assemble()
    b = A.createVecRight()
    b.set(0)
    x = fem.Function(V)
    for bc in bcs:
        bc.set(x.x.array)
    lift = A0.createVecRight()
    A0.mult(x.x.petsc_vec, lift)
    b.axpy(-1, lift)
    with b.localForm() as l:
        for bc in bcs:
            bc.set(l.array_w)
    ksp = PETSc.KSP().create(MPI.COMM_SELF)
    ksp.setOperators(A)
    ksp.setType('preonly'); ksp.getPC().setType('lu')
    sol = A.createVecRight()
    ksp.solve(b, sol)
    x.x.array[:] = sol.array
    r = A0.createVecRight()             # what each fixed boundary has to supply, from the equations themselves
    A0.mult(x.x.petsc_vec, r)
    return x, {tag: float(r.array[d].sum()) for tag, d in dofs.items()}


def at(f, xy):
    """Values at points (nan where outside the mesh)."""
    msh = f.function_space.mesh
    p = np.c_[xy, np.zeros(len(xy))]
    tree = geometry.bb_tree(msh, 2)
    hits = geometry.compute_colliding_cells(msh, geometry.compute_collisions_points(tree, p), p)
    has = np.diff(hits.offsets) > 0
    out = np.full(len(xy), np.nan)
    out[has] = f.eval(p[has], hits.array[hits.offsets[:-1][has]]).ravel()
    return out


def heat(outline, re_number, wind, work, fine=1., wall=.03):
    t0 = time.perf_counter()
    path = Path(work) / 'fenics.msh'
    mesh.build(outline, path, fine, wall=wall)
    msh, facets = read(path)
    t1 = time.perf_counter()
    T, q = solve(msh, facets, wind, 1 / (re_number * PRANDTL), {mesh.WALL: 1., mesh.INLET: 0.})
    return T, dict(nu=q[mesh.WALL] * re_number * PRANDTL, unknowns=len(T.x.array), low=float(T.x.array.min()), high=float(T.x.array.max()),
                   mesh_s=t1 - t0, solve_s=time.perf_counter() - t1)
