"""Triangle meshes around an outline, made with Gmsh. `fine` divides every element size."""
import gmsh
import numpy as np

BOX = (-10., 20., -10., 10.)      # far away compared with the shape, which is 1 across
WINDOW = (-1.5, 4.5, -1.5, 1.5)   # the part people see and the network learns
WALL, INLET, OUTLET, SIDES, AIR = 1, 2, 3, 4, 5


def build(outline, path, fine=1., algorithm=6, extrude=False, wall=.03):
    """Writes a mesh. algorithm 6 = Frontal-Delaunay, 5 = Delaunay (used so the two solvers of a pair never share a mesh)."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('General.NumThreads', 1)
        g = gmsh.model.geo
        x0, x1, y0, y1 = BOX

        def loop(pts):
            ids = [g.addPoint(x, y, 0) for x, y in pts]
            return [g.addLine(a, b) for a, b in zip(ids, ids[1:] + ids[:1])]

        hole, box = loop(np.asarray(outline)), loop([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        s = g.addPlaneSurface([g.addCurveLoop(box), g.addCurveLoop(hole)])
        g.synchronize()
        f = gmsh.model.mesh.field
        f.add('Distance', 1)
        f.setNumbers(1, 'CurvesList', hole)
        f.setNumber(1, 'Sampling', 20)
        f.add('Threshold', 2)
        for k, v in dict(InField=1, SizeMin=wall / fine, SizeMax=1.2 / fine, DistMin=.08, DistMax=9).items():
            f.setNumber(2, k, v)
        f.add('Box', 3)                # the wake
        for k, v in dict(VIn=.12 / fine, VOut=1.2 / fine, XMin=-1.6, XMax=5, YMin=-1.6, YMax=1.6, Thickness=4).items():
            f.setNumber(3, k, v)
        f.add('Min', 4)
        f.setNumbers(4, 'FieldsList', [2, 3])
        f.setAsBackgroundMesh(4)
        for o in ('ExtendFromBoundary', 'FromPoints', 'FromCurvature'):
            gmsh.option.setNumber(f'Mesh.MeshSize{o}', 0)
        gmsh.option.setNumber('Mesh.Algorithm', algorithm)
        sides = {WALL: hole, INLET: [box[3]], OUTLET: [box[1]], SIDES: [box[0], box[2]]}
        names = {WALL: 'part', INLET: 'inlet', OUTLET: 'outlet', SIDES: 'sides', AIR: 'air'}
        if extrude:                    # OpenFOAM wants one layer of 3D cells
            out = g.extrude([(2, s)], 0, 0, .1, numElements=[1], recombine=True)
            g.synchronize()
            walls = {line: out[2 + i][1] for i, line in enumerate(box + hole)}
            for tag, lines in sides.items():
                gmsh.model.addPhysicalGroup(2, [walls[l] for l in lines], tag, names[tag])
            gmsh.model.addPhysicalGroup(2, [s, out[0][1]], 6, 'frontAndBack')
            gmsh.model.addPhysicalGroup(3, [out[1][1]], AIR, 'air')
            gmsh.model.mesh.generate(3)
        else:
            for tag, lines in sides.items():
                gmsh.model.addPhysicalGroup(1, lines, tag, names[tag])
            gmsh.model.addPhysicalGroup(2, [s], AIR, 'air')
            gmsh.model.mesh.generate(2)
        gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def read_msh2(path):
    """Nodes, triangles and boundary lines (with their tags) of a 2D version 2.2 file."""
    t = open(path).read().split('\n')
    i = t.index('$Nodes')
    n = int(t[i + 1])
    nodes = np.array([l.split()[1:3] for l in t[i + 2:i + 2 + n]], float)
    i = t.index('$Elements')
    e = [list(map(int, l.split())) for l in t[i + 2:i + 2 + int(t[i + 1])]]
    tri = np.array([x[-3:] for x in e if x[1] == 2]) - 1
    lines = np.array([[x[3], *x[-2:]] for x in e if x[1] == 1])
    lines[:, 1:] -= 1
    return nodes, tri, lines
