"""Between the solvers' scattered points and the regular picture the network sees."""
import numpy as np
from matplotlib.path import Path as Outline
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay
from .mesh import WINDOW

NX, NY = 192, 96


def centres():
    x0, x1, y0, y1 = WINDOW
    x = x0 + (np.arange(NX) + .5) * (x1 - x0) / NX
    y = y0 + (np.arange(NY) + .5) * (y1 - y0) / NY
    return np.meshgrid(x, y)          # both (NY, NX); row 0 is the bottom


def edge_points(outline, step=.02):
    """Points along the outline."""
    out = []
    for a, b in zip(outline, np.roll(outline, -1, 0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.concatenate(out)


def inside(outline, xy):
    return Outline(outline).contains_points(np.asarray(xy).reshape(-1, 2)).reshape(np.shape(xy)[:-1])


class Wind:
    """The solved airflow as a function of position: linear between cell centres, zero on the shape itself."""

    def __init__(self, outline, r):
        self.outline, edge = np.asarray(outline), edge_points(np.asarray(outline))
        self.tri = Delaunay(np.r_[r['xy'], edge])
        self.vel = LinearNDInterpolator(self.tri, np.r_[np.c_[r['u'], r['v']], np.zeros((len(edge), 2))])
        near = NearestNDInterpolator(r['xy'], r['p'])
        self.pressure = LinearNDInterpolator(self.tri, np.r_[r['p'], near(edge)])
        self.far = NearestNDInterpolator(r['xy'], np.c_[r['u'], r['v']])

    def __call__(self, xy):
        v = self.vel(xy)
        bad = np.isnan(v[:, 0])       # on the outer border, just outside the last cell centre
        v[bad] = self.far(xy[bad])
        return v


def picture(outline, wind):
    X, Y = centres()
    xy = np.stack([X, Y], -1)
    solid = inside(outline, xy)
    v = wind.vel(xy)
    p = wind.pressure(xy)
    v[solid], p[solid] = 0, 0
    return solid, v[..., 0], v[..., 1], p
