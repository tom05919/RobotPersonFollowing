"""Quick shaded PNG previews of CadQuery shapes (matplotlib, no GUI)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

LIGHT = np.array([0.4, -0.5, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _tris(shape, tol=0.2):
    verts, faces = shape.tessellate(tol, 0.3)
    v = np.array([p.toTuple() for p in verts])
    return v[np.array(faces)] if faces else np.zeros((0, 3, 3))


def render(parts, path, elev=22, azim=-60, title=None, size=(8, 8)):
    """parts: list of (cq.Shape, rgb tuple)."""
    fig = plt.figure(figsize=size)
    ax = fig.add_subplot(projection="3d")
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    all_t, all_c = [], []
    for shape, rgb in parts:
        t = _tris(shape)
        if not len(t):
            continue
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ LIGHT)
        cols = np.clip(np.outer(shade, rgb), 0, 1)
        all_t.append(t); all_c.append(cols)
        lo, hi = np.minimum(lo, t.reshape(-1, 3).min(0)), np.maximum(hi, t.reshape(-1, 3).max(0))
    # one collection so matplotlib depth-sorts every triangle against every other
    ax.add_collection3d(Poly3DCollection(np.concatenate(all_t), facecolors=np.concatenate(all_c),
                                         edgecolors="none"))
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
