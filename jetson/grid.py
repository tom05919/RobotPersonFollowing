"""Rolling occupancy grid from 2D LiDAR scans (workstream W5).

Fills the shared `world.Grid` (5 cm log-odds cells, about 10 x 10 m, in the
odometry frame). Each beam marks the cells it crosses as free and the cell
where it ends as occupied. Cells no beam has reached stay unknown. Returns
that land on a tracked person are not written as occupied, so people stay out
of this static map (the RMPs push away from them separately). The map rolls
with the robot by whole cells.

    mapper = Mapper(center=(pose.x, pose.y))
    mapper.update(scan, pose, people=[estimate.xy])
    grid = mapper.grid                         # a world.Grid
    d = distance_field(grid, max_dist=1.0)     # capped, a few ms

Plain numpy. No sensor, threads or clock in here, like follow.py.
"""
import math

import numpy as np

try:
    from world import Grid
except ImportError:          # imported as jetson.grid
    from .world import Grid


class Mapper:
    L_FREE = -0.45        # log-odds added to a cell a beam crosses (2 passes: free)
    L_OCC = 0.9           # ... and to the cell where a beam ends (1 hit: occupied)
    L_MIN, L_MAX = -2.0, 3.5   # clamp, so a moved chair clears within a second
    MAX_RANGE = 8.0       # m; the LD19 reaches 12 m but far returns are sparse
    MIN_RANGE = 0.05      # m; closer is the robot itself or noise
    PERSON_RADIUS = 0.35  # m around a tracked person whose returns are not walls
    RECENTRE_M = 1.0      # roll the map once the robot is this far off its centre

    def __init__(self, center=(0.0, 0.0), size_m=10.0, res=0.05, sensor_offset=(0.0, 0.0)):
        """sensor_offset: (forward, left) of the LiDAR from the axle centre, m."""
        self.grid = Grid.empty(center, size_m=size_m, res=res)
        self.sensor_offset = sensor_offset

    def update(self, scan, pose, people=()):
        """Add one Scan taken at Pose2D `pose`. people: odom (x, y) of tracked
        people, whose returns clear the cells in front of them but are not
        written as occupied."""
        recentre(self.grid, pose.x, pose.y, self.RECENTRE_M)
        integrate(self.grid, scan, pose, people, self.sensor_offset, self)
        return self.grid


def recentre(grid, x, y, slack=1.0):
    """Roll the grid by whole cells so (x, y) is back near its centre, once it
    is more than `slack` m off. Cells rolled in are unknown, cells rolled out
    are forgotten. Returns True if it moved."""
    rows, cols = grid.shape
    res = grid.res
    cx = grid.origin[0] + cols * res / 2
    cy = grid.origin[1] + rows * res / 2
    if abs(x - cx) < slack and abs(y - cy) < slack:
        return False
    dc = int(round((x - cx) / res))
    dr = int(round((y - cy) / res))
    old = grid.log_odds
    new = np.zeros_like(old)
    src_r = slice(max(dr, 0), min(rows + dr, rows))
    dst_r = slice(max(-dr, 0), min(rows - dr, rows))
    src_c = slice(max(dc, 0), min(cols + dc, cols))
    dst_c = slice(max(-dc, 0), min(cols - dc, cols))
    if src_r.start < src_r.stop and src_c.start < src_c.stop:
        new[dst_r, dst_c] = old[src_r, src_c]
    grid.log_odds = new
    grid.origin = (grid.origin[0] + dc * res, grid.origin[1] + dr * res)
    return True


def integrate(grid, scan, pose, people=(), sensor_offset=(0.0, 0.0), params=Mapper):
    """Ray-cast one scan into grid.log_odds (in place). See Mapper.update."""
    angles = np.asarray(scan.angles, dtype=float)
    ranges = np.asarray(scan.ranges, dtype=float)
    ok = np.isfinite(ranges) & (ranges >= params.MIN_RANGE)
    angles, ranges = angles[ok], ranges[ok]
    if angles.size == 0:
        return

    res = grid.res
    c, s = math.cos(pose.heading), math.sin(pose.heading)
    sx = pose.x + c * sensor_offset[0] - s * sensor_offset[1]
    sy = pose.y + s * sensor_offset[0] + c * sensor_offset[1]
    hit = ranges <= params.MAX_RANGE          # beyond: free up to MAX_RANGE, no hit
    ranges = np.minimum(ranges, params.MAX_RANGE)
    a = pose.heading + angles
    ca, sa = np.cos(a), np.sin(a)
    ex, ey = sx + ranges * ca, sy + ranges * sa

    if len(people) and hit.any():
        p = np.asarray(people, dtype=float).reshape(-1, 2)
        d2 = (ex[:, None] - p[None, :, 0]) ** 2 + (ey[:, None] - p[None, :, 1]) ** 2
        hit &= d2.min(axis=1) > params.PERSON_RADIUS ** 2

    # Free cells: every beam sampled at half-cell steps, stopping short of its end.
    step = res / 2
    t = np.arange(int(math.ceil(ranges.max() / step))) * step
    along = t[None, :] < (ranges[:, None] - res / 2)
    fx = (sx + ca[:, None] * t[None, :])[along]
    fy = (sy + sa[:, None] * t[None, :])[along]
    free = _cell_mask(grid, fx, fy)
    occ_keys = _cell_keys(grid, ex[hit], ey[hit])
    free[occ_keys] = False                    # a hit wins

    if not grid.log_odds.flags.c_contiguous:
        grid.log_odds = np.ascontiguousarray(grid.log_odds)
    flat = grid.log_odds.reshape(-1)          # a view, so += writes the grid
    flat[free] += params.L_FREE
    flat[occ_keys] += params.L_OCC
    np.clip(grid.log_odds, params.L_MIN, params.L_MAX, out=grid.log_odds)


def _flat_cells(grid, x, y):
    """Flat indices of the in-grid cells holding points (x, y), one per point, repeats and all."""
    rows, cols = grid.shape
    col = np.floor((x - grid.origin[0]) / grid.res).astype(np.int64)
    row = np.floor((y - grid.origin[1]) / grid.res).astype(np.int64)
    ok = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    return row[ok] * cols + col[ok]


def _cell_keys(grid, x, y):
    """Unique flat indices of the in-grid cells holding points (x, y)."""
    return np.unique(_flat_cells(grid, x, y))


def _cell_mask(grid, x, y):
    """The in-grid cells holding points (x, y), as a flat boolean raster. For
    the ~50,000 samples along a scan's beams this takes a fifth of the time
    of sorting them into unique indices (6.2 to 1.4 ms on the Jetson, 2026-12-12)."""
    mask = np.zeros(grid.log_odds.size, dtype=bool)
    mask[_flat_cells(grid, x, y)] = True
    return mask


def distance_field(grid, max_dist=1.0, unknown_is_obstacle=False):
    """Like Grid.distance_field (m to the nearest occupied cell centre), but
    capped at max_dist: exact within the cap, max_dist beyond. The RMPs and
    A* only look about a metre out, so this does O(cells x cap) work instead
    of the full transform: about 2 ms on 200 x 200 cells with a 1 m cap."""
    obstacle = grid.occupied()
    if unknown_is_obstacle:
        obstacle = obstacle | grid.unknown()
    cells = edt_capped(obstacle, int(math.ceil(max_dist / grid.res)))
    return np.minimum(cells * grid.res, max_dist)


def edt_capped(mask, cap):
    """Euclidean distance (cells) from each cell to the nearest True cell,
    exact up to `cap` cells and at least `cap` beyond. Separable: distance
    down each column, then the minimum over nearby columns of each row."""
    mask = np.asarray(mask, dtype=bool)
    rows, cols = mask.shape
    big = cap + 1
    idx = np.broadcast_to(np.arange(rows)[:, None], mask.shape)
    above = np.maximum.accumulate(np.where(mask, idx, -10 * rows), axis=0)
    below = np.minimum.accumulate(np.where(mask, idx, 10 * rows)[::-1], axis=0)[::-1]
    g = np.minimum(np.minimum(idx - above, below - idx), big).astype(np.float32)
    g2 = g * g
    best = g2.copy()
    for d in range(1, min(big, cols)):
        dd = np.float32(d * d)
        np.minimum(best[:, d:], g2[:, :-d] + dd, out=best[:, d:])
        np.minimum(best[:, :-d], g2[:, d:] + dd, out=best[:, :-d])
    return np.sqrt(best)
