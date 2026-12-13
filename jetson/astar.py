"""A* on the occupancy grid, and the grid distances RPF-Search needs (W5).

Run a few times a second, always on (plan, section 7):
- Every occupied cell is grown by the robot's half-width plus a margin, so the
  search can treat the robot as a point. Grown cells are never entered.
- Cells near obstacles cost extra, so the route keeps off the walls.
- Unknown cells cost extra but are allowed, so it can plan into the corridor
  the person walked down. (The RMPs only drive where the LiDAR saw free.)
- The route is cut to a few waypoints by line of sight.

`travel_distance` is the same search without a goal: walking distance from
one point to every cell, used to rule out frontier points the person could
not have reached in the time since they were last seen.

The grid is a world.Grid. The inner loops are plain Python over flat lists
(faster than numpy one cell at a time); everything per-map is numpy.
"""
import heapq
import math
from dataclasses import dataclass, field

import numpy as np

try:
    from grid import distance_field
except ImportError:          # imported as jetson.astar
    from .grid import distance_field

SQRT2 = math.sqrt(2.0)


@dataclass
class PlanConfig:
    half_width: float = 0.12     # m, robot's half-width (wheel track is ~0.2 m)
    margin: float = 0.05         # m, added to the half-width when growing walls
    wall_range: float = 0.40     # m beyond the grown edge where cost rises
    wall_weight: float = 2.0     # extra cost per metre at the grown edge, fading to 0
    unknown_cost: float = 1.5    # extra cost per metre through unknown cells
    goal_snap: float = 0.6       # m: a blocked goal moves to free space this near
    coarse: int = 4              # guide search on cells this many times bigger (0: off)
    corridor: float = 0.30       # m around the guide route the fine search may use
    heuristic_weight: float = 1.2  # weighted A*: route cost <= 1.2 x the best,
                                 # for about 4x fewer cells searched in the open


@dataclass
class Plan:
    waypoints: list              # [(x, y)] odom, start first, goal last
    cells: list = field(repr=False, default_factory=list)   # [(row, col)] full route
    cost: float = 0.0            # route cost, metres weighted by cell cost
    length: float = 0.0          # m along the waypoints
    goal: tuple = None           # (x, y) actually planned to (after snapping)
    expanded: int = 0            # cells the searches took off the queue (for tuning)


class _Moves:
    """A cost raster ready for the search loop: padded with one impassable
    cell all round (so no bounds checks), flat. The search works out each of
    the 8 moves as it goes: a move costs its length times the cell it enters,
    and may not enter an impassable cell or cut the corner of one.

    The raster is read through a memoryview, so only the cells the search
    touches become Python floats. Precomputing the eight moves' costs for
    every cell as lists took 27 ms of a 35 ms plan on the Jetson, for a
    search that takes about 60 cells off its queue (PR 28, 2026-12-12)."""

    def __init__(self, cost):
        rows, cols = cost.shape
        self.rows, self.cols, self.pcols = rows, cols, cols + 2
        padded = np.full((rows + 2, cols + 2), np.inf)
        padded[1:-1, 1:-1] = cost
        self.n = padded.size
        self.cost = memoryview(padded.reshape(-1))
        self.expanded = 0            # cells the last search took off its queue
        p = self.pcols
        # (index step, length in cells, the two cells a diagonal passes between: 0, 0 for a straight move)
        self.moves = [(1, 1.0, 0, 0), (-1, 1.0, 0, 0), (p, 1.0, 0, 0), (-p, 1.0, 0, 0),
                      (p + 1, SQRT2, p, 1), (p - 1, SQRT2, p, -1),
                      (-p + 1, SQRT2, -p, 1), (-p - 1, SQRT2, -p, -1)]

    def idx(self, r, c):
        return (r + 1) * self.pcols + (c + 1)

    def rc(self, i):
        r, c = divmod(i, self.pcols)
        return r - 1, c - 1

    def heuristic(self, gr, gc, scale=1.0):
        """Octile distance (x scale, the cheapest cost per cell) to (gr, gc), per padded cell."""
        dr = np.abs(np.arange(self.rows + 2) - (gr + 1))[:, None]
        dc = np.abs(np.arange(self.pcols) - (gc + 1))[None, :]
        h = scale * (dr + dc + (SQRT2 - 2.0) * np.minimum(dr, dc))
        return memoryview(h.reshape(-1))

    def search(self, start, goal, h, allowed=None):
        """A* from cell start to cell goal. allowed: optional flat list of bools
        (padded indexing) the route must stay in. Returns ([(r, c)], cost,
        expanded) or None; either way self.expanded is the cells it took off
        the queue."""
        s_idx, g_idx = self.idx(*start), self.idx(*goal)
        inf = math.inf
        g_score = [inf] * self.n
        came = [-1] * self.n
        g_score[s_idx] = 0.0
        heap = [(h[s_idx], -0.0, s_idx)]
        push, pop = heapq.heappush, heapq.heappop
        moves, cost = self.moves, self.cost
        expanded = 0
        found = False
        while heap:
            _, gs, cur = pop(heap)
            gs = -gs
            if gs > g_score[cur]:
                continue          # stale entry
            expanded += 1
            if cur == g_idx:
                found = True
                break
            for di, length, side_a, side_b in moves:
                nb = cur + di
                c = cost[nb]
                if c == inf or (side_a and (cost[cur + side_a] == inf or cost[cur + side_b] == inf)):
                    continue
                ng = gs + length * c
                if ng < g_score[nb] and (allowed is None or allowed[nb]):
                    g_score[nb] = ng
                    came[nb] = cur
                    # Ties go to the deeper node, so open space isn't flooded.
                    push(heap, (ng + h[nb], -ng, nb))
        self.expanded = expanded
        if not found:
            return None
        cells = []
        i = g_idx
        while i != -1:
            cells.append(self.rc(i))
            i = came[i]
        cells.reverse()
        return cells, g_score[g_idx], expanded


class CostMap:
    """What A* reads, built once per map update and reusable for many plans."""

    def __init__(self, grid, cfg=None, dist=None):
        cfg = cfg or PlanConfig()
        self.grid, self.cfg = grid, cfg
        self.rows, self.cols = rows, cols = grid.shape
        inflate = cfg.half_width + cfg.margin
        if dist is None:
            dist = distance_field(grid, max_dist=inflate + cfg.wall_range)
        self.dist = dist
        self.searched = 0            # cells the last plan on this map took off its queues
        self.occupied = grid.occupied()
        self.blocked = dist <= inflate
        near = np.clip((inflate + cfg.wall_range - dist) / cfg.wall_range, 0.0, 1.0)
        self.unknown = grid.unknown()
        self.cost = 1.0 + cfg.wall_weight * near + cfg.unknown_cost * self.unknown
        self.fine = _Moves(np.where(self.blocked, np.inf, self.cost))
        # The guide: k x k blocks, passable if any cell in them is, at the
        # cheapest cell's cost. Grown walls are at least 2 x 0.17 m thick, so
        # this never opens a way through one; it only keeps narrow gaps.
        k = cfg.coarse
        self.k = k
        if k and k > 1:
            pr, pc = -(-rows // k) * k, -(-cols // k) * k
            c = np.full((pr, pc), np.inf)
            c[:rows, :cols] = self.fine_cost_raster()
            c = c.reshape(pr // k, k, pc // k, k).min(axis=(1, 3))
            self.guide = _Moves(c)
        else:
            self.guide = None

    def fine_cost_raster(self):
        return np.where(self.blocked, np.inf, self.cost)


def _neighbours(cols):
    # (d_index, d_row, d_col, step length in cells)
    return [(1, 0, 1, 1.0), (-1, 0, -1, 1.0), (cols, 1, 0, 1.0), (-cols, -1, 0, 1.0),
            (cols + 1, 1, 1, SQRT2), (cols - 1, 1, -1, SQRT2),
            (-cols + 1, -1, 1, SQRT2), (-cols - 1, -1, -1, SQRT2)]


def _cell(grid, xy):
    r, c = grid.to_cell(xy)
    return int(r), int(c)


def _xy(grid, rc):
    x, y = grid.to_xy(rc)
    return float(x), float(y)


def _snap_goal(cm, r, c):
    """Nearest unblocked cell within goal_snap of (r, c) (clamped onto the
    map first), or None."""
    r = min(max(r, 0), cm.rows - 1)
    c = min(max(c, 0), cm.cols - 1)
    if not cm.blocked[r, c]:
        return r, c
    k = int(math.ceil(cm.cfg.goal_snap / cm.grid.res))
    r0, r1 = max(r - k, 0), min(r + k + 1, cm.rows)
    c0, c1 = max(c - k, 0), min(c + k + 1, cm.cols)
    rr, cc = np.nonzero(~cm.blocked[r0:r1, c0:c1])
    if rr.size == 0:
        return None
    d2 = (rr + r0 - r) ** 2 + (cc + c0 - c) ** 2
    i = int(np.argmin(d2))
    if d2[i] > k * k:
        return None
    return int(rr[i] + r0), int(cc[i] + c0)


def _climb_out(cm, r, c):
    """From a cell inside grown walls, step to the neighbour farthest from
    walls until out. Returns the cells stepped through (start included), or
    None if it gets stuck."""
    path = [(r, c)]
    while cm.blocked[r, c]:
        best = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if (dr or dc) and 0 <= nr < cm.rows and 0 <= nc < cm.cols \
                        and not cm.occupied[nr, nc] and cm.dist[nr, nc] > cm.dist[r, c] \
                        and (best is None or cm.dist[nr, nc] > cm.dist[best]):
                    best = (nr, nc)
        if best is None:
            return None
        r, c = best
        path.append(best)
    return path


def _corridor(cm, guide_cells):
    """Flat padded-index mask of the fine cells within cfg.corridor of the
    guide route's blocks."""
    k, fine = cm.k, cm.fine
    mask = np.zeros((cm.guide.rows * k, cm.guide.cols * k), dtype=bool)
    for r, c in guide_cells:
        mask[r * k:(r + 1) * k, c * k:(c + 1) * k] = True
    m = int(math.ceil(cm.cfg.corridor / cm.grid.res))
    grown = mask.copy()
    for _ in range(m):           # square dilation, one cell per pass
        g = grown.copy()
        g[1:, :] |= grown[:-1, :]
        g[:-1, :] |= grown[1:, :]
        g[:, 1:] |= grown[:, :-1]
        g[:, :-1] |= grown[:, 1:]
        grown = g
    padded = np.zeros((fine.rows + 2, fine.pcols), dtype=bool)
    padded[1:-1, 1:-1] = grown[:cm.rows, :cm.cols]
    return padded.reshape(-1).tolist()


def plan(grid, start, goal, cfg=None, costmap=None):
    """Route from start (x, y) to goal (x, y), both odom; a Plan, or None.

    A goal inside grown walls (a set point by a wall, a viewpoint on a
    frontier) moves to the nearest free cell within goal_snap. A goal off the
    map is clamped to its edge. A start inside grown walls is allowed: the
    route first climbs straight out, away from the nearest wall.
    Pass `costmap` to reuse one CostMap for several plans on the same map.

    Speed: a guide search on 20 cm blocks finds the way round, then the 5 cm
    search runs only in a corridor 30 cm either side of it. If either finds
    nothing (a gap only the fine grid sees), the fine search runs on the
    whole map, which is complete but takes tens of ms in Python: so first
    _reachable() checks there is a way at all. costmap.searched is the cells
    the plan took off its queues, found or not.
    """
    cm = costmap or CostMap(grid, cfg)
    sr, sc = _cell(grid, start)
    if not (0 <= sr < cm.rows and 0 <= sc < cm.cols):
        return None
    g = _snap_goal(cm, *_cell(grid, goal))
    if g is None:
        return None
    prefix = _climb_out(cm, sr, sc)
    if prefix is None:
        return None
    s = prefix[-1]

    found, expanded = None, 0
    w = cm.cfg.heuristic_weight
    h = cm.fine.heuristic(*g, scale=w)
    if cm.guide is not None:
        k = cm.k
        gs, gg = (s[0] // k, s[1] // k), (g[0] // k, g[1] // k)
        guide = cm.guide.search(gs, gg, cm.guide.heuristic(*gg, scale=w))
        expanded += cm.guide.expanded
        if guide is not None:
            found = cm.fine.search(s, g, h, allowed=_corridor(cm, guide[0]))
            if found is None:
                expanded += cm.fine.expanded
    if found is None and _reachable(cm.blocked, s, g):
        found = cm.fine.search(s, g, h)
        if found is None:
            expanded += cm.fine.expanded
    if found is None:
        cm.searched = expanded
        return None
    cells, cost, n = found
    cm.searched = expanded + n
    cells = prefix[:-1] + cells
    waypoints = [_xy(grid, rc) for rc in _shorten(cm, cells)]
    waypoints[0] = (float(start[0]), float(start[1]))
    length = sum(math.dist(a, b) for a, b in zip(waypoints, waypoints[1:]))
    return Plan(waypoints, cells, cost * grid.res, length, waypoints[-1], expanded + n)


def _reachable(blocked, start, goal):
    """Whether the search can get from cell start to cell goal at all.

    A diagonal move needs both cells beside it free, so the search reaches
    exactly what straight steps reach. Each pass spreads what is reached
    along whole free runs of the rows, then of the columns, until the goal
    is in or nothing more is: a pass per turn of the way there, in numpy,
    where finding no route by searching took every cell of the map (0.14 to
    0.38 s on the Jetson, on a goal past a wall: robot, 2026-12-13)."""
    if blocked[start] or blocked[goal]:
        return False
    rows, cols = blocked.shape
    free = ~blocked
    # A run's number: the blocked cells before it in its row (or column), offset per row.
    along_rows = np.cumsum(blocked, axis=1) + np.arange(rows)[:, None] * (cols + 1)
    along_cols = np.cumsum(blocked, axis=0) + np.arange(cols)[None, :] * (rows + 1)
    reached = np.zeros(blocked.shape, dtype=bool)
    reached[start] = True
    count = 1
    while not reached[goal]:
        for runs, n in ((along_rows, rows * (cols + 1)), (along_cols, cols * (rows + 1))):
            hit = np.zeros(n, dtype=bool)
            hit[runs[reached]] = True
            reached = hit[runs] & free
        now = int(reached.sum())
        if now == count:
            return False
        count = now
    return True


def _shorten(cm, cells, stride=3):
    """Cut the route to waypoints by line of sight. A straight line between
    two route cells replaces the stretch between them when it enters no
    grown cell, costs no more than that stretch did, and crosses unknown only
    if the stretch did. So shortening never cuts across unknown space or
    closer to a wall than is worth it. Forward greedy, checking every
    `stride` cells: about len(cells) / stride checks."""
    arr = np.array(cells)
    cost = cm.cost[arr[:, 0], arr[:, 1]]
    unknown = cm.unknown[arr[:, 0], arr[:, 1]]
    steps = np.hypot(*np.diff(arr, axis=0).T)
    route = np.concatenate(([0.0], np.cumsum(steps * cost[1:])))     # cost from cell 0
    unk = np.concatenate(([0], np.cumsum(unknown[1:])))

    def clear(i, j):
        (r0, c0), (r1, c1) = cells[i], cells[j]
        n = 3 * max(abs(r1 - r0), abs(c1 - c0))    # 3, not 2: no samples on a cell edge
        if n == 0:
            return True
        t = np.arange(n + 1) / n
        rr = np.floor(r0 + t * (r1 - r0) + 0.5).astype(int)
        cc = np.floor(c0 + t * (c1 - c0) + 0.5).astype(int)
        if cm.blocked[rr[1:-1], cc[1:-1]].any():
            return False
        if unk[j] == unk[i] and cm.unknown[rr, cc].any():
            return False
        line = math.hypot(r1 - r0, c1 - c0) * float(cm.cost[rr[1:], cc[1:]].mean())
        return line <= 1.02 * (route[j] - route[i]) + 1e-6

    out = [cells[0]]
    i, last = 0, len(cells) - 1
    while i < last:
        j = i + 1
        while j < last:
            nxt = min(j + stride, last)
            if not clear(i, nxt):
                # Back off to the farthest visible cell before nxt.
                while j + 1 < nxt and clear(i, j + 1):
                    j += 1
                break
            j = nxt
        out.append(cells[j])
        i = j
    return out


def travel_distance(grid, start, max_dist=math.inf, clearance=0.15, through_unknown=True):
    """Walking distance (m) from start (x, y) to every cell, around occupied
    cells grown by `clearance`: an array of grid.shape, inf where unreachable
    or beyond max_dist. It is for the person, not the robot: unknown cells
    cost nothing extra (or are walls if through_unknown is False)."""
    rows, cols = grid.shape
    out = np.full(rows * cols, np.inf)
    sr, sc = _cell(grid, start)
    if not (0 <= sr < rows and 0 <= sc < cols):
        return out.reshape(rows, cols)
    wall = distance_field(grid, max_dist=clearance + 2 * grid.res) <= clearance
    if not through_unknown:
        wall = wall | grid.unknown()
    wall[sr, sc] = False
    wall = wall.reshape(-1).tolist()
    nbrs = _neighbours(cols)
    limit = max_dist / grid.res
    s = sr * cols + sc
    best = {s: 0.0}
    heap = [(0.0, s)]
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        d, cur = pop(heap)
        if d > best[cur]:
            continue
        out[cur] = d
        cr, cc = divmod(cur, cols)
        for di, dr, dc, step in nbrs:
            nr, nc = cr + dr, cc + dc
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            nb = cur + di
            if wall[nb] or (dr and dc and (wall[cur + dr * cols] or wall[cur + dc])):
                continue
            nd = d + step
            if nd <= limit and nd < best.get(nb, math.inf):
                best[nb] = nd
                push(heap, (nd, nb))
    return (out * grid.res).reshape(rows, cols)
