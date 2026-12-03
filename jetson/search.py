"""Frontier search for a lost person (RPF-Search's belief field, stage 5).

RPF-Search (arXiv 2503.02188, section III and Algorithm 1) scores each
frontier F_i on the map by

    W_i = eta_i * (V_g + V_c + V_e + V_p)                       (eq. 2)

    eta_i  1 if the person could have walked there since they were lost:
           dt * v_max > D_dijkstra(P_lost, F_i), else 0           (eq. 3)
    V_g    information gain: entropy of the cells around F_i        (eq. 4)
    V_c    collision risk: low risk scores high                     (eq. 5)
    V_e    their predicted path: Gaussians along the prediction,
           stretched along their heading by their speed, weighted
           exp(-lambda t)                                     (eqs. 7-9)
    V_p    consistency: the score of the point picked last time,
           decayed with distance from it                           (eq. 10)

and drives to the best. Ours, per the plan (method section 4):
- Frontiers come straight from the grid (free cells next to unknown ones),
  grouped into connected clusters, instead of Canny edges on a map image.
- The prediction is the Kalman filter's constant-velocity one, not their SVR.
- V_e, V_g, V_c and V_p are each scaled to 0..1 so the unit weights in
  eq. 2 mean something; the paper gives no normalisation.
- A travel-cost term is subtracted (the plan's list; not in the paper).
- A viewpoint the robot reached and looked from is dropped; a frontier the
  robot has seen past disappears from the grid by itself.

The Dijkstra reachability is a plain-Python grid search through every cell
that isn't occupied (the person may be in unknown space), recomputed at most
every REPLAN_S. W5's planner may replace it.

Grid interface assumed (W0/W5 `Grid`): `origin` (x, y) of cell [0, 0]'s
corner, `res` in m, and `free()`, `unknown()`, `occupied()` returning bool
arrays indexed [iy, ix]; `distance_field()` (m to the nearest occupied cell)
is used when present. `frontiers()` is used when present (list of (iy, ix)).

For integration (W12): W5's `astar.travel_distance(grid, lost_xy, max_dist,
through_unknown=True)` can replace walk_distance(), and
`frontiers.find_frontiers()` gives standable viewpoints. W2's sim replays show
the tracked person's own LiDAR shadow as a frontier; consider dropping
frontiers inside that wedge while the person is still in view.
"""
import heapq
import math

import numpy as np


class FrontierSearch:
    V_MAX = 1.5              # m/s, the fastest the person might walk (paper, Table VII)
    LAMBDA = 0.01            # prediction time decay (paper, Table VII)
    SOCIAL_DIST = 1.0        # m, d_s in eq. 7 (paper: 1.5, for open halls)
    PREDICT_S = 6.0          # how far ahead the prediction is spread
    PREDICT_STEP_S = 0.5
    INFO_RADIUS = 0.5        # m, the neighbourhood whose entropy is V_g
    SAFE_CLEARANCE = 0.4     # m: V_c saturates at this distance from walls
    MIN_CLEARANCE = 0.15     # m: a viewpoint closer to a wall than this is never chosen
    PARENT_DECAY = 1.0       # m, epsilon in eq. 10
    TRAVEL_WEIGHT = 0.3      # per TRAVEL_SCALE metres of straight-line distance
    TRAVEL_SCALE = 5.0
    MIN_CLUSTER = 3          # frontier cells; smaller clusters are noise
    LOOKED_RADIUS = 0.4      # m: a reached viewpoint drops frontiers this close
    REPLAN_S = 1.0           # Dijkstra refresh, and how often the choice is rescored

    def __init__(self):
        self.reset()

    def reset(self):
        self.parent = None           # (x, y, score) of the last choice
        self.looked = []             # viewpoints already looked from
        self._dist = None            # cached Dijkstra distances (m)
        self._dist_key = None
        self._dist_t = None
        self._pick = None            # (t, (x, y, face)) of the last choice

    # ---- grid helpers --------------------------------------------------
    @staticmethod
    def _cell_xy(grid, iy, ix):
        ox, oy = grid.origin[0], grid.origin[1]
        return ox + (ix + 0.5) * grid.res, oy + (iy + 0.5) * grid.res

    @staticmethod
    def _xy_cell(grid, x, y):
        ox, oy = grid.origin[0], grid.origin[1]
        return int(math.floor((y - oy) / grid.res)), int(math.floor((x - ox) / grid.res))

    @staticmethod
    def frontier_cells(free, unknown):
        """Free cells with an unknown 4-neighbour."""
        u = np.zeros_like(unknown)
        u[1:, :] |= unknown[:-1, :]
        u[:-1, :] |= unknown[1:, :]
        u[:, 1:] |= unknown[:, :-1]
        u[:, :-1] |= unknown[:, 1:]
        return free & u

    @staticmethod
    def clusters(mask):
        """8-connected clusters of True cells, as lists of (iy, ix)."""
        seen = np.zeros_like(mask)
        h, w = mask.shape
        out = []
        for iy, ix in zip(*np.nonzero(mask)):
            if seen[iy, ix]:
                continue
            seen[iy, ix] = True
            stack, group = [(iy, ix)], []
            while stack:
                cy, cx = stack.pop()
                group.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            out.append(group)
        return out

    @staticmethod
    def clearance(occupied, res):
        """Brushfire distance (m) to the nearest occupied cell, 8-connected."""
        h, w = occupied.shape
        d = np.full((h, w), np.inf)
        heap = [(0.0, int(y), int(x)) for y, x in zip(*np.nonzero(occupied))]
        for _, y, x in heap:
            d[y, x] = 0.0
        heapq.heapify(heap)
        return FrontierSearch._dijkstra(heap, d, np.ones_like(occupied, bool), res, math.inf)

    @staticmethod
    def _dijkstra(heap, d, passable, res, limit):
        h, w = d.shape
        steps = [(dy, dx, res * math.hypot(dy, dx)) for dy in (-1, 0, 1)
                 for dx in (-1, 0, 1) if dy or dx]
        while heap:
            dc, y, x = heapq.heappop(heap)
            if dc > d[y, x] or dc > limit:
                continue
            for dy, dx, step in steps:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and passable[ny, nx]:
                    nd = dc + step
                    if nd < d[ny, nx]:
                        d[ny, nx] = nd
                        heapq.heappush(heap, (nd, ny, nx))
        return d

    def walk_distance(self, grid, occupied, start, t):
        """Grid distance (m) from where they were lost, through non-occupied cells."""
        key = (round(start[0], 2), round(start[1], 2), occupied.shape)
        if (self._dist is not None and key == self._dist_key
                and t - self._dist_t < self.REPLAN_S):
            return self._dist
        iy, ix = self._xy_cell(grid, *start)
        d = np.full(occupied.shape, np.inf)
        h, w = occupied.shape
        if 0 <= iy < h and 0 <= ix < w:
            d[iy, ix] = 0.0
            self._dijkstra([(0.0, iy, ix)], d, ~occupied, grid.res, math.inf)
        self._dist, self._dist_key, self._dist_t = d, key, t
        return d

    # ---- the terms -----------------------------------------------------
    def prediction_field(self, lost, est, xs, ys):
        """V_e (eqs. 7-9) at points xs, ys, scaled so its peak is 1."""
        _, lx, ly, travel = lost
        vx, vy = float(est.mean[2]), float(est.mean[3])
        speed = math.hypot(vx, vy)
        phi = math.atan2(vy, vx)
        if travel is not None:          # the selector's heading at loss (trail-checked)
            phi = travel
            vx, vy = speed * math.cos(phi), speed * math.sin(phi)
        c, s = math.cos(phi), math.sin(phi)
        along = max(speed, 0.3) * self.SOCIAL_DIST    # eq. 7: diag(v d_s, d_s)
        across = self.SOCIAL_DIST
        n = max(1, int(self.PREDICT_S / self.PREDICT_STEP_S))
        steps = np.arange(1, n + 1)
        weights = np.exp(-self.LAMBDA * steps)
        weights /= weights.sum()
        total = np.zeros_like(xs, dtype=float)
        for k, wk in zip(steps, weights):
            tk = k * self.PREDICT_STEP_S
            mx, my = lx + vx * tk, ly + vy * tk
            dx, dy = xs - mx, ys - my
            a = (c * dx + s * dy) / along
            b = (-s * dx + c * dy) / across
            total += wk * np.exp(-0.5 * (a * a + b * b))
        peak = total.max() if total.size else 0.0
        return total / peak if peak > 0 else total

    # ---- the choice ----------------------------------------------------
    def score(self, grid, est, robot, t, lost):
        """All candidate viewpoints with their terms, best first. Each row:
        dict(x, y, face, W, eta, Vg, Vc, Ve, Vp, travel, walk)."""
        free = np.asarray(grid.free(), bool)
        unknown = np.asarray(grid.unknown(), bool)
        occupied = np.asarray(grid.occupied(), bool)
        if hasattr(grid, "frontiers"):
            fmask = np.zeros_like(free)
            for iy, ix in grid.frontiers():
                fmask[iy, ix] = True
        else:
            fmask = self.frontier_cells(free, unknown)
        if hasattr(grid, "distance_field"):
            clear = np.asarray(grid.distance_field(), float)
        else:
            clear = self.clearance(occupied, grid.res)
        walk = self.walk_distance(grid, occupied, (lost[1], lost[2]), t)
        reach = (t - lost[0]) * self.V_MAX
        r_info = max(1, int(round(self.INFO_RADIUS / grid.res)))
        h, w = free.shape

        cands = []
        for group in self.clusters(fmask):
            if len(group) < self.MIN_CLUSTER:
                continue
            gy = np.array([p[0] for p in group])
            gx = np.array([p[1] for p in group])
            ok = clear[gy, gx] >= self.MIN_CLEARANCE
            if not ok.any():
                continue
            gy, gx = gy[ok], gx[ok]
            # The cluster's representative: its cell nearest the cluster centre.
            cy, cx = gy.mean(), gx.mean()
            k = int(np.argmin((gy - cy) ** 2 + (gx - cx) ** 2))
            iy, ix = int(gy[k]), int(gx[k])
            x, y = self._cell_xy(grid, iy, ix)
            if any(math.hypot(x - lx, y - ly) < self.LOOKED_RADIUS for lx, ly in self.looked):
                continue
            # Face the unknown side.
            y0, y1 = max(0, iy - r_info), min(h, iy + r_info + 1)
            x0, x1 = max(0, ix - r_info), min(w, ix + r_info + 1)
            uy, ux = np.nonzero(unknown[y0:y1, x0:x1])
            face = math.atan2((uy + y0 - iy).mean(), (ux + x0 - ix).mean()) if len(uy) else None
            # eq. 4 with p = 0.5 on unknown cells and ~0 entropy on known ones.
            vg = len(uy) / float((y1 - y0) * (x1 - x0))
            vc = min(float(clear[iy, ix]) / self.SAFE_CLEARANCE, 1.0)
            eta = 1.0 if walk[iy, ix] <= reach else 0.0
            travel = math.hypot(x - robot.x, y - robot.y)
            cands.append(dict(x=x, y=y, face=face, eta=eta, Vg=vg, Vc=vc,
                              travel=travel, walk=float(walk[iy, ix])))
        if not cands:
            return []
        ve = self.prediction_field(lost, est, np.array([c["x"] for c in cands]),
                                   np.array([c["y"] for c in cands]))
        for c, v in zip(cands, ve):
            c["Ve"] = float(v)
            if self.parent is None:
                c["Vp"] = 0.0
            else:
                px, py, pscore = self.parent
                c["Vp"] = pscore * math.exp(-math.hypot(c["x"] - px, c["y"] - py)
                                            / self.PARENT_DECAY)
            c["W"] = (c["eta"] * (c["Vg"] + c["Vc"] + c["Ve"] + c["Vp"])
                      - self.TRAVEL_WEIGHT * c["travel"] / self.TRAVEL_SCALE)
        cands.sort(key=lambda c: -c["W"])
        return cands

    def choose(self, grid, est, robot, t, lost):
        """lost: (t, x, y, heading of travel or None) when last seen.
        Returns (x, y, face) or None when no frontier is worth going to."""
        if self.parent is not None:
            px, py, _ = self.parent
            if math.hypot(robot.x - px, robot.y - py) < self.LOOKED_RADIUS:
                self.looked.append((px, py))     # got there and looked: drop it
                self.parent = None
                self._pick = None
        if self._pick is not None and t - self._pick[0] < self.REPLAN_S:
            return self._pick[1]                 # scoring takes ~0.2 s: not every cycle
        cands = self.score(grid, est, robot, t, lost)
        cands = [c for c in cands if c["eta"] > 0]
        if not cands:
            self._pick = None
            return None
        best = cands[0]
        # V_p's parent score, scaled to 0..1 against the other terms' max of 4.
        self.parent = (best["x"], best["y"], min(max(best["W"], 0.0) / 4.0, 1.0))
        self._pick = (t, (best["x"], best["y"], best["face"]))
        return self._pick[1]
