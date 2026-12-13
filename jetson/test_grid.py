"""Tests for the occupancy grid, A* and frontiers (jetson/grid.py, astar.py,
frontiers.py, workstream W5). Maps are hand-built, or made from scans
ray-cast against a few wall segments here.

    python3 -m unittest jetson/test_grid.py
"""
import heapq
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from astar import CostMap, PlanConfig, _Moves, plan, travel_distance   # noqa: E402
from frontiers import find_frontiers, frontier_mask             # noqa: E402
from grid import Mapper, distance_field, edt_capped, recentre   # noqa: E402
from world import Grid, Pose2D, Scan, _edt                      # noqa: E402

N_RAYS = 450                       # the simulated LD19's rays per revolution


def fake_scan(pose, walls, n=N_RAYS, max_range=12.0, circles=()):
    """Ray-cast a robot-frame Scan from pose against wall segments
    ((x0, y0), (x1, y1)) and circles ((x, y), r) in odom. No hit: NaN."""
    angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
    ranges = np.full(n, np.inf)
    for i, a in enumerate(angles):
        dx, dy = math.cos(pose.heading + a), math.sin(pose.heading + a)
        for (x0, y0), (x1, y1) in walls:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            wx, wy = x0 - pose.x, y0 - pose.y
            t = (wx * ey - wy * ex) / den
            u = (wx * dy - wy * dx) / den
            if t > 0 and 0 <= u <= 1:
                ranges[i] = min(ranges[i], t)
        for (cx, cy), r in circles:
            fx, fy = pose.x - cx, pose.y - cy
            b = fx * dx + fy * dy
            disc = b * b - (fx * fx + fy * fy - r * r)
            if disc >= 0 and -b - math.sqrt(disc) > 0:
                ranges[i] = min(ranges[i], -b - math.sqrt(disc))
    ranges[ranges > max_range] = np.nan
    return Scan(t0=pose.t, angles=angles, ranges=ranges,
                strength=np.full(n, 200.0), stamps=np.full(n, pose.t))


def box(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


def state_at(grid, x, y):
    r, c = grid.to_cell((x, y))
    if grid.occupied()[r, c]:
        return "occupied"
    return "free" if grid.free()[r, c] else "unknown"


def hand_grid(size_m=10.0, fill=-2.0):
    """All-free grid centred on (0, 0); set cells with occ()."""
    g = Grid.empty((0.0, 0.0), size_m=size_m)
    g.log_odds[:] = fill
    return g


def occ(grid, x0, y0, x1, y1, value=3.0):
    """Mark the odom rectangle [x0, x1] x [y0, y1] (value 3: occupied, 0: unknown)."""
    r0, c0 = grid.to_cell((x0, y0))
    r1, c1 = grid.to_cell((x1, y1))
    grid.log_odds[r0:r1 + 1, c0:c1 + 1] = value


def cheapest_cost(cost, s, goal):
    """Dijkstra on a cost raster (inf: blocked) with A*'s moves: 8 neighbours,
    a step costs its length times the cell it enters, and a diagonal may not
    cut the corner of a blocked cell. The route's cost, or None."""
    rows, cols = cost.shape
    best, heap = {s: 0.0}, [(0.0, s)]
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if (r, c) == goal:
            return d
        if d > best[(r, c)]:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if not (dr or dc) or not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if not math.isfinite(cost[nr, nc]):
                    continue
                if dr and dc and not (math.isfinite(cost[nr, c]) and math.isfinite(cost[r, nc])):
                    continue
                nd = d + (math.sqrt(2) if dr and dc else 1.0) * cost[nr, nc]
                if nd < best.get((nr, nc), math.inf):
                    best[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, (nr, nc)))
    return None


def route_cost(cost, cells):
    """A route's cost by those moves, or nan if a step isn't one of them."""
    total = 0.0
    for (r, c), (nr, nc) in zip(cells, cells[1:]):
        dr, dc = nr - r, nc - c
        if max(abs(dr), abs(dc)) != 1 or not math.isfinite(cost[nr, nc]):
            return math.nan
        if dr and dc and not (math.isfinite(cost[nr, c]) and math.isfinite(cost[r, nc])):
            return math.nan
        total += (math.sqrt(2) if dr and dc else 1.0) * cost[nr, nc]
    return total


# ------------------------------------------------------------------- grid

class TestMapping(unittest.TestCase):
    ROOM = box(-2.0, -1.5, 3.0, 1.5)

    def test_room_walls_occupied_inside_free_outside_unknown(self):
        m = Mapper()
        for k in range(3):
            m.update(fake_scan(Pose2D(t=k * 0.1), self.ROOM), Pose2D(t=k * 0.1))
        g = m.grid
        self.assertEqual(state_at(g, 3.0, 0.0), "occupied")
        self.assertEqual(state_at(g, -2.0, 1.0), "occupied")
        self.assertEqual(state_at(g, 0.5, 1.5), "occupied")
        self.assertEqual(state_at(g, 1.5, 0.5), "free")
        self.assertEqual(state_at(g, -1.5, -1.0), "free")
        self.assertEqual(state_at(g, 4.0, 0.0), "unknown")      # behind the wall
        self.assertEqual(state_at(g, 0.0, 3.0), "unknown")

    def test_walls_are_thin(self):
        """A wall should be about one cell thick, not smeared."""
        m = Mapper()
        for k in range(3):
            m.update(fake_scan(Pose2D(t=0), self.ROOM), Pose2D(t=0))
        r, _ = m.grid.to_cell((0.0, 0.0))
        row = m.grid.occupied()[r]
        self.assertLessEqual(int(row.sum()), 4)      # two walls, <= 2 cells each

    def test_turned_and_moved_robot_maps_the_same_walls(self):
        m = Mapper()
        pose = Pose2D(t=0, x=0.7, y=-0.4, heading=2.1)
        for _ in range(3):
            m.update(fake_scan(pose, self.ROOM), pose)
        self.assertEqual(state_at(m.grid, 3.0, 0.3), "occupied")
        self.assertEqual(state_at(m.grid, -2.0, -0.3), "occupied")
        self.assertEqual(state_at(m.grid, 1.0, 0.0), "free")

    def test_nan_ranges_change_nothing(self):
        m = Mapper()
        scan = fake_scan(Pose2D(t=0), self.ROOM)
        scan.ranges[:] = np.nan
        m.update(scan, Pose2D(t=0))
        self.assertTrue((m.grid.log_odds == 0).all())

    def test_no_return_beyond_max_range_still_clears_nothing(self):
        """NaN (no return) beams write nothing; only real returns clear."""
        m = Mapper()
        walls = [((2.0, -5.0), (2.0, 5.0))]          # one wall ahead, nothing behind
        m.update(fake_scan(Pose2D(t=0), walls), Pose2D(t=0))
        m.update(fake_scan(Pose2D(t=0), walls), Pose2D(t=0))
        self.assertEqual(state_at(m.grid, 1.0, 0.0), "free")
        self.assertEqual(state_at(m.grid, -1.0, 0.0), "unknown")

    def test_tracked_person_kept_out_of_map(self):
        person = (1.2, 0.0)
        legs = [((1.2, 0.1), 0.06), ((1.2, -0.1), 0.06)]
        m = Mapper()
        for _ in range(3):
            m.update(fake_scan(Pose2D(t=0), self.ROOM, circles=legs), Pose2D(t=0), people=[person])
        r, c = m.grid.to_cell(person)
        self.assertFalse(m.grid.occupied()[r - 5:r + 6, c - 5:c + 6].any())
        self.assertEqual(state_at(m.grid, 3.0, 1.0), "occupied")   # walls still there
        # Without the person given, the legs do go in.
        m2 = Mapper()
        for _ in range(3):
            m2.update(fake_scan(Pose2D(t=0), self.ROOM, circles=legs), Pose2D(t=0))
        self.assertTrue(m2.grid.occupied()[r - 5:r + 6, c - 5:c + 6].any())

    def test_moved_obstacle_clears(self):
        chair = box(1.0, -0.2, 1.4, 0.2)
        m = Mapper()
        for _ in range(3):
            m.update(fake_scan(Pose2D(t=0), self.ROOM + chair), Pose2D(t=0))
        self.assertEqual(state_at(m.grid, 1.0, 0.0), "occupied")
        for _ in range(10):                     # one second of scans
            m.update(fake_scan(Pose2D(t=0), self.ROOM), Pose2D(t=0))
        self.assertEqual(state_at(m.grid, 1.0, 0.0), "free")

    def test_sensor_offset(self):
        m = Mapper(sensor_offset=(0.5, 0.0))
        walls = [((2.0, -5.0), (2.0, 5.0))]
        lidar_pose = Pose2D(t=0, x=0.5)
        for _ in range(2):
            m.update(fake_scan(lidar_pose, walls), Pose2D(t=0))
        self.assertEqual(state_at(m.grid, 2.0, 0.0), "occupied")

    def test_rolls_with_robot_and_keeps_world_positions(self):
        m = Mapper()
        for _ in range(2):
            m.update(fake_scan(Pose2D(t=0), self.ROOM), Pose2D(t=0))
        origin0 = m.grid.origin
        moved = Pose2D(t=1, x=1.6, y=0.2)
        m.update(fake_scan(moved, self.ROOM), moved)
        self.assertNotEqual(m.grid.origin, origin0)
        self.assertEqual(m.grid.shape, (200, 200))
        self.assertEqual(state_at(m.grid, 3.0, 0.0), "occupied")    # same odom spot
        self.assertEqual(state_at(m.grid, -2.0, 0.5), "occupied")
        # Origin moved by whole cells.
        steps = (np.array(m.grid.origin) - np.array(origin0)) / m.grid.res
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)

    def test_recentre_far_jump_forgets_everything(self):
        g = hand_grid()
        self.assertTrue(recentre(g, 50.0, 0.0))
        self.assertTrue((g.log_odds == 0).all())
        self.assertFalse(recentre(g, 50.2, 0.1))

    def test_update_is_fast(self):
        m = Mapper()
        scan = fake_scan(Pose2D(t=0), self.ROOM)
        t = time.perf_counter()
        for _ in range(10):
            m.update(scan, Pose2D(t=0))
        ms = (time.perf_counter() - t) / 10 * 1000
        self.assertLess(ms, 30.0, f"{ms:.1f} ms per scan")


class TestDistanceField(unittest.TestCase):
    def test_matches_world_exact_edt_within_cap(self):
        rng = np.random.default_rng(1)
        mask = rng.random((60, 80)) < 0.01
        exact = _edt(mask)
        capped = edt_capped(mask, 12)
        near = exact <= 12
        np.testing.assert_allclose(capped[near], exact[near], atol=1e-5)
        self.assertTrue((capped[~near] >= 12).all())

    def test_metres_and_cap(self):
        g = hand_grid()
        occ(g, 1.0, 0.0, 1.0, 0.0)
        d = distance_field(g, max_dist=1.0)
        r, c = g.to_cell((1.0, 0.0))
        self.assertEqual(d[r, c], 0.0)
        self.assertAlmostEqual(d[r, c - 10], 0.5, places=5)
        self.assertEqual(d.max(), 1.0)

    def test_fast(self):
        g = hand_grid()
        occ(g, -3, -3, 3, -2.9)
        t = time.perf_counter()
        for _ in range(10):
            distance_field(g, max_dist=1.0)
        ms = (time.perf_counter() - t) / 10 * 1000
        self.assertLess(ms, 15.0, f"{ms:.1f} ms")


# ------------------------------------------------------------------- A*

class TestAStar(unittest.TestCase):
    CFG = PlanConfig()

    def clearance(self, grid, p):
        """Smallest distance to an occupied cell along a plan's full route."""
        d = distance_field(grid, max_dist=2.0)
        return min(d[r, c] for r, c in p.cells)

    def test_straight_line_in_open_space(self):
        g = hand_grid()
        p = plan(g, (-2.0, 0.0), (2.0, 0.0))
        self.assertIsNotNone(p)
        self.assertEqual(len(p.waypoints), 2)
        self.assertAlmostEqual(p.length, 4.0, delta=0.1)

    def test_goes_around_a_chair_and_keeps_clear(self):
        g = hand_grid()
        occ(g, 0.8, -0.25, 1.2, 0.25)            # chair 1 m ahead, goal 3 m ahead
        p = plan(g, (-1.0, 0.0), (2.0, 0.0))
        self.assertIsNotNone(p)
        self.assertGreater(len(p.waypoints), 2)
        self.assertGreater(self.clearance(g, p), self.CFG.half_width + self.CFG.margin)
        self.assertLess(p.length, 4.0)
        cached = CostMap(g, dist=distance_field(g, max_dist=1.0))
        self.assertEqual(plan(g, (-1.0, 0.0), (2.0, 0.0), costmap=cached), p)

    def test_waypoint_segments_avoid_grown_walls(self):
        g = hand_grid()
        occ(g, 0.8, -0.25, 1.2, 0.25)
        cm = CostMap(g)
        p = plan(g, (-1.0, 0.0), (2.0, 0.0), costmap=cm)
        for (x0, y0), (x1, y1) in zip(p.waypoints, p.waypoints[1:]):
            for t in np.linspace(0, 1, 50):
                r, c = g.to_cell((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                self.assertFalse(cm.blocked[r, c])

    def test_around_a_wall_to_a_goal_behind_it(self):
        """Blind corner: the goal is behind a wall, reached through a door."""
        g = hand_grid()
        occ(g, 1.0, -4.9, 1.05, 0.5)             # wall at x = 1 with a gap above y = 0.5
        occ(g, 1.0, 1.5, 1.05, 4.9)
        p = plan(g, (0.0, -2.0), (2.0, -2.0))
        self.assertIsNotNone(p)
        ys = [y for _, y in p.waypoints]
        self.assertGreater(max(ys), 0.6)          # it went up through the door
        self.assertGreater(self.clearance(g, p), self.CFG.half_width + self.CFG.margin)

    def test_no_route_through_a_gap_narrower_than_the_robot(self):
        g = hand_grid()
        occ(g, 1.0, -4.9, 1.05, -0.1)
        occ(g, 1.0, 0.1, 1.05, 4.9)               # 20 cm gap: too narrow
        self.assertIsNone(plan(g, (0.0, 0.0), (2.0, 0.0)))

    def test_unknown_costs_extra_but_is_allowed(self):
        g = hand_grid()
        occ(g, -0.5, 0.3, 0.5, 4.9, value=0.0)    # unknown block above the straight line
        occ(g, -0.5, -4.9, 0.5, -0.3)             # wall below it
        p = plan(g, (-2.0, 0.0), (2.0, 0.0))     # the gap at y=0 is free and wide enough
        self.assertIsNotNone(p)
        self.assertLess(max(y for _, y in p.waypoints), 0.3)
        occ(g, -0.5, -0.3, 0.5, 0.3)              # now the only way is through unknown
        p = plan(g, (-2.0, 0.0), (2.0, 0.0))
        self.assertIsNotNone(p)
        self.assertGreater(max(r for r, _ in p.cells), g.to_cell((0, 0.3))[0])

    def test_blocked_goal_snaps_to_free_space(self):
        g = hand_grid()
        occ(g, 2.0, -1.0, 2.05, 1.0)
        p = plan(g, (0.0, 0.0), (2.0, 0.0))       # goal on the wall itself
        self.assertIsNotNone(p)
        self.assertLess(p.goal[0], 2.0 - self.CFG.half_width)
        self.assertAlmostEqual(p.goal[1], 0.0, delta=0.1)

    def test_start_inside_grown_wall_escapes(self):
        g = hand_grid()
        occ(g, 0.0, -1.0, 0.05, 1.0)
        p = plan(g, (-0.1, 0.0), (-1.5, 0.0))     # 10 cm from the wall, inside the grown band
        self.assertIsNotNone(p)
        self.assertLess(p.goal[0], -1.4)

    def test_goal_off_map_is_clamped(self):
        g = hand_grid()
        p = plan(g, (0.0, 0.0), (20.0, 0.0))
        self.assertIsNotNone(p)
        self.assertGreater(p.goal[0], 4.8)

    def test_keeps_off_walls_in_a_corridor(self):
        g = hand_grid()
        occ(g, -4.9, 0.5, 4.9, 0.55)              # corridor 1 m wide, y in (-0.5, 0.5)
        occ(g, -4.9, -0.55, 4.9, -0.5)
        p = plan(g, (-3.0, 0.3), (3.0, 0.3))      # start and goal near one wall
        mid = [g.to_xy(rc)[1] for rc in p.cells[len(p.cells) // 3: 2 * len(p.cells) // 3]]
        self.assertLess(max(abs(y) for y in mid), 0.25)   # drifts to the middle

    def test_40000_cells_speed(self):
        """The plan's target is under 10 ms on 40,000 cells. Typical routes
        make it; a detour round a wall across the whole map, through clutter,
        takes longer in pure Python, and the full-map fallback longer still."""
        g = hand_grid()
        occ(g, 0.0, -4.5, 0.05, 4.9)               # wall across nearly the whole map
        rng = np.random.default_rng(0)
        for _ in range(30):                        # clutter
            x, y = rng.uniform(-4.5, 4.5, 2)
            occ(g, x, y, x + 0.2, y + 0.2)
        times = {}
        t = time.perf_counter()
        cm = CostMap(g)
        times["costmap"] = (time.perf_counter() - t) * 1000
        for name, start, goal in (("open", (-4.0, 4.0), (-1.0, -3.0)),
                                  ("detour", (-2.0, 3.0), (2.0, 3.0))):
            best = math.inf
            for _ in range(3):
                t = time.perf_counter()
                p = plan(g, start, goal, costmap=cm)
                best = min(best, (time.perf_counter() - t) * 1000)
            times[name] = best
            self.assertIsNotNone(p, name)
        t = time.perf_counter()
        self.assertIsNotNone(plan(g, (-2.0, 3.0), (2.0, 3.0),
                                  costmap=CostMap(g, PlanConfig(coarse=0, max_expanded=None))))
        times["detour, no guide"] = (time.perf_counter() - t) * 1000
        print(f"\n  A* on 200x200: {', '.join(f'{k} {v:.1f} ms' for k, v in times.items())}")
        self.assertLess(times["open"], 10.0)
        self.assertLess(times["detour"], 30.0)
        self.assertLess(times["costmap"], 30.0)

    def test_guide_matches_full_search(self):
        """The guided route costs about what the full fine search's does."""
        g = hand_grid()
        occ(g, 1.0, -4.9, 1.05, 0.5)
        occ(g, 1.0, 1.5, 1.05, 4.9)
        occ(g, -1.0, -1.0, -0.6, -0.6)
        a = plan(g, (0.0, -2.0), (2.0, -2.0))
        b = plan(g, (0.0, -2.0), (2.0, -2.0), cfg=PlanConfig(coarse=0, heuristic_weight=1.0))
        self.assertLess(a.cost, 1.1 * b.cost)

    def test_full_search_finds_the_cheapest_route(self):
        """Without the guide and with an exact heuristic, A* costs what a plain
        Dijkstra does with the same moves (cheapest_cost), and its route keeps
        to those moves (route_cost)."""
        rng = np.random.default_rng(1)
        routes = unreachable = 0
        # The search itself, on small maps of scattered blocked cells, where
        # diagonal squeezes between them are common.
        for _ in range(300):
            rows, cols = (int(v) for v in rng.integers(4, 25, size=2))
            cost = rng.uniform(1.0, 4.0, (rows, cols))
            cost[rng.random((rows, cols)) < rng.uniform(0.0, 0.45)] = math.inf
            free = np.argwhere(np.isfinite(cost))
            if len(free) < 2:
                continue
            s, goal = (tuple(int(v) for v in free[i]) for i in rng.choice(len(free), 2, replace=False))
            m = _Moves(cost)
            found = m.search(s, goal, m.heuristic(*goal))
            want = cheapest_cost(cost, s, goal)
            if want is None:
                self.assertIsNone(found)
                unreachable += 1
            else:
                self.assertAlmostEqual(found[1], want, places=9)
                self.assertAlmostEqual(route_cost(cost, found[0]), want, places=9)
                routes += 1
        # Through plan(), on maps of grown walls and unknown.
        for k in range(4):
            g = hand_grid(size_m=3.0)
            if k % 2:
                occ(g, 0.0, -1.5, 0.05, 1.5)            # a wall right across: no way to the far side
            for _ in range(rng.integers(3, 12)):
                x, y = rng.uniform(-1.5, 1.4, 2)
                occ(g, x, y, x + rng.uniform(0.0, 0.3), y + rng.uniform(0.0, 0.3))
            occ(g, *rng.uniform(-1.5, 1.4, 2), 1.5, 1.5, value=0.0)   # some unknown
            cm = CostMap(g, PlanConfig(coarse=0, heuristic_weight=1.0))
            raster = cm.fine_cost_raster()
            free = np.argwhere(np.isfinite(raster))
            for _ in range(5):
                s, goal = (tuple(int(v) for v in free[i]) for i in rng.choice(len(free), 2, replace=False))
                p = plan(g, tuple(g.to_xy(s)), tuple(g.to_xy(goal)), costmap=cm)
                want = cheapest_cost(raster, s, goal)
                if want is None:
                    self.assertIsNone(p)
                    unreachable += 1
                else:
                    self.assertAlmostEqual(p.cost / g.res, want, places=6)
                    self.assertAlmostEqual(route_cost(raster, p.cells), want, places=6)
                    routes += 1
        self.assertGreater(routes, 100)
        self.assertGreater(unreachable, 10)

    def test_gives_up_on_a_goal_with_no_way_to_it(self):
        """A goal past a wall right across the map: the searches stop at
        PlanConfig.max_expanded cells between them, not all 40,000. On the
        Jetson the flood took 0.14 to 0.38 s a plan, on every frame, and the
        follow loop stood still on stale pictures (robot, 2026-12-13)."""
        for name, wall in (("wall before the edge", (4.0, -4.99, 4.05, 4.99)),
                           ("gap too narrow", (1.0, -4.9, 1.05, -0.1))):
            g = hand_grid()
            occ(g, *wall)
            if name == "gap too narrow":
                occ(g, 1.0, 0.1, 1.05, 4.9)
            cm = CostMap(g)
            self.assertIsNone(plan(g, (0.0, 0.0), (8.0, 2.0), costmap=cm), name)
            searched = cm.guide.expanded + cm.fine.expanded
            print(f"\n  no route ({name}): {searched} cells searched")
            self.assertGreater(searched, 0, name)
            self.assertLessEqual(searched, self.CFG.max_expanded, name)

    def test_the_budget_is_shared_by_the_guide_and_fine_searches(self):
        g = hand_grid()
        occ(g, 1.0, -4.9, 1.05, 0.5)             # the door of test_around_a_wall: about 1,500 cells
        occ(g, 1.0, 1.5, 1.05, 4.9)
        whole = plan(g, (0.0, -2.0), (2.0, -2.0))
        self.assertIsNotNone(whole)
        self.assertLess(whole.expanded, self.CFG.max_expanded)
        short = PlanConfig(max_expanded=whole.expanded - 1)
        self.assertIsNone(plan(g, (0.0, -2.0), (2.0, -2.0), cfg=short))
        self.assertIsNotNone(plan(g, (0.0, -2.0), (2.0, -2.0), cfg=PlanConfig(max_expanded=whole.expanded)))

    def test_the_longest_route_on_the_map_fits_the_budget(self):
        """Round a wall across nearly the whole map, through clutter (the
        detour of test_40000_cells_speed): a real route must not be cut."""
        g = hand_grid()
        occ(g, 0.0, -4.5, 0.05, 4.9)
        rng = np.random.default_rng(0)
        for _ in range(30):
            x, y = rng.uniform(-4.5, 4.5, 2)
            occ(g, x, y, x + 0.2, y + 0.2)
        p = plan(g, (-2.0, 3.0), (2.0, 3.0))
        self.assertIsNotNone(p)
        print(f"\n  longest route: {p.expanded} of {self.CFG.max_expanded} cells")
        self.assertLess(p.expanded, 0.9 * self.CFG.max_expanded)

    def test_narrow_gap_only_the_fine_grid_sees(self):
        """A 45 cm gap: open for a 34 cm grown robot, found by the fallback if not the guide."""
        g = hand_grid()
        occ(g, 1.0, -4.99, 1.05, -0.225)
        occ(g, 1.0, 0.225, 1.05, 4.99)
        p = plan(g, (0.0, 0.0), (2.0, 0.0))
        self.assertIsNotNone(p)


class TestTravelDistance(unittest.TestCase):
    def test_around_a_wall(self):
        g = hand_grid()
        occ(g, 1.0, -4.9, 1.05, 0.5)
        d = travel_distance(g, (0.0, -1.0))
        r, c = g.to_cell((2.0, -1.0))
        self.assertGreater(d[r, c], 2.0 * 1.5)      # straight line 2 m, the way round ~3.6 m
        r0, c0 = g.to_cell((0.0, -1.0))
        self.assertEqual(d[r0, c0], 0.0)

    def test_max_dist_and_unknown(self):
        g = hand_grid()
        d = travel_distance(g, (0.0, 0.0), max_dist=1.0)
        r, c = g.to_cell((2.0, 0.0))
        self.assertTrue(math.isinf(d[r, c]))
        occ(g, 0.5, -5.0, 0.6, 4.99, value=0.0)     # unknown strip, wall to wall
        r, c = g.to_cell((1.0, 0.0))
        self.assertTrue(math.isfinite(travel_distance(g, (0.0, 0.0))[r, c]))
        self.assertTrue(math.isinf(travel_distance(g, (0.0, 0.0), through_unknown=False)[r, c]))


# ------------------------------------------------------------- frontiers

class TestFrontiers(unittest.TestCase):
    def test_side_door_off_a_corridor(self):
        """Corridor seen from inside, a door in its left wall to an unseen
        room: the biggest frontier is through the door, and A* reaches it."""
        walls = [((-1.0, -0.6), (4.0, -0.6)), ((4.0, -0.6), (4.0, 0.6)), ((-1.0, -0.6), (-1.0, 0.6)),
                 ((-1.0, 0.6), (1.6, 0.6)), ((2.4, 0.6), (4.0, 0.6)),          # 0.8 m door
                 ((-6.0, 3.5), (10.0, 3.5))]                                   # the room's far wall
        m = Mapper()
        for _ in range(3):
            m.update(fake_scan(Pose2D(t=0), walls), Pose2D(t=0))
        fs = find_frontiers(m.grid)
        self.assertTrue(fs)
        vx, vy = fs[0].viewpoint
        self.assertGreater(vy, 0.6)                   # in the room, through the door
        p = plan(m.grid, (0.0, 0.0), fs[0].viewpoint)
        self.assertIsNotNone(p)
        self.assertLess(math.dist(p.goal, fs[0].viewpoint), 0.1)

    def test_open_end_beyond_range_leaves_no_false_free_space(self):
        """Beams with no return (NaN) clear nothing, so a corridor whose far
        end is out of range ends in unknown, with a frontier along it."""
        walls = [((-1.0, -0.6), (9.0, -0.6)), ((-1.0, 0.6), (9.0, 0.6)), ((-1.0, -0.6), (-1.0, 0.6))]
        m = Mapper()
        for _ in range(3):
            m.update(fake_scan(Pose2D(t=0), walls, max_range=3.0), Pose2D(t=0))
        self.assertEqual(state_at(m.grid, 4.0, 0.0), "unknown")
        fs = find_frontiers(m.grid)
        self.assertTrue(fs)
        self.assertGreater(fs[0].centroid[0], 0.5)

    def test_closed_room_has_no_frontiers(self):
        m = Mapper()
        for _ in range(3):
            m.update(fake_scan(Pose2D(t=0), box(-1.0, -1.0, 1.0, 1.0)), Pose2D(t=0))
        self.assertEqual(find_frontiers(m.grid), [])

    def test_mask_is_free_cells_next_to_unknown(self):
        g = hand_grid()
        occ(g, 1.0, -5.0, 4.99, 4.99, value=0.0)   # right part unknown
        mask = frontier_mask(g)
        cols = np.nonzero(mask.any(axis=0))[0]
        self.assertEqual(len(cols), 1)
        self.assertEqual(cols[0], g.to_cell((1.0, 0.0))[1] - 1)

    def test_tiny_groups_dropped(self):
        g = hand_grid()
        occ(g, 0.0, 0.0, 0.0, 0.0, value=0.0)      # one unknown cell: 4 frontier cells around it
        self.assertEqual(find_frontiers(g, min_size=5), [])
        self.assertEqual(len(find_frontiers(g, min_size=1)), 1)


if __name__ == "__main__":
    unittest.main()
