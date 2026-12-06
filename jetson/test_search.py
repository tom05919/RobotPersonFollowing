"""Tests for the frontier search (jetson/search.py).

    python3 -m unittest jetson/test_search.py
"""
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from goals import GoalSelector  # noqa: E402
from search import FrontierSearch  # noqa: E402
from world import Grid, PersonEstimate, Pose2D  # noqa: E402

FREE, WALL = -2.0, 2.0


def junction():
    """A corridor along +x (y in -0.5..0.5, x in 0..3) that the LiDAR has
    seen, with an opening on the left at x 2..2.5 leading to unknown space.
    Two frontiers: straight ahead at x = 3, and up the side opening."""
    g = Grid(origin=(-1.0, -3.0), log_odds=np.zeros((120, 120)), res=0.05)

    def box(x0, x1, y0, y1, v):
        e = 1e-6                                # keep float error off cell edges
        (r0, c0), (r1, c1) = g.to_cell((x0 + e, y0 + e)), g.to_cell((x1 + e, y1 + e))
        g.log_odds[r0:r1 + 1, c0:c1 + 1] = v

    box(0.0, 3.0, -0.5, 0.5, FREE)          # the corridor
    box(2.0, 2.5, 0.5, 1.0, FREE)           # the side opening
    box(-0.05, -0.05, -0.55, 0.55, WALL)    # back wall
    box(-0.05, 3.0, -0.55, -0.55, WALL)     # right wall
    box(-0.05, 1.95, 0.55, 0.55, WALL)      # left wall, before the opening
    box(2.55, 3.0, 0.55, 0.55, WALL)        # left wall, after it
    return g


def person(x, y, vx, vy):
    return PersonEstimate(0.0, (x, y, vx, vy), np.diag([1.0, 1.0, 0.1, 0.1]), seen=False,
                          hidden_by="structure")


ROBOT = Pose2D(0.0, x=0.5, y=0.0)


class TestFrontiers(unittest.TestCase):
    def test_two_frontier_clusters(self):
        g = junction()
        f = FrontierSearch.frontier_cells(g.free(), g.unknown())
        big = [c for c in FrontierSearch.clusters(f) if len(c) >= FrontierSearch.MIN_CLUSTER]
        self.assertEqual(len(big), 2)

    def test_turned_left_searches_the_opening(self):
        s = FrontierSearch()
        x, y, face = s.choose(junction(), person(2.25, 0.3, 0.0, 0.5), ROBOT, 3.0,
                              (0.0, 2.25, 0.3, math.pi / 2))
        self.assertTrue(2.0 <= x <= 2.5 and y > 0.5, (x, y))
        self.assertGreater(face, 0.5)             # facing up the opening (+y)

    def test_walked_on_searches_straight_ahead(self):
        s = FrontierSearch()
        x, y, face = s.choose(junction(), person(2.6, 0.0, 0.5, 0.0), ROBOT, 3.0,
                              (0.0, 2.6, 0.0, 0.0))
        self.assertGreater(x, 2.8, (x, y))
        self.assertLess(abs(face), 0.5)            # facing +x

    def test_unreachable_in_the_time_is_ruled_out(self):
        s = FrontierSearch()
        # Lost at the back of the corridor 0.3 s ago: they can't be at either frontier yet.
        self.assertIsNone(s.choose(junction(), person(0.3, 0.0, 0.5, 0.0), ROBOT, 0.3,
                                   (0.0, 0.3, 0.0, 0.0)))

    def test_reached_viewpoint_is_dropped(self):
        s = FrontierSearch()
        lost = (0.0, 2.25, 0.3, math.pi / 2)
        est = person(2.25, 0.3, 0.0, 0.5)
        first = s.choose(junction(), est, ROBOT, 3.0, lost)
        there = Pose2D(4.0, x=first[0], y=first[1])
        second = s.choose(junction(), est, there, 4.0, lost)
        self.assertGreater(math.hypot(second[0] - first[0], second[1] - first[1]), 0.5)

    def test_parent_term_favours_last_choice(self):
        # eq. 10: a candidate at the last choice gets its score back, decayed
        # with distance; one 1.2 m away gets much less.
        s = FrontierSearch()
        args = (junction(), person(2.5, 0.25, 0.0, 0.0), ROBOT, 3.0, (0.0, 2.5, 0.25, None))
        straight = [r for r in s.score(*args) if r["fx"] > 2.9][0]
        s.parent = (straight["x"], straight["y"], 1.0)
        vp = {round(r["fx"], 1): r["Vp"] for r in s.score(*args)}
        self.assertAlmostEqual(vp[3.0], 1.0, places=2)
        self.assertLess(vp[2.3], 0.4)

    def test_viewpoint_stands_back_from_an_unseen_jamb(self):
        # Shrink the side opening's seen floor to a thin strip with unknown
        # on both sides, as when the door jamb hasn't been seen: the robot
        # must stand back in the corridor, not in the gap.
        g = junction()
        g.log_odds[g.to_cell((2.0, 0.55))[0]:, g.to_cell((2.0, 0.0))[1]:g.to_cell((2.5, 0.0))[1] + 1] = 0.0
        r0, c0 = g.to_cell((2.2, 0.55))
        r1, c1 = g.to_cell((2.3, 1.0))
        g.log_odds[r0:r1 + 1, c0:c1 + 1] = FREE
        stand = g.distance_field(unknown_is_obstacle=True)
        for r in FrontierSearch().score(g, person(2.25, 0.3, 0.0, 0.5), ROBOT, 3.0,
                                         (0.0, 2.25, 0.3, math.pi / 2)):
            rc = g.to_cell((r["x"], r["y"]))
            self.assertGreaterEqual(stand[rc[0], rc[1]], FrontierSearch.STAND_CLEARANCE - 1e-9)
            self.assertTrue(g.free()[rc[0], rc[1]])

    def test_unreachable_viewpoint_is_given_up(self):
        s = FrontierSearch()
        lost = (0.0, 2.25, 0.3, math.pi / 2)
        est = person(2.25, 0.3, 0.0, 0.5)
        stuck = Pose2D(0.0, x=0.5, y=0.0)             # never moves
        first = s.choose(junction(), est, stuck, 3.0, lost)
        later = s.choose(junction(), est, stuck, 3.0 + FrontierSearch.VIEWPOINT_TIMEOUT_S + 0.1, lost)
        self.assertNotEqual(first[:2], later[:2])

    def test_fast_enough_on_a_full_grid(self):
        g = Grid.empty((0, 0), size_m=10.0)            # 200 x 200 = 40,000 cells
        g.log_odds[60:140, 60:140] = FREE
        g.log_odds[60, 60:140] = WALL
        s = FrontierSearch()
        start = time.perf_counter()
        s.choose(g, person(0.0, 0.0, 0.3, 0.0), Pose2D(0.0), 5.0, (0.0, 0.0, 0.0, 0.0))
        self.assertLess(time.perf_counter() - start, 2.0)


class TestWithSelector(unittest.TestCase):
    def test_selector_uses_frontier_when_lost(self):
        sel = GoalSelector(searcher=FrontierSearch())
        g = junction()
        seen = PersonEstimate(0.0, (2.25, 0.3, 0.0, 0.5), np.diag([0.01] * 4), seen=True)
        sel.update(seen, ROBOT, 0.0, grid=g)
        hidden = dict(seen=False, hidden_by="structure", trail=[(0.0, 2.25, 0.3)])
        robot = Pose2D(0.0, x=0.5, y=0.0)
        first = None
        for k in range(1, 120):
            t = 0.1 * k
            est = PersonEstimate(t, (2.25, 0.3 + 0.5 * t, 0.0, 0.5),
                                 np.diag([0.05 + 0.5 * t] * 2 + [0.1] * 2), **hidden)
            goal = sel.update(est, robot, t, grid=g)
            if goal.kind == "viewpoint" and (goal.x, goal.y) != (2.25, 0.3):
                first = goal                            # the first frontier it picks
                break
            if goal.kind in ("trail", "viewpoint"):     # pretend it drives and turns at once
                robot = Pose2D(t, x=goal.x, y=goal.y, heading=goal.face or 0.0)
        self.assertIsNotNone(first)
        self.assertGreater(t, 4.5)                      # after looking round (3 x 1.5 s)
        self.assertTrue(2.0 <= first.x <= 2.5 and first.y > 0.5, first)

if __name__ == "__main__":
    unittest.main()
