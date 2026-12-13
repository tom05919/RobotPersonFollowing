"""Tests for jetson/nav_replay.py, on hand-made top-down snapshots.

    python3 -m unittest jetson/test_nav_replay.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_replay import replay, scan_from_snapshot  # noqa: E402


def snapshot(t, heading=0.0, body=True):
    """The robot at the origin: a wall 2 m ahead, a wall 1 m behind and, with
    body, its own frame 0.15 m behind as the LD19 sees it."""
    pts = []
    for k in range(-20, 21):
        pts += [2.0, 0.05 * k]                       # wall ahead
        pts += [-1.0, 0.05 * k]                      # wall behind
    if body:
        for deg in range(115, 160, 3):
            for side in (1, -1):
                a = math.radians(side * deg)
                pts += [0.15 * math.cos(a), 0.15 * math.sin(a)]
    c, s = math.cos(heading), math.sin(heading)
    pts = [v for i in range(0, len(pts), 2)
           for v in (c * pts[i] - s * pts[i + 1], s * pts[i] + c * pts[i + 1])]
    return {"t": t, "robot": {"x": 0.0, "y": 0.0, "heading": heading}, "scan": pts,
            "goal": {"kind": "follow", "x": 0.6, "y": -0.2, "face": -0.3},
            "person": {"x": 1.7, "y": -0.5, "vx": 0.0, "vy": 0.0}, "people": [], "route": None}


class TestScan(unittest.TestCase):
    def test_drop_rear_leaves_out_the_body_and_keeps_the_wall_behind(self):
        snap = snapshot(0.0, heading=0.7)
        full, cut = scan_from_snapshot(snap), scan_from_snapshot(snap, drop_rear=0.32)
        self.assertEqual(len(full) - len(cut), 30)            # the 30 body points
        self.assertTrue((cut.ranges > 0.32).all())
        behind = abs((cut.angles + math.pi) % (2 * math.pi) - math.pi) > math.radians(150)
        self.assertGreater(int(behind.sum()), 0)               # the wall 1 m behind stays

    def test_angles_are_in_the_robot_frame(self):
        scan = scan_from_snapshot(snapshot(0.0, heading=1.0, body=False))
        ahead = scan.ranges == scan.ranges.min()
        self.assertAlmostEqual(float(abs(scan.angles[ahead]).min()), math.pi, delta=0.05)


class TestReplay(unittest.TestCase):
    def test_wall_behind_does_not_steer_away_from_the_person(self):
        snaps = [snapshot(0.1 * k) for k in range(10)]
        r = replay(snaps, [0.85])[0]
        self.assertLess(r["body_clear_m"], 0.05)
        self.assertLess(r["turn_dps"], 0.0)
        self.assertGreaterEqual(r["turn_dps"], -60.0)

    def test_close_follow_recomputes_the_old_backwards_goal(self):
        snap = snapshot(0.0)
        snap["person"].update(x=0.56, y=-0.21)
        snap["goal"].update(x=-0.56, y=0.21)
        r = replay([snap], [0.0])[0]
        self.assertEqual(r["speed_mps"], 0)
        self.assertLess(r["turn_dps"], 0)
        self.assertEqual(r["goal_xy"], (0, 0))

    def test_one_command_per_time_from_the_map_built_before_it(self):
        snaps = [snapshot(0.1 * k) for k in range(10)]
        out = replay(snaps, [0.55, 0.85])
        self.assertEqual(len(out), 2)
        for r, t in zip(out, (0.6, 0.9)):
            self.assertAlmostEqual(r["t"], t)
        self.assertAlmostEqual(out[0]["person_deg"], math.degrees(math.atan2(-0.5, 1.7)))
        self.assertIsNotNone(out[0]["body_clear_m"])           # the map was there

    def test_the_body_seen_as_a_wall_is_gone_with_drop_rear(self):
        snaps = [snapshot(0.1 * k) for k in range(10)]
        with_body = replay(snaps, [0.85])[0]["body_clear_m"]
        without = replay(snaps, [0.85], drop_rear=0.32)[0]["body_clear_m"]
        self.assertLess(with_body, 0.05)
        self.assertGreater(without, 0.5)


if __name__ == "__main__":
    unittest.main()
