"""Tests for the top-down view's data (jetson/topdown.py) and its demo run.

    python3 -m unittest jetson/test_topdown.py
"""
import base64
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topdown                                                       # noqa: E402
import topdown_replay                                                # noqa: E402
from world import Goal, Grid, PersonEstimate, Pose2D, Scan           # noqa: E402


def xy(flat):
    return np.asarray(flat).reshape(-1, 2)


class TestScan(unittest.TestCase):
    def test_points_land_in_odom_frame(self):
        # Robot at (1, 2) facing left (+y): a return 1 m straight ahead is at (1, 3),
        # one 2 m to its left (angle +90 deg) is at (-1, 2).
        pose = Pose2D(t=0, x=1.0, y=2.0, heading=math.pi / 2)
        scan = Scan(t0=0, angles=[0.0, math.pi / 2], ranges=[1.0, 2.0],
                    strength=[200, 200], stamps=[0, 0])
        np.testing.assert_allclose(xy(topdown.scan_points(scan, pose)), [[1, 3], [-1, 2]], atol=1e-3)

    def test_missing_returns_are_left_out(self):
        pose = Pose2D(t=0)
        scan = Scan(t0=0, angles=[0.0, 0.1, 0.2, 0.3], ranges=[1.0, np.nan, np.inf, 0.0],
                    strength=[1] * 4, stamps=[0] * 4)
        self.assertEqual(len(topdown.scan_points(scan, pose)), 2)

    def test_no_pose_no_scan(self):
        scan = Scan(t0=0, angles=[0.0], ranges=[1.0], strength=[1], stamps=[0])
        self.assertIsNone(topdown.scan_points(scan, None))


class TestGrid(unittest.TestCase):
    def make(self):
        g = Grid(origin=(-1.0, 2.0), log_odds=np.zeros((3, 4)), res=0.5)
        g.log_odds[0, 1] = 3.0          # occupied: row 0 (y), col 1 (x)
        g.log_odds[2, 3] = -3.0         # free
        return g

    def test_cells_keep_row_y_col_x_order(self):
        v = topdown.grid_view(self.make())
        self.assertEqual((v["w"], v["h"]), (4, 3))
        self.assertEqual(v["origin"], [-1.0, 2.0])
        cells = np.frombuffer(base64.b64decode(v["cells"]), np.uint8).reshape(3, 4)
        self.assertEqual(cells[0, 1], topdown.OCCUPIED)
        self.assertEqual(cells[2, 3], topdown.FREE)
        self.assertEqual(int((cells == topdown.UNKNOWN).sum()), 10)

    def test_rev_changes_only_with_the_cells(self):
        g = self.make()
        a = topdown.grid_view(g)["rev"]
        self.assertEqual(topdown.grid_view(g)["rev"], a)
        g.log_odds[1, 1] = 3.0
        self.assertNotEqual(topdown.grid_view(g)["rev"], a)

    def test_log_odds_only_grid(self):
        class Bare:                     # no occupied()/free(): thresholds log_odds
            origin, res = (0.0, 0.0), 0.05
            log_odds = np.array([[2.0, -2.0, 0.0]])
        cells = topdown.grid_cells(Bare())
        self.assertEqual(cells.tolist(), [[topdown.OCCUPIED, topdown.FREE, topdown.UNKNOWN]])


class TestPerson(unittest.TestCase):
    def test_ellipse_axes_and_angle(self):
        # 0.3 m sigma along y, 0.1 m along x: 2-sigma axes 0.6 and 0.2, major axis along y.
        a, b, ang = topdown.ellipse(np.diag([0.1 ** 2, 0.3 ** 2, 1, 1]))
        self.assertAlmostEqual(a, 0.6, places=3)
        self.assertAlmostEqual(b, 0.2, places=3)
        self.assertAlmostEqual(abs(ang), math.pi / 2, places=3)

    def test_ellipse_tilted(self):
        rot = np.array([[1, -1], [1, 1]]) / math.sqrt(2)              # 45 deg
        cov = np.eye(4)
        cov[:2, :2] = rot @ np.diag([0.5 ** 2, 0.1 ** 2]) @ rot.T
        a, b, ang = topdown.ellipse(cov)
        self.assertAlmostEqual(a, 1.0, places=3)
        self.assertAlmostEqual(ang, math.pi / 4, places=3)

    def test_person_view(self):
        est = PersonEstimate(t=1.0, mean=[2, 1, 0.5, 0], cov=np.eye(4) * 0.01, seen=False,
                             hidden_by="structure", trail=[(0.0, 1.0, 1.0), (0.5, 1.5, 1.0)])
        v = topdown.person_view(est)
        self.assertEqual((v["x"], v["y"], v["vx"], v["vy"]), (2.0, 1.0, 0.5, 0.0))
        self.assertFalse(v["seen"])
        self.assertEqual(v["hidden_by"], "structure")
        self.assertEqual(v["trail"], [1.0, 1.0, 1.5, 1.0])


class TestSnapshot(unittest.TestCase):
    def full(self):
        g = Grid.empty(center=(0, 0), size_m=1.0)
        return topdown.snapshot(
            pose=Pose2D(t=3.0, x=0.1, y=0.2, heading=0.3),
            scan=Scan(t0=3.0, angles=[0.0], ranges=[1.0], strength=[1], stamps=[3.0]),
            grid=g,
            person=PersonEstimate(t=3.0, mean=np.zeros(4), cov=np.eye(4)),
            goal=Goal("follow", 1.0, 2.0, face=0.5),
            route=[(0, 0), (1, 1)], people=[(3, 4)], status="ok")

    def test_json_ready_and_timed_by_pose(self):
        snap = self.full()
        json.dumps(snap)                    # no numpy types left
        self.assertEqual(snap["t"], 3.0)
        self.assertEqual(snap["goal"], {"kind": "follow", "x": 1.0, "y": 2.0, "face": 0.5})
        self.assertEqual(snap["route"], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(snap["people"], [[3.0, 4.0]])

    def test_everything_optional(self):
        snap = topdown.snapshot()
        json.dumps(snap)
        for key in ("robot", "scan", "grid", "person", "goal", "route"):
            self.assertIsNone(snap[key])

    def test_serve_leaves_out_a_grid_the_viewer_has(self):
        feed = topdown.Feed()
        self.assertEqual(topdown.serve("/world", "", feed)[0], 503)
        snap = self.full()
        feed.publish(snap)
        code, body, kind = topdown.serve("/world", "", feed)
        self.assertEqual((code, kind), (200, "application/json"))
        self.assertIn("cells", json.loads(body)["grid"])
        self.assertFalse(json.loads(body)["can_save_map"])
        rev = snap["grid"]["rev"]
        again = json.loads(topdown.serve("/world", "grid=" + rev, feed, can_save_map=True)[1])
        self.assertEqual(again["grid"], {"rev": rev, "same": True})
        self.assertTrue(again["can_save_map"])
        self.assertIsNone(topdown.serve("/frame", "", feed))
        self.assertEqual(topdown.serve("/topdown.js", "", feed)[0], 200)
        self.assertEqual(topdown.serve("/topdown", "", feed)[0], 200)

    def test_log_round_trip_fills_grids_back_in(self):
        a, b = self.full(), self.full()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.jsonl"
            feed = topdown.Feed(record_to=path)
            feed.publish(a)
            feed.publish(b)
            feed.close()
            lines = path.read_text().splitlines()
            self.assertTrue(json.loads(lines[1])["grid"]["same"])      # written once
            back = list(topdown.read_log(path))
        self.assertEqual(back, [a, b])

    def test_save_map_keeps_a_complete_replayable_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed = topdown.Feed()
            feed.publish(topdown.snapshot())
            self.assertIsNone(feed.save_map(tmp))
            snap = self.full()
            feed.publish(snap)
            first = feed.save_map(tmp)
            second = feed.save_map(tmp)
            self.assertEqual(first.suffix, ".jsonl")
            self.assertNotEqual(first, second)
            self.assertEqual(list(topdown.read_log(first)), [snap])
            self.assertCountEqual(Path(tmp).iterdir(), [first, second])


class TestDemoRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snaps = topdown_replay.demo_run(seconds=16.0)

    def test_corner_hides_the_person_then_they_are_found(self):
        seen = [s["person"]["seen"] for s in self.snaps]
        first_hidden = seen.index(False)
        self.assertIn(True, seen[first_hidden:])
        kinds = {s["goal"]["kind"] for s in self.snaps}
        self.assertTrue({"follow", "predicted", "trail"} <= kinds)

    def test_uncertainty_grows_while_hidden(self):
        hidden = [s["person"]["ellipse"][0] for s in self.snaps if not s["person"]["seen"]]
        self.assertGreater(hidden[-1], 3 * hidden[0])

    def test_scan_sees_the_wall_beside_the_start(self):
        s = self.snaps[0]
        pts = xy(s["scan"])
        self.assertGreater(len(pts), 400)
        self.assertTrue(np.any(np.abs(pts[:, 1] + 1.0) < 0.02))       # the right-hand wall, y = -1

    def test_map_fills_in(self):
        g = self.snaps[-1]["grid"]
        cells = np.frombuffer(base64.b64decode(g["cells"]), np.uint8)
        self.assertGreater(int((cells == topdown.FREE).sum()), 2000)
        self.assertGreater(int((cells == topdown.OCCUPIED).sum()), 200)


class TestSimRun(unittest.TestCase):
    """A tiny log in sim/run_scenes.py's .npz layout, made here (no MuJoCo needed)."""

    def test_reads_a_scene_runner_log(self):
        n, pts = 3, 8
        angles = np.tile(np.linspace(-math.pi, math.pi, pts, endpoint=False), (n, 1))
        ranges = np.full((n, pts), 2.0)
        ranges[:, 1] = np.nan                                   # no return
        person = np.full((n, pts), -1, np.int16)
        person[:, 4] = 0                                        # straight ahead: the person
        t = np.arange(n) * 0.1
        pose = np.array([(ti, 0.1 * ti, 0.0, 0.0, 0.1, 0.0, 0.0) for ti in np.arange(0, 0.3, 0.005)])
        people = np.array([(ti, i, 2.0 + 0.5 * ti, 0.0 + i, 0.0, 0.5)
                           for ti in np.arange(0.005, 0.3, 0.005) for i in (0, 1)])
        sight = np.array([(0.0, 0, 1, 0, 1), (0.15, 0, 0, 2, 1)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.npz"
            np.savez(path, scan_t0=t, scan_angles=angles, scan_ranges=ranges,
                     scan_strength=np.full((n, pts), 200.0), scan_stamps=t[:, None] + np.zeros((n, pts)),
                     scan_person=person, pose=pose, people=people, sight=sight,
                     scene=json.dumps({"name": "tiny"}))
            snaps = topdown_replay.sim_run(path)
        self.assertEqual(len(snaps), 3)
        self.assertEqual(len(snaps[0]["scan"]), 2 * (pts - 1))
        self.assertTrue(snaps[0]["person"]["seen"])
        self.assertFalse(snaps[2]["person"]["seen"])
        self.assertEqual(snaps[2]["person"]["hidden_by"], "structure")
        self.assertEqual(len(snaps[2]["people"]), 1)            # the other person
        cells = np.frombuffer(base64.b64decode(snaps[-1]["grid"]["cells"]), np.uint8)
        self.assertGreater(int((cells == topdown.OCCUPIED).sum()), 0)
        # The ray that hit the person isn't in the map: no occupied cell 2 m straight ahead.
        g = snaps[-1]["grid"]
        grid = cells.reshape(g["h"], g["w"])
        row = int((0.0 - g["origin"][1]) / g["res"])
        col = int((0.02 + 2.0 - g["origin"][0]) / g["res"])
        self.assertFalse((grid[row - 1:row + 2, col - 1:col + 2] == topdown.OCCUPIED).any())


if __name__ == "__main__":
    unittest.main()
