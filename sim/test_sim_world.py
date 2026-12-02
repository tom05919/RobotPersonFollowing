"""The sim's scenes, simulated LD19 and detections (sim_world.py, sim_lidar.py,
run_scenes.py).

    python3 -m unittest sim/test_sim_world.py
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_scenes as rs                                       # noqa: E402
from sim_lidar import (HIT_BLIND, HIT_FLOOR, HIT_PERSON, HIT_WALL, MOUNT,   # noqa: E402
                       POINTS)
from sim_world import (SCENES, Route, Scene, SimWorld, Swap, room,   # noqa: E402
                       stand, wall)


def box_room(people=(), **kw):
    return Scene("test", "test", 2.0, list(people) or [stand(9.0, 3.0)],
                 room(-2.0, -1.5, 3.0, 1.5), **kw)


class TestLidar(unittest.TestCase):
    def test_wall_distances_and_rate(self):
        world = SimWorld(box_room(), lidar_noise=0.0)
        world.advance(1.0)
        self.assertEqual(len(world.scans), 10)                 # 10 Hz
        scan = world.scans[-1]
        self.assertEqual(len(scan), POINTS)
        self.assertTrue(np.all(np.diff(scan.stamps) > 0))
        self.assertAlmostEqual(scan.stamps[-1] - scan.stamps[0], 0.1 * (POINTS - 1) / POINTS, 6)
        pose = world.poses[-1]

        def at(deg):
            i = int(np.argmin(np.abs(np.angle(np.exp(1j * (scan.angles - math.radians(deg)))))))
            return scan.ranges[i]
        # Inner faces 0.05 m in from the wall lines; the sensor sits MOUNT ahead of the axle.
        self.assertAlmostEqual(at(0), 3.0 - 0.05 - pose.x - MOUNT[0], delta=0.02)
        self.assertAlmostEqual(at(90), 1.5 - 0.05 - pose.y, delta=0.02)
        self.assertAlmostEqual(at(-90), 1.5 - 0.05 + pose.y, delta=0.02)
        self.assertTrue(math.isnan(at(180)))                   # the mast's blind wedge
        labels = world.scan_truth[-1][0]
        self.assertTrue(np.all((labels == HIT_WALL) | (labels == HIT_BLIND)))

    def test_clockwise_sweep(self):
        world = SimWorld(box_room())
        world.advance(0.2)
        a = world.scans[-1].angles
        step = np.angle(np.exp(1j * np.diff(a)))
        self.assertTrue(np.allclose(step, -2 * math.pi / POINTS))
        self.assertTrue(np.all((a >= -math.pi) & (a < math.pi)))

    def test_leg_clusters(self):
        world = SimWorld(box_room([stand(1.5, 0.0)]), lidar_noise=0.0)
        world.advance(0.2)
        scan, (labels, person) = world.scans[-1], world.scan_truth[-1]
        legs = labels == HIT_PERSON
        self.assertGreater(legs.sum(), 4)
        self.assertTrue(np.all(person[legs] == 0))
        pts = scan.points()[legs[np.isfinite(scan.ranges)]]
        # Two legs, 0.2 m apart: the hits split into y > 0 and y < 0.
        self.assertTrue((pts[:, 1] > 0.05).any() and (pts[:, 1] < -0.05).any())
        self.assertTrue(np.all(np.abs(pts[:, 0] - 1.44) < 0.08))

    def test_braking_hits_floor(self):
        summary, world = rs.run(SCENES["braking"])
        self.assertFalse(summary["fell"])
        self.assertGreater(summary["max_tilt_deg"], 4.0)
        self.assertGreater(summary["floor_hits"], 100)
        self.assertLess(summary["nearest_floor_hit"], 4.5)
        # Standing still before the run: no floor hits.
        first = np.concatenate([lab for lab, _ in world.scan_truth[:5]])
        self.assertFalse((first == HIT_FLOOR).any())


class TestDetections(unittest.TestCase):
    def test_wall_hides_you(self):
        scene = Scene("t", "t", 3.0, [Route([(2.5, 0.0), (2.5, 2.5)], speed=1.0, start=0.0)],
                      [wall(2.0, 0.8, 2.0, 4.0), wall(-1.0, 0.8, 2.0, 0.8)], dropout=0.0)
        world = SimWorld(scene)
        world.advance(3.0)
        first, last = world.frames[0], world.frames[-1]
        self.assertTrue(first[2][0][1])
        self.assertEqual(len(first[1]), 1)
        self.assertAlmostEqual(first[1][0].range, 2.5, delta=0.05)
        self.assertFalse(last[2][0][1])
        self.assertEqual(last[2][0][2], "structure")
        self.assertEqual(last[1], [])

    def test_swap_and_dropout(self):
        scene = box_room([stand(1.5, 0.3), stand(1.5, -0.3)], swaps=(Swap(1.0, 0, 1),), dropout=0.0,
                         dropouts=((0.5, 0.7),))
        world = SimWorld(scene)
        world.advance(1.5)
        by_t = {round(t, 2): dets for t, dets, _ in world.frames}
        early = [d for t, dets in by_t.items() if t < 0.5 for d in dets]
        late = [d for t, dets in by_t.items() if t > 1.0 for d in dets]
        dropped = [d for t, dets in by_t.items() if 0.5 <= t < 0.7 for d in dets]
        you_early = [d for d in early if d.likeness > 0.7]
        you_late = [d for d in late if d.likeness > 0.7]
        self.assertEqual({d.track_id for d in you_early}, {1})
        self.assertEqual({d.track_id for d in you_late}, {2})
        self.assertTrue(all(d.likeness < 0.7 for d in dropped))
        self.assertGreater(you_early[0].bearing, 0)            # you're on the left


class TestRunner(unittest.TestCase):
    def test_every_scene_runs_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            for name, scene in SCENES.items():
                short = Scene(**{**scene.__dict__, "seconds": 1.0})
                summary, _ = rs.run(short, log=d)
                self.assertGreaterEqual(summary["scans"], 9, name)
                log = rs.load_run(Path(d) / f"{name}.npz")
                self.assertEqual(len(log["scans"]), summary["scans"])
                self.assertEqual(log["scan_truth"].shape, (summary["scans"], POINTS))
                self.assertGreater(len(log["poses"]), 190)
                self.assertEqual(log["scene"]["name"], name)
                self.assertEqual(log["telemetry"].shape[1], len(log["telemetry_columns"]))


if __name__ == "__main__":
    unittest.main()
