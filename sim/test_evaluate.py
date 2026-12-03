"""The evaluation harness (evaluate.py) and the simulated beacon (sim_beacon.py).

    python3 -m unittest sim/test_evaluate.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev                                  # noqa: E402
from sim_beacon import SimBeacon                       # noqa: E402
from sim_world import chair, pillar, wall              # noqa: E402
from world import Pose2D                               # noqa: E402


class TestBeacon(unittest.TestCase):
    def test_rate_and_noise(self):
        b = SimBeacon(seed=1, outlier=0.0)
        pose = Pose2D(t=0.0, x=0.0, y=0.0, heading=math.pi / 2)
        readings = [b.poll(k * 0.02, pose, (0.0, 3.0)) for k in range(500)]   # 10 s at 50 Hz
        got = [r for r in readings if r is not None]
        self.assertEqual(len(got), 100)                           # 10 Hz
        err = np.array([r.bearing for r in got])                  # straight ahead: truth is 0
        self.assertLess(abs(err.mean()), 0.05)
        self.assertAlmostEqual(err.std(), SimBeacon.SIGMA, delta=0.03)
        self.assertIsNone(got[0].range)

    def test_range_and_outliers(self):
        b = SimBeacon(seed=2, outlier=1.0, range_sigma=0.1)
        r = b.poll(0.0, Pose2D(t=0.0), (2.0, 0.0))
        self.assertAlmostEqual(r.range, 2.0, delta=0.5)
        self.assertLessEqual(abs(r.bearing), math.pi)

    def test_same_seed_same_readings(self):
        a = [SimBeacon(seed=3).poll(0.0, Pose2D(t=0.0), (1.0, 1.0)).bearing for _ in range(2)]
        self.assertEqual(a[0], a[1])


class TestMetrics(unittest.TestCase):
    def test_part_distance(self):
        w = wall(0.0, 0.0, 4.0, 0.0)                              # 0.1 m thick along x
        self.assertAlmostEqual(ev.part_distance(w, [(2.0, 1.0)])[0], 0.95, places=6)
        self.assertAlmostEqual(ev.part_distance(w, [(2.0, 0.0)])[0], 0.0)
        diag = wall(0.0, 0.0, 3.0, 3.0)
        self.assertAlmostEqual(ev.part_distance(diag, [(0.0, 2.0)])[0], math.sqrt(2) - 0.05, places=6)
        self.assertAlmostEqual(ev.part_distance(pillar(1.0, 1.0, 0.2), [(1.0, 2.0)])[0], 0.8)
        slabs = [p for p in chair(0.0, 0.0) if p[0] == "slab"]
        self.assertAlmostEqual(min(ev.part_distance(p, [(1.0, 0.0)])[0] for p in slabs), 0.79, places=6)

    def test_clearance(self):
        path = np.array([(0.0, 0.0), (1.0, 0.0), (1.5, 0.0)])
        c = ev.clearance([pillar(2.0, 0.0, 0.15)], path)
        self.assertAlmostEqual(c, 0.5 - 0.15 - ev.ROBOT_HALF_WIDTH)
        self.assertEqual(ev.clearance([], path), math.inf)

    def test_losses(self):
        t = np.arange(0, 10, 0.1)
        seen = np.ones_like(t, dtype=bool)
        seen[:5] = False                    # not seen yet at the start: not a loss
        seen[20:23] = False                 # 0.3 s: too short
        seen[40:60] = False                 # 2 s, then found
        seen[80:] = False                   # lost at the end
        out = ev.losses(t, seen)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0][0], 4.0)
        self.assertAlmostEqual(out[0][1] - out[0][0], 2.0)
        self.assertIsNone(out[1][1])

    def test_identity(self):
        people = np.array([[(0.0, 0.0), (5.0, 0.0)]] * 6)
        est = np.array([(0.1, 0.0), (np.nan, np.nan), (2.5, 0.0), (4.9, 0.1), (0.0, 0.2), (5.0, 0.0)])
        labels = ev.identity_labels(est, people)
        self.assertEqual(list(labels), [0, -2, -1, 1, 0, 1])
        self.assertEqual(ev.identity_switches(labels), 3)

    def test_conditions(self):
        self.assertEqual(ev.split_condition("5+beacon"), (5, True))
        self.assertEqual(ev.split_condition("1"), (1, False))
        with self.assertRaises(ValueError):
            ev.split_condition("5+lidar")
        self.assertIsNone(ev.available(["1"])["1"])


class TestTrials(unittest.TestCase):
    """The baseline's known failures show up in the numbers."""

    def test_chair_baseline_pushes_into_it(self):
        r = ev.trial(("chair", "1", 0))
        self.assertGreater(r["touch_s"], 1.0)
        self.assertLess(r["clearance"], 0.0)
        self.assertFalse(r["success"])

    def test_blind_corner_baseline_loses_them(self):
        r = ev.trial(("blind-corner", "1", 0))
        self.assertEqual(r["lost"], 1)
        self.assertEqual(r["found"], 0)
        self.assertFalse(r["success"])

    def test_hallway_baseline_follows(self):
        r = ev.trial(("hallway", "1", 0))
        self.assertTrue(r["success"])
        self.assertEqual(r["id_switches"], 0)
        self.assertLess(r["gap_err"], 0.7)
        self.assertEqual(r["touch_s"], 0.0)

    def test_really_lost_scenes_lose_the_baseline(self):
        for name in ("side-room", "two-doors", "through-room", "branch-room"):
            r = ev.trial((name, "1", 0))
            self.assertEqual((r["lost"], r["found"], r["success"]), (1, 0, False), name)
            self.assertEqual(r["touch_s"], 0.0, name)

    def test_beacon_reaches_the_controller(self):
        r = ev.trial(("blind-corner", "1+beacon", 0))
        self.assertGreater(r["beacon_readings"], 150)          # 10 Hz over 20 s

    def test_stack_conditions_plug_in(self):
        """Conditions 2+ come from jetson/stack.py; a stand-in shows the plumbing."""
        import types
        made, fed = [], []

        class Fake(ev.Direct):
            def beacon(self, reading):
                fed.append(reading)

        fake = types.ModuleType("stack")
        fake.make_controller = lambda n: made.append(n) or Fake()
        sys.modules["stack"] = fake
        try:
            self.assertIsNone(ev.available(["5+beacon"])["5+beacon"])
            r = ev.trial(("hallway", "5+beacon", 0))
        finally:
            del sys.modules["stack"]
        self.assertEqual(made, [5])
        self.assertTrue(r["success"])
        self.assertGreater(len(fed), 150)

    def test_missing_stack_is_skipped_with_why(self):
        sys.modules["stack"] = None                   # makes "import stack" fail
        try:
            why = ev.available(["5"])["5"]
        finally:
            del sys.modules["stack"]
        self.assertIn("stack.py not available", why)

    def test_table(self):
        rows = [ev.trial(("hallway", "1", k)) for k in range(2)]
        text = ev.table(rows, ["hallway"], ["1"])
        self.assertIn("2/2", text)
        self.assertIn("ALL", text)


if __name__ == "__main__":
    unittest.main()
