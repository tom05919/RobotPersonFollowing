"""Tests for the shared types (jetson/world.py).

    python3 -m unittest jetson/test_world.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world import (Command, Detection, Goal, Grid, PersonEstimate, Pose2D, Scan,  # noqa: E402
                   wrap_angle)


class TestWrapAngle(unittest.TestCase):
    def test_wraps_into_range(self):
        self.assertAlmostEqual(wrap_angle(3 * math.pi / 2), -math.pi / 2)
        self.assertAlmostEqual(wrap_angle(-3 * math.pi / 2), math.pi / 2)
        self.assertAlmostEqual(wrap_angle(0.3), 0.3)
        self.assertAlmostEqual(wrap_angle(math.pi), -math.pi)


class TestPose2D(unittest.TestCase):
    def test_round_trip(self):
        pose = Pose2D(t=0.0, x=1.0, y=2.0, heading=0.7)
        pts = np.array([[0.5, 0.0], [1.0, -2.0], [-3.0, 0.25]])
        np.testing.assert_allclose(pose.to_robot(pose.to_odom(pts)), pts, atol=1e-12)

    def test_left_is_positive(self):
        # Facing +y in odom, a point 1 m ahead is at odom (x, y + 1); 1 m to the left is (x - 1, y).
        pose = Pose2D(t=0.0, x=2.0, y=3.0, heading=math.pi / 2)
        np.testing.assert_allclose(pose.to_odom([1.0, 0.0]), [2.0, 4.0], atol=1e-12)
        np.testing.assert_allclose(pose.to_odom([0.0, 1.0]), [1.0, 3.0], atol=1e-12)

    def test_defaults(self):
        pose = Pose2D(t=5.0)
        self.assertEqual((pose.x, pose.y, pose.heading, pose.v, pose.omega, pose.pitch), (0, 0, 0, 0, 0, 0))


class TestScan(unittest.TestCase):
    def make(self, n=4):
        return Scan(t0=10.0,
                    angles=np.linspace(0, 2 * math.pi, n, endpoint=False),
                    ranges=[1.0, np.nan, 2.0, 0.5][:n],
                    strength=[200] * n,
                    stamps=10.0 + np.arange(n) * 0.1 / n)

    def test_points_skip_nan_and_are_left_positive(self):
        scan = self.make()
        self.assertEqual(len(scan), 4)
        np.testing.assert_array_equal(scan.valid, [True, False, True, True])
        # angles 0, pi/2 (NaN), pi, 3pi/2: ahead, (skipped), behind, right.
        np.testing.assert_allclose(scan.points(), [[1.0, 0.0], [-2.0, 0.0], [0.0, -0.5]], atol=1e-12)

    def test_mismatched_lengths_refused(self):
        with self.assertRaises(ValueError):
            Scan(t0=0.0, angles=[0.0, 1.0], ranges=[1.0], strength=[1, 1], stamps=[0, 0])


class TestDetection(unittest.TestCase):
    def test_position_in_odom(self):
        pose = Pose2D(t=0.0, x=1.0, y=0.0, heading=math.pi / 2)
        det = Detection(t=0.0, bearing=0.0, range=2.0, range_source="legs", track_id=3, likeness=0.9)
        np.testing.assert_allclose(det.position(pose), (1.0, 2.0), atol=1e-12)

    def test_no_range(self):
        det = Detection(t=0.0, bearing=0.2)
        self.assertIsNone(det.position(Pose2D(t=0.0)))

    def test_range_source_checked(self):
        with self.assertRaises(ValueError):
            Detection(t=0.0, bearing=0.0, range=1.0, range_source="lidar")
        with self.assertRaises(ValueError):
            Detection(t=0.0, bearing=0.0, range=1.0)
        with self.assertRaises(ValueError):
            Detection(t=0.0, bearing=0.0, range_source="box")


class TestPersonEstimate(unittest.TestCase):
    def test_accessors(self):
        est = PersonEstimate(t=1.0, mean=[1.0, 2.0, 0.3, 0.4], cov=np.diag([0.04, 0.01, 1.0, 1.0]),
                             trail=[(0.5, 0.9, 1.9)])
        self.assertEqual(est.xy, (1.0, 2.0))
        self.assertEqual(est.velocity, (0.3, 0.4))
        self.assertAlmostEqual(est.speed, 0.5)
        self.assertAlmostEqual(est.position_sigma, 0.2)
        self.assertTrue(est.seen)
        self.assertEqual(est.hidden_by, "none")

    def test_hidden_by_checked(self):
        with self.assertRaises(ValueError):
            PersonEstimate(t=0.0, mean=np.zeros(4), cov=np.eye(4), hidden_by="wall")

    def test_trail_not_shared(self):
        a = PersonEstimate(t=0.0, mean=np.zeros(4), cov=np.eye(4))
        b = PersonEstimate(t=0.0, mean=np.zeros(4), cov=np.eye(4))
        a.trail.append((0.0, 0.0, 0.0))
        self.assertEqual(b.trail, [])


class TestGrid(unittest.TestCase):
    def test_empty_is_unknown_and_centred(self):
        g = Grid.empty(center=(1.0, -1.0), size_m=10.0)
        self.assertEqual(g.shape, (200, 200))
        self.assertTrue(g.unknown().all())
        self.assertFalse(g.occupied().any() or g.free().any())
        np.testing.assert_array_equal(g.to_cell((1.0, -1.0)), [100, 100])

    def test_cell_round_trip(self):
        g = Grid.empty(center=(0.0, 0.0), size_m=2.0)
        rc = np.array([[0, 0], [3, 7], [39, 39]])
        np.testing.assert_array_equal(g.to_cell(g.to_xy(rc)), rc)
        # Row runs along y, column along x.
        np.testing.assert_allclose(g.to_xy([0, 1]) - g.to_xy([0, 0]), [0.05, 0.0])
        self.assertFalse(g.in_bounds([40, 0]))
        self.assertTrue(g.in_bounds([39, 0]))

    def test_states(self):
        g = Grid.empty(center=(0.0, 0.0), size_m=1.0)
        g.log_odds[0, 0] = 2.0
        g.log_odds[0, 1] = -2.0
        self.assertTrue(g.occupied()[0, 0] and g.free()[0, 1] and g.unknown()[0, 2])

    def test_distance_field_matches_brute_force(self):
        rng = np.random.default_rng(0)
        g = Grid(origin=(0.0, 0.0), log_odds=np.zeros((23, 31)), res=0.1)
        g.log_odds[rng.random(g.shape) < 0.03] = 3.0
        occ = np.argwhere(g.occupied())
        rr, cc = np.indices(g.shape)
        brute = np.sqrt(((rr[..., None] - occ[:, 0]) ** 2 + (cc[..., None] - occ[:, 1]) ** 2).min(axis=-1))
        np.testing.assert_allclose(g.distance_field(), brute * 0.1, atol=1e-12)

    def test_distance_field_without_obstacles(self):
        g = Grid.empty(center=(0.0, 0.0), size_m=1.0)
        self.assertTrue(np.isinf(g.distance_field()).all())
        self.assertTrue((g.distance_field(unknown_is_obstacle=True) == 0).all())


class TestGoalAndCommand(unittest.TestCase):
    def test_goal_kind_checked(self):
        self.assertEqual(Goal("follow", 1.0, 2.0).xy, (1.0, 2.0))
        self.assertIsNone(Goal("stop", 0.0, 0.0).face)
        with self.assertRaises(ValueError):
            Goal("wander", 0.0, 0.0)

    def test_command(self):
        self.assertEqual(Command(0.9, -200.0).clamped(), Command(0.5, -120.0))
        self.assertAlmostEqual(Command.from_si(0.2, math.pi / 2).turn_dps, 90.0)
        self.assertEqual(Command.stop(), Command(0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
