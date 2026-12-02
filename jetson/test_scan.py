"""Tests for jetson/scan.py on hand-made scans.

    python3 -m unittest jetson/test_scan.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan as sc   # noqa: E402
from world import Pose2D, Scan   # noqa: E402

N = 450


def make_scan(ranges=None, t0=10.0, duration=0.1, n=N):
    """One turn, angles from -pi upward in the order measured, like the driver's."""
    angles = sc.wrap(np.linspace(-math.pi, math.pi, n, endpoint=False))
    if ranges is None:
        ranges = np.full(n, 3.0)
    elif callable(ranges):
        ranges = np.array([ranges(a) for a in angles], dtype=float)
    stamps = t0 + np.linspace(0, duration, n)
    return Scan(t0=t0, angles=angles, ranges=ranges, strength=np.full(n, 200.0), stamps=stamps)


def deg(x):
    return math.radians(x)


class TestFrames(unittest.TestCase):
    def test_flip_and_mount(self):
        a = sc.to_robot_frame(np.radians([0, 90, 270, 180]))
        np.testing.assert_allclose(a, np.radians([0, -90, 90, -180]), atol=1e-12)
        b = sc.to_robot_frame(np.radians([0, 90]), mount_angle=math.pi)
        np.testing.assert_allclose(b, np.radians([-180, 90]), atol=1e-12)
        self.assertTrue(np.all((a >= -math.pi) & (a < math.pi)))


class TestGateAndMask(unittest.TestCase):
    def test_range_gate_keeps_slots(self):
        r = np.full(N, 3.0)
        r[:3] = [0.01, 13.0, np.nan]
        s = sc.range_gate(make_scan(r))
        self.assertEqual(len(s), N)
        self.assertTrue(np.isnan(s.ranges[:3]).all())
        self.assertTrue(np.isfinite(s.ranges[3:]).all())

    def test_min_strength(self):
        s = make_scan()
        s.strength[:10] = 5
        out = sc.range_gate(s, min_strength=10)
        self.assertEqual(int(np.isnan(out.ranges).sum()), 10)

    def test_wedge_across_180(self):
        w = [(deg(170), deg(-170))]
        hit = sc.in_wedges(np.radians([175, -175, 180, 160, 0, -160]), w)
        self.assertEqual(hit.tolist(), [True, True, True, False, False, False])

    def test_mask_wedge_and_body(self):
        s = make_scan(lambda a: 0.08 if abs(a - deg(90)) < deg(2) else 3.0)
        out = sc.mask(s, [(deg(170), deg(-170))], body_radius=0.1)
        behind = np.abs(s.angles) > deg(171)
        left = s.ranges < 0.1
        self.assertTrue(np.isnan(out.ranges[behind]).all())
        self.assertTrue(np.isnan(out.ranges[left]).all())
        ahead = np.abs(s.angles) < deg(160)
        self.assertTrue(np.isfinite(out.ranges[ahead & ~left]).all())

    def test_learn_mask(self):
        # the mast blocks 172-188 deg in every scan; a passing foot at 45 deg in one scan only
        def scans():
            for k in range(10):
                yield make_scan(lambda a, k=k: 0.12 if abs(a) > deg(172)
                                else (0.2 if k == 3 and abs(a - deg(45)) < deg(3) else 3.0))
        wedges = sc.learn_mask(list(scans()))
        self.assertEqual(len(wedges), 1)
        start, end = wedges[0]
        self.assertAlmostEqual(math.degrees(start), 172, delta=2.1)
        self.assertAlmostEqual(math.degrees(end), -172, delta=2.1)
        out = sc.mask(make_scan(), wedges)
        self.assertTrue(np.isnan(out.ranges[np.abs(out.angles) > deg(174)]).all())
        self.assertTrue(np.isfinite(out.ranges[np.abs(out.angles) < deg(170)]).all())

    def test_learn_mask_nothing(self):
        self.assertEqual(sc.learn_mask([make_scan()] * 3), [])


class TestTilt(unittest.TestCase):
    def test_floor_range_matches_plan(self):
        # the plan's numbers, LiDAR at 0.3 m: 5.7 m for 3 deg, 3.4 m for 5, 2.4 m for 7
        for pitch, want in ((3, 5.7), (5, 3.4), (7, 2.4)):
            d = sc.floor_range(np.array([0.0]), deg(pitch), 0.3)[0]
            self.assertAlmostEqual(d, want, delta=0.07)
        self.assertEqual(sc.floor_range(np.array([math.pi]), deg(5), 0.3)[0], math.inf)
        self.assertEqual(sc.floor_range(np.array([0.0]), 0.0, 0.3)[0], math.inf)

    def test_braking_fake_wall_removed(self):
        # leaning 7 deg forward, the scan plane hits the floor 2.4 m ahead: a
        # fake wall there. A real wall 1.5 m ahead and the walls behind stay.
        h, pitch = 0.3, deg(7)

        def ranges(a):
            if abs(a) < deg(30):
                return 1.5 if abs(a) < deg(5) else h / math.sin(pitch * math.cos(a))
            return 3.0
        s = make_scan(ranges)
        out = sc.tilt_filter(s, pitch, h)
        front = np.abs(s.angles) < deg(30)
        wall = np.abs(s.angles) < deg(5)
        self.assertTrue(np.isnan(out.ranges[front & ~wall]).all())
        np.testing.assert_allclose(out.ranges[wall], 1.5)
        np.testing.assert_allclose(out.ranges[np.abs(s.angles) > deg(100)], 3.0)

    def test_at_rest_keeps_far_walls(self):
        s = make_scan(np.full(N, 11.9))
        out = sc.tilt_filter(s, 0.0, 0.3)
        self.assertTrue(np.isfinite(out.ranges).all())

    def test_level_pitch_and_per_point_pitch(self):
        s = make_scan(np.full(N, 4.0))
        # balancing still at 2 deg is level for this mount: nothing dropped
        self.assertTrue(np.isfinite(sc.tilt_filter(s, deg(2), 0.3, level_pitch=deg(2)).ranges).all())
        # leaning 8 deg forward from half way through the turn: only the later
        # forward points lose their 4 m returns (floor at 0.3 / sin(7.2 deg) = 2.4 m)
        late = np.arange(N) >= N // 2
        p = np.where(late, deg(8), 0.0)
        out = sc.tilt_filter(s, p, 0.3, margin=0.0)
        ahead = np.abs(s.angles) < deg(25)
        self.assertFalse(np.isnan(out.ranges[ahead & ~late]).any())
        self.assertTrue(np.isnan(out.ranges[ahead & late]).all())


class TestDeskew(unittest.TestCase):
    def test_turning_smear_removed(self):
        # the robot turns left at 60 deg/s past a wall point that is fixed in the room
        omega = deg(60)
        s = make_scan()
        heading = omega * (s.stamps - s.stamps[0])
        # a fixed landmark at room angle 30 deg is seen at 30 - heading(t)
        seen = sc.wrap(deg(30) - heading)
        raw = Scan(t0=s.t0, angles=seen, ranges=s.ranges, strength=s.strength, stamps=s.stamps)
        out = sc.deskew(raw, heading)
        # every point now reads as seen from the last heading
        want = sc.wrap(deg(30) - heading[-1])
        np.testing.assert_allclose(sc.wrap(out.angles - want), 0, atol=1e-9)

    def test_interpolate_across_pi(self):
        poses = [Pose2D(t=0.0, heading=deg(179), pitch=0.0), Pose2D(t=0.1, heading=deg(-179), pitch=deg(4))]
        h, p = sc.interpolate(poses, np.array([0.05, -1.0, 1.0]))
        self.assertAlmostEqual(abs(math.degrees(h[0])), 180, delta=1e-6)
        self.assertAlmostEqual(math.degrees(h[1]), 179)
        self.assertAlmostEqual(math.degrees(h[2]), -179)
        self.assertAlmostEqual(math.degrees(p[0]), 2)


class TestCleaner(unittest.TestCase):
    def test_full_pipeline(self):
        h = 0.3
        s = make_scan(lambda a: 0.05 if abs(a) > deg(175) else
                      (h / math.sin(deg(7) * math.cos(a)) if abs(a) < deg(20) else 1.5))
        poses = [Pose2D(t=s.t0 - 0.05, heading=0.0, pitch=deg(7)),
                 Pose2D(t=s.t0 + 0.2, heading=deg(12), pitch=deg(7))]
        c = sc.ScanCleaner(height=h, mask=[(deg(175), deg(-175))], body_radius=0.1)
        out = c.clean(s, poses)
        self.assertEqual(len(out), N)
        self.assertTrue(np.isnan(out.ranges[np.abs(s.angles) < deg(20)]).all())   # floor
        self.assertTrue(np.isnan(out.ranges[np.abs(s.angles) > deg(175)]).all())  # mast
        self.assertEqual(int(np.isfinite(out.ranges).sum()),
                         int(((np.abs(s.angles) >= deg(20)) & (np.abs(s.angles) <= deg(175))).sum()))
        # deskewed: the first point turned by the heading change over the scan
        dh = deg(12) * 0.1 / 0.25
        self.assertAlmostEqual(sc.wrap(np.array([out.angles[0] - s.angles[0]]))[0], -dh, places=6)

    def test_without_poses(self):
        s = make_scan(np.full(N, 11.5))
        out = sc.ScanCleaner().clean(s)
        np.testing.assert_array_equal(out.angles, s.angles)
        self.assertTrue(np.isfinite(out.ranges).all())


if __name__ == "__main__":
    unittest.main()
