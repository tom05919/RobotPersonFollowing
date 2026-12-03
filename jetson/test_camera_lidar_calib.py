"""camera_lidar_calib.py: the fit recovers a known camera pose and field of view."""
import math
import unittest

import numpy as np

from camera_lidar_calib import CameraLidarCalib, fit, predicted_column


def readings(x, y, yaw, hfov, n=8, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    f = 640 / math.tan(math.radians(hfov) / 2)
    pts = []
    for k in range(n):                       # spread across the picture, 0.8-3 m
        a = math.radians(-40 + 80 * k / (n - 1))
        r = 0.8 + 2.2 * ((k * 3) % n) / n
        pts.append((r * math.cos(a), r * math.sin(a)))
    cols = predicted_column((x, y, yaw, f), pts, 1280) + noise_px * rng.normal(size=n)
    return cols, pts


class TestFit(unittest.TestCase):
    def test_recovers_yaw_offset_and_fov(self):
        cols, pts = readings(0.04, -0.01, math.radians(3.0), 92.0)
        c = fit(cols, pts, prior=(0.04, -0.01))
        self.assertAlmostEqual(math.degrees(c.cam_yaw), 3.0, places=2)
        self.assertAlmostEqual(c.hfov_deg, 92.0, places=1)
        self.assertLess(c.rms_deg, 0.01)

    def test_finds_position_from_the_readings_with_a_loose_prior(self):
        cols, pts = readings(0.05, 0.02, math.radians(-2.0), 100.0)
        c = fit(cols, pts, hfov_deg=100.0, prior=(0.0, 0.0), prior_sigma=0.2)
        self.assertAlmostEqual(c.cam_x, 0.05, delta=0.01)
        self.assertAlmostEqual(c.cam_y, 0.02, delta=0.01)
        self.assertAlmostEqual(math.degrees(c.cam_yaw), -2.0, delta=0.1)

    def test_pixel_noise_gives_a_small_error(self):
        cols, pts = readings(0.0, 0.0, math.radians(1.5), 100.0, n=10, noise_px=3.0)
        c = fit(cols, pts)
        self.assertAlmostEqual(math.degrees(c.cam_yaw), 1.5, delta=0.5)
        self.assertAlmostEqual(c.hfov_deg, 100.0, delta=2.0)

    def test_needs_enough_readings(self):
        with self.assertRaises(ValueError):
            fit([600, 700], [(1, 0), (1, 0.1)])


class TestCalib(unittest.TestCase):
    def test_robot_bearing_corrects_yaw_and_offset(self):
        c = CameraLidarCalib(cam_x=0.05, cam_y=0.03, cam_yaw=math.radians(2.0))
        # Something 2 m straight ahead of the axle.
        target = (2.0, 0.0)
        cam_b = math.atan2(target[1] - 0.03, target[0] - 0.05) - math.radians(2.0)
        self.assertAlmostEqual(c.robot_bearing(cam_b, 2.0), 0.0, places=3)

    def test_camera_bearing_matches_geometry(self):
        import geometry
        c = CameraLidarCalib(hfov_deg=100.0)
        self.assertAlmostEqual(math.degrees(c.camera_bearing(300)),
                               geometry.bearing_deg(300, 1280, 100.0), places=6)

    def test_save_and_load(self):
        import tempfile
        from pathlib import Path
        c = CameraLidarCalib(cam_x=0.01, cam_yaw=0.02, hfov_deg=95.0, rms_deg=0.3, samples=7)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            self.assertIsNone(CameraLidarCalib.load(p))
            c.save(p)
            self.assertEqual(CameraLidarCalib.load(p), c)


if __name__ == "__main__":
    unittest.main()
