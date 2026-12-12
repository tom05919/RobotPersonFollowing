"""Tests for the camera settings (jetson/camera.py): fixed short exposure
against motion blur, and the frame numbers the follow app logs.

    python3 -m unittest jetson/test_camera.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera import exposure_command, frame_stats            # noqa: E402


class TestExposure(unittest.TestCase):
    def test_fixed_exposure(self):
        cmd = exposure_command(0, exposure_ms=5.0, gain=40, mains_hz=60)
        self.assertEqual(cmd[:3], ["v4l2-ctl", "-d", "/dev/video0"])
        controls = dict(c.split("=") for c in cmd[-1].split(","))
        self.assertEqual(controls, {"auto_exposure": "1", "exposure_time_absolute": "50",
                                    "gain": "40", "power_line_frequency": "2"})

    def test_auto_exposure_keeps_only_the_mains(self):
        controls = dict(c.split("=") for c in exposure_command(1, None, None, 50)[-1].split(","))
        self.assertEqual(controls, {"auto_exposure": "3", "power_line_frequency": "1"})

    def test_exposure_is_in_steps_of_100_us_and_at_least_one(self):
        controls = dict(c.split("=") for c in exposure_command(0, 0.01, 0, 60)[-1].split(","))
        self.assertEqual(controls["exposure_time_absolute"], "1")


class TestFrameStats(unittest.TestCase):
    def test_brightness_and_sharpness(self):
        flat = np.full((720, 1280, 3), 120, dtype=np.uint8)
        noisy = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        b, s = frame_stats(flat)
        self.assertAlmostEqual(b, 120.0, delta=1.0)
        self.assertGreater(frame_stats(noisy)[1], s)


if __name__ == "__main__":
    unittest.main()
