"""jetson/square_test.py and jetson/odometry.py against the sim: driving a 2 m
square by odometry ends within stage A's target of the true start (15 cm,
10 deg). The sim's gyro and encoders are clean, so this checks the odometry's
math and the driving, not the robot's sensors.

    python3 -m unittest sim/test_square_test.py
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jetson"))
import square_test                 # noqa: E402
from odometry import wrap_deg      # noqa: E402


class TestSquare(unittest.TestCase):
    def test_odometry_matches_the_sim_after_a_2m_square(self):
        (ox, oy, oh), (tx, ty, th) = square_test.sim_square(2.0, report=lambda _: None)
        self.assertLess(math.hypot(ox, oy), 0.05, "drove home by its own reckoning")
        self.assertLess(math.hypot(tx - ox, ty - oy), 0.15)
        self.assertLess(abs(wrap_deg(th - oh)), 10.0)


if __name__ == "__main__":
    unittest.main()
