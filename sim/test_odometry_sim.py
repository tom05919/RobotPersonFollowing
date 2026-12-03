"""Odometry on the simulated robot: the plan's stage 1 pass check (a 2 m square
ends within 15 cm and 10 deg of where odometry says), both ways round.

    python3 -m unittest sim/test_odometry_sim.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jetson"))
import square_test                    # noqa: E402
from odometry import wrap             # noqa: E402


class TestOdometrySim(unittest.TestCase):
    def check(self, ccw):
        pose, (tx, ty, th) = square_test.run_sim(side=2.0, ccw=ccw, say=lambda *a: None)
        err = math.hypot(pose.x - tx, pose.y - ty)
        derr = abs(math.degrees(wrap(pose.heading - th)))
        self.assertLess(err, square_test.PASS_M, f"{err * 100:.1f} cm off")
        self.assertLess(derr, square_test.PASS_DEG, f"{derr:.1f} deg off")
        # and it drove the square: back near the start, facing the start direction
        self.assertLess(math.hypot(tx, ty), 0.15)
        self.assertLess(abs(math.degrees(th)), 10)

    def test_square_left(self):
        self.check(ccw=True)

    def test_square_right(self):
        self.check(ccw=False)


if __name__ == "__main__":
    unittest.main()
