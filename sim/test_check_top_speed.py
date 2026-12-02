"""The top-speed check finds the speed loop's integral clamp (Velocity_PI, 8000)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as B        # noqa: E402
import check_top_speed as T    # noqa: E402


class TestTopSpeed(unittest.TestCase):
    def test_half_a_metre_per_second_is_fine(self):
        r = T.run(0.5, (449, 185), 12.5)
        self.assertFalse(r["fell"])
        self.assertGreater(r["speed"], 0.45)
        self.assertLess(r["integral"], T.MAX_INTEGRAL_USE)
        self.assertGreater(T.headroom(r["cruise_pwm"]), T.MIN_HEADROOM)

    def test_integral_clamp_caps_the_speed_below_the_motors(self):
        clamped = T.run(0.8, (449, 185), 12.5)
        self.assertGreater(clamped["integral"], 0.99)
        self.assertLess(clamped["speed"], 0.7)
        freer = T.run(0.8, (449, 185), 12.5, integral_limit=16000)
        self.assertGreater(freer["speed"], 0.75)
        self.assertEqual(B.VELOCITY_I_LIMIT, 8000)             # put back after the run
        self.assertEqual(T.drive_cmd.DRIVE_SPEED_LIMIT, 500)


if __name__ == "__main__":
    unittest.main()
