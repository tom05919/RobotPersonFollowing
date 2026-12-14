"""jetson/speed_test.py's arithmetic and verdict, on hand-made telemetry rows.
sim/test_speed_test.py runs the whole test against the sim.

    python3 -m unittest jetson/test_speed_test.py
"""
import inspect
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safety       # noqa: E402
import speed_test   # noqa: E402


def rows(encoder_sum, velocity_pwm, n=100):
    return [{"encoder_left": encoder_sum // 2, "encoder_right": encoder_sum - encoder_sum // 2,
             "velocity_pwm": velocity_pwm} for _ in range(n)]


# A run the robot would pass at 0.6 m/s (the sim's figures with the Jetson on).
GOOD = speed_test.Held(asked=0.6, cmd_mm_s=600, speed=0.58, integral=0.80, encoder_sum=38,
                       pwm=2150, stop_m=0.51, lean_deg=5.8, ended="")


class TestIntegral(unittest.TestCase):
    """The robot's own figures, 2026-12-13 (docs/2026-12-14-how-fast.md)."""

    def test_standing(self):
        got = speed_test.integrals(rows(0, -1204))
        print(f"standing, velocity_pwm -1204: integral {got[-1]:.0f}")
        self.assertAlmostEqual(got[-1], 1852, delta=1)
        self.assertAlmostEqual(got[0], got[-1])

    def test_held_at_the_old_limit(self):
        got = speed_test.integrals(rows(30, -459))
        print(f"held 0.48 m/s, encoder sum 30, velocity_pwm -459: integral {got[-1]:.0f}")
        self.assertAlmostEqual(got[-1], 6706, delta=1)

    def test_a_jump_in_the_encoders_is_smoothed_as_the_firmware_smooths_it(self):
        # Velocity_PI low-passes the encoder sum (0.84 / 0.16) before its gain:
        # one tick after a jump from 0 to 30 the firmware has seen 16% of it.
        got = speed_test.integrals(rows(0, 0, n=5) + rows(30, 130 * 30 * 0.16, n=1))
        print(f"integral one tick after the encoder sum jumps 0 -> 30: {got[-1]:.1f}")
        self.assertAlmostEqual(got[-1], 0.0, delta=0.01)


class TestVerdict(unittest.TestCase):
    def test_a_good_run_passes(self):
        print(GOOD)
        self.assertEqual(GOOD.problems(), [])
        self.assertTrue(GOOD.ok)

    def test_each_limit(self):
        for change, word in ((dict(integral=speed_test.INTEGRAL_OK + 0.01), "integral"),
                             (dict(encoder_sum=speed_test.ENCODER_SUM_OK + 1), "encoder"),
                             (dict(stop_m=speed_test.STOP_OK_M + 0.01), "stop"),
                             (dict(ended="motors off"), "motors off")):
            run = replace(GOOD, **change)
            print(run)
            self.assertFalse(run.ok, change)
            self.assertEqual(len(run.problems()), 1, run.problems())
            self.assertIn(word, run.problems()[0])

    def test_stop_limit_is_where_the_lidar_gate_starts_to_slow(self):
        # A robot that needs more than this to stop from the fastest speed tested
        # is still moving when it reaches something the gate first slowed it for.
        gate = inspect.signature(safety.lidar_speed_caps).parameters
        stop_gap, slow_gap, top = (gate[k].default for k in ("stop_gap", "slow_gap", "max_speed"))
        slows_from = stop_gap + max(speed_test.SPEEDS) * (slow_gap - stop_gap) / top
        print(f"the lidar gate slows {max(speed_test.SPEEDS)} m/s from a gap of {slows_from:.2f} m; "
              f"speed test's stop limit {speed_test.STOP_OK_M} m")
        self.assertAlmostEqual(speed_test.STOP_OK_M, slows_from)

    def test_firmware_that_clamped_the_command_is_named(self):
        run = replace(GOOD, cmd_mm_s=500, speed=0.48)
        print(run)
        self.assertFalse(run.ok)
        self.assertIn("500 mm/s", run.problems()[0])
        self.assertIn("firmware", run.problems()[0])


if __name__ == "__main__":
    unittest.main()
