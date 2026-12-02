"""Tests for jetson/odometry.py with made-up telemetry rows. No robot, no numpy.

    python3 -m unittest jetson/test_odometry.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odometry as od   # noqa: E402

REST = od.GYRO_TURN_OFFSET


def row(tick, left=0, right=0, turn_dps=0.0, motors_off=0, gyro=None):
    return {"tick": tick, "motors_off": motors_off, "encoder_left": left, "encoder_right": right,
            "gyro_turn": gyro if gyro is not None else REST + turn_dps * od.GYRO_LSB_PER_DPS}


def feed(odo, rows):
    for r in rows:
        odo.update(r)
    return odo.pose


class TestOdometry(unittest.TestCase):
    def test_straight_ahead(self):
        odo = od.Odometry()
        p = feed(odo, [row(t, 10, 10) for t in range(1, 201)])   # 1 s, 10 counts a tick
        self.assertAlmostEqual(p.x_m, 200 * 10 * od.M_PER_COUNT)
        self.assertAlmostEqual(p.y_m, 0.0)
        self.assertAlmostEqual(p.heading_deg, 0.0)
        self.assertAlmostEqual(p.speed_mps, 10 * od.M_PER_COUNT / od.TICK_S)
        self.assertAlmostEqual(odo.travelled_m, p.x_m)

    def test_backwards_counts_as_travelled(self):
        odo = od.Odometry()
        p = feed(odo, [row(t, -10, -10) for t in range(1, 101)])
        self.assertLess(p.x_m, 0)
        self.assertAlmostEqual(odo.travelled_m, -p.x_m)

    def test_turn_on_the_spot_left(self):
        odo = od.Odometry()
        # 90 deg/s for 1 s; wheels turning the robot left: right forward, left back.
        counts = math.radians(90) * od.TRACK_M / 2 / od.M_PER_COUNT / 200   # fractional: exact
        p = feed(odo, [row(t, -counts, counts, 90.0) for t in range(1, 201)])
        self.assertAlmostEqual(p.heading_deg, 90.0, places=6)
        self.assertAlmostEqual(math.hypot(p.x_m, p.y_m), 0.0)
        self.assertAlmostEqual(odo.wheel_heading_deg, 90.0, places=6)
        self.assertAlmostEqual(p.turn_dps, 90.0)

    def test_quarter_circle_to_the_left(self):
        odo = od.Odometry()
        # 0.2 m/s and 45 deg/s for 2 s: a quarter circle of radius 0.2/(pi/4) m.
        counts = 0.2 * od.TICK_S / od.M_PER_COUNT          # fractional counts are fine here
        p = feed(odo, [row(t, counts, counts, 45.0) for t in range(1, 401)])
        r = 0.2 / math.radians(45)
        self.assertAlmostEqual(p.heading_deg, 90.0, places=6)
        self.assertAlmostEqual(p.x_m, r, places=4)
        self.assertAlmostEqual(p.y_m, r, places=4)

    def test_heading_wraps_but_the_total_does_not(self):
        odo = od.Odometry()
        p = feed(odo, [row(t, turn_dps=100.0) for t in range(1, 801)])   # 400 deg left
        self.assertAlmostEqual(p.heading_deg, 40.0, places=6)
        self.assertAlmostEqual(odo.heading_deg, 400.0, places=6)

    def test_skipped_lines_are_bridged(self):
        every = od.Odometry()
        feed(every, [row(t, 10, 10, 30.0) for t in range(1, 201)])
        gappy = od.Odometry()
        feed(gappy, [row(t, 10, 10, 30.0) for t in range(1, 201) if t % 3])
        self.assertGreater(gappy.gaps, 0)
        self.assertAlmostEqual(gappy.pose.x_m, every.pose.x_m, places=3)
        self.assertAlmostEqual(gappy.pose.heading_deg, every.pose.heading_deg, places=6)

    def test_long_gap_or_reboot_is_not_guessed_across(self):
        odo = od.Odometry()
        feed(odo, [row(1, 10, 10), row(2, 10, 10)])
        x = odo.pose.x_m
        odo.update(row(1000, 10, 10))                      # 5 s gap: one tick's worth only
        self.assertAlmostEqual(odo.pose.x_m - x, 10 * od.M_PER_COUNT)
        odo.update(row(5, 10, 10))                         # tick went back: robot rebooted
        self.assertEqual(odo.breaks, 2)
        self.assertAlmostEqual(odo.pose.x_m - x, 20 * od.M_PER_COUNT)

    def test_motors_off_ignores_the_wheels_not_the_gyro(self):
        odo = od.Odometry()
        p = feed(odo, [row(t, 50, 50, 90.0, motors_off=1) for t in range(1, 201)])
        self.assertAlmostEqual(p.x_m, 0.0)
        self.assertAlmostEqual(p.heading_deg, 90.0, places=6)

    def test_gyro_offset_measured_while_still_with_motors_off(self):
        odo = od.Odometry()
        self.assertFalse(odo.calibrated)
        feed(odo, [row(t, gyro=9 if t % 2 else 8, motors_off=1) for t in range(1, od.CALIBRATE_TICKS + 1)])
        self.assertTrue(odo.calibrated)
        self.assertAlmostEqual(odo.gyro_offset, 8.5)
        # Now standing still reads as no turn at all.
        odo.reset()
        feed(odo, [row(t, gyro=8.5) for t in range(1000, 1200)])
        self.assertAlmostEqual(odo.pose.heading_deg, 0.0)

    def test_no_offset_while_balancing_or_moving(self):
        balancing = od.Odometry()
        feed(balancing, [row(t, gyro=9) for t in range(1, 400)])            # motors on
        moving = od.Odometry()
        feed(moving, [row(t, 5, 5, gyro=9, motors_off=1) for t in range(1, 400)])   # pushed along
        interrupted = od.Odometry()
        rows = [row(t, gyro=9, motors_off=1) for t in range(1, 300)]
        rows[150] = row(151, turn_dps=20.0, motors_off=1)                    # turned by hand
        feed(interrupted, rows)
        for odo in (balancing, moving, interrupted):
            self.assertFalse(odo.calibrated)
            self.assertEqual(odo.gyro_offset, REST)

    def test_reset_moves_the_origin_and_keeps_the_offset(self):
        odo = od.Odometry()
        feed(odo, [row(t, gyro=8, motors_off=1) for t in range(1, od.CALIBRATE_TICKS + 1)])
        feed(odo, [row(t, 10, 10, 20.0) for t in range(300, 400)])
        odo.reset(1.0, 2.0, 270.0)
        self.assertEqual(odo.gyro_offset, 8)
        self.assertEqual((odo.pose.x_m, odo.pose.y_m, odo.pose.heading_deg), (1.0, 2.0, -90.0))
        self.assertEqual(odo.travelled_m, 0.0)
        p = feed(odo, [row(t, 10, 10, gyro=8) for t in range(400, 500)])
        self.assertAlmostEqual(p.x_m, 1.0)
        self.assertLess(p.y_m, 2.0)                        # facing -y

    def test_wrap_deg(self):
        for a, want in ((0, 0), (180, 180), (-180, 180), (190, -170), (-190, 170), (720 + 45, 45)):
            self.assertAlmostEqual(od.wrap_deg(a), want)


if __name__ == "__main__":
    unittest.main()
