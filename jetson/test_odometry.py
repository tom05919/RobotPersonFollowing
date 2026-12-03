"""Odometry from hand-made telemetry rows.

    python3 -m unittest jetson/test_odometry.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odometry as od                 # noqa: E402
from odometry import Odometry         # noqa: E402

REST = 7.5


def row(tick, left=0, right=0, gyro=REST, angle_x100=0, cmd_speed=0, cmd_turn=0,
        state=None, motors_off=0):
    if state is None:
        state = 14 if cmd_speed or cmd_turn else 0
    return {"tick": tick, "state": state, "motors_off": motors_off,
            "encoder_left": left, "encoder_right": right, "gyro_turn": gyro,
            "angle_x100": angle_x100, "cmd_speed": cmd_speed, "cmd_turn": cmd_turn}


def gyro_for(dps, rest=REST):
    return rest + dps * od.GYRO_LSB_PER_DPS


class TestOdometry(unittest.TestCase):
    def test_straight(self):
        odo = Odometry(gyro_rest=REST)
        for tick in range(1, 401):                    # 2 s at 10 counts per tick each wheel
            odo.update(row(tick, 10, 10, cmd_speed=300))
        want = 400 * 10 * od.M_PER_COUNT
        self.assertAlmostEqual(odo.x, want, places=6)
        self.assertAlmostEqual(odo.y, 0.0, places=9)
        self.assertAlmostEqual(odo.pose.v, 10 * od.M_PER_COUNT / od.TICK, places=3)
        self.assertAlmostEqual(odo.pose.t, 400 * od.TICK)

    def test_spin_uses_the_gyro(self):
        odo = Odometry(gyro_rest=REST)
        for tick in range(1, 201):                    # 90 deg/s for 1 s, wheels scrubbing oddly
            odo.update(row(tick, -3, 9, gyro=gyro_for(90), cmd_turn=90))
        self.assertAlmostEqual(math.degrees(odo.heading), 90.0, places=6)
        self.assertAlmostEqual(odo.pose.omega, math.radians(90), places=4)
        self.assertNotAlmostEqual(math.degrees(odo.wheel_heading), 90.0, places=0)

    def test_arc_lands_on_the_circle(self):
        # 0.2 m/s with 45 deg/s for 2 s: a quarter circle of radius 0.2 / (pi/4).
        odo = Odometry(gyro_rest=REST)
        counts = 0.2 * od.TICK / od.M_PER_COUNT
        for tick in range(1, 401):
            odo.update(row(tick, counts, counts, gyro=gyro_for(45), cmd_speed=200))
        r = 0.2 / math.radians(45)
        self.assertAlmostEqual(odo.x, r, places=6)
        self.assertAlmostEqual(odo.y, r, places=6)
        self.assertAlmostEqual(math.degrees(odo.heading), 90.0, places=6)

    def test_heading_wraps(self):
        odo = Odometry(gyro_rest=REST, heading=math.radians(170))
        for tick in range(1, 101):
            odo.update(row(tick, gyro=gyro_for(40)))      # +20 deg
        self.assertAlmostEqual(math.degrees(odo.heading), -170.0, places=6)

    def test_measures_the_gyro_at_rest(self):
        odo = Odometry()
        for tick in range(1, od.CALIBRATE_ROWS + 1):
            # standing and rocking: wheels move together, the gyro reads 9 at rest
            odo.update(row(tick, 4 * (-1) ** tick, 4 * (-1) ** tick, gyro=9))
        self.assertTrue(odo.gyro_rest_measured)
        self.assertAlmostEqual(odo.gyro_rest, 9.0)
        self.assertAlmostEqual(odo.heading, 0.0, places=9)   # the drift while measuring is taken back
        for tick in range(od.CALIBRATE_ROWS + 1, od.CALIBRATE_ROWS + 1001):
            odo.update(row(tick, gyro=9))
        self.assertAlmostEqual(odo.heading, 0.0, places=9)

    def test_not_measured_under_a_jetson_command(self):
        # drive(0, 0): the firmware's turn loop pins the reading at its own 7.5,
        # so averaging it would hide the true rest value.
        odo = Odometry()
        for tick in range(1, od.CALIBRATE_ROWS + 1):
            odo.update(row(tick, gyro=7.5, state=14))
        self.assertFalse(odo.gyro_rest_measured)

    def test_measured_with_motors_off(self):
        odo = Odometry()
        for tick in range(1, od.CALIBRATE_ROWS + 1):
            odo.update(row(tick, gyro=6, motors_off=1))
        self.assertTrue(odo.gyro_rest_measured)
        self.assertAlmostEqual(odo.gyro_rest, 6.0)

    def test_freewheeling_wheels_ignored(self):
        odo = Odometry(gyro_rest=REST)
        for tick in range(1, 101):                         # picked up, wheels spinning, turned
            odo.update(row(tick, 30, 30, gyro=gyro_for(45), motors_off=1))
        self.assertEqual((odo.x, odo.y), (0.0, 0.0))
        self.assertAlmostEqual(math.degrees(odo.heading), 22.5, places=6)

    def test_moving_at_once_keeps_the_default(self):
        odo = Odometry()
        odo.update(row(1, 10, 10, cmd_speed=300))
        self.assertTrue(odo.calibrated)
        self.assertFalse(odo.gyro_rest_measured)
        self.assertEqual(odo.gyro_rest, od.GYRO_REST_DEFAULT)

    def test_short_still_spell_is_enough(self):
        odo = Odometry()
        for tick in range(1, od.CALIBRATE_MIN_ROWS + 1):
            odo.update(row(tick, gyro=8))
        odo.update(row(od.CALIBRATE_MIN_ROWS + 1, 0, 0, gyro=gyro_for(30, 8), cmd_turn=30))
        self.assertTrue(odo.gyro_rest_measured)
        self.assertAlmostEqual(odo.gyro_rest, 8.0)

    def test_skipped_lines_are_filled_in(self):
        odo = Odometry(gyro_rest=REST)
        odo.update(row(1, 10, 10))
        odo.update(row(5, 10, 10, gyro=gyro_for(20)))     # ticks 2-4 never arrived
        self.assertEqual(odo.skipped_ticks, 3)
        self.assertAlmostEqual(odo.distance, 5 * 10 * od.M_PER_COUNT, places=9)
        self.assertAlmostEqual(math.degrees(odo.heading), 20 * 4 * od.TICK, places=9)

    def test_reboot_and_long_gap_not_integrated(self):
        odo = Odometry(gyro_rest=REST)
        odo.update(row(1000, 10, 10))
        d = odo.distance
        odo.update(row(3, 10, 10))                        # tick went back: robot rebooted
        odo.update(row(3 + int(1.0 / od.TICK), 10, 10))   # a whole second missing
        self.assertEqual(odo.breaks, 2)
        self.assertAlmostEqual(odo.distance, d)

    def test_lean_on_a_still_wheel_is_no_distance(self):
        # The body tips forward 5 deg about a wheel that stays put: the encoder
        # counts the wheel turning back relative to the body.
        odo = Odometry(gyro_rest=REST)
        steps = 50
        dpitch = math.radians(5) / steps
        counts = -dpitch * od.WHEEL_RADIUS / od.M_PER_COUNT
        odo.update(row(0))
        for tick in range(1, steps + 1):
            odo.update(row(tick, counts, counts, angle_x100=round(500 * tick / steps)))
        self.assertAlmostEqual(odo.x, 0.0, places=4)
        no_tilt = Odometry(gyro_rest=REST, use_tilt=False)
        for tick in range(0, steps + 1):
            no_tilt.update(row(tick, counts if tick else 0, counts if tick else 0))
        self.assertLess(no_tilt.x, -0.002)
        self.assertAlmostEqual(odo.pose.pitch, math.radians(5), places=6)

    def test_pose_at_interpolates(self):
        odo = Odometry(gyro_rest=REST)
        self.assertIsNone(odo.pose_at(0.0))
        for tick in range(1, 101):
            odo.update(row(tick, 10, 10, gyro=gyro_for(90)), t=100.0 + tick * od.TICK)
        a, b = odo.history[40], odo.history[41]
        mid = odo.pose_at((a.t + b.t) / 2)
        self.assertAlmostEqual(mid.x, (a.x + b.x) / 2)
        self.assertAlmostEqual(mid.heading, (a.heading + b.heading) / 2)
        self.assertEqual(odo.pose_at(0.0), odo.history[0])      # before: the oldest
        self.assertEqual(odo.pose_at(1e9), odo.pose)           # after: the newest

    def test_pose_at_across_the_wrap(self):
        odo = Odometry(gyro_rest=REST, heading=math.radians(179))
        odo.update(row(1), t=0.0)
        odo.update(row(2, gyro=gyro_for(400)), t=1.0)          # +2 deg -> -179
        # halfway is 180 deg, not 0 (the long way round)
        self.assertAlmostEqual(abs(math.degrees(odo.pose_at(0.5).heading)), 180.0, places=6)

    def test_reset_keeps_calibration(self):
        odo = Odometry(gyro_rest=8.25)
        odo.update(row(1, 10, 10))
        odo.reset(1.0, 2.0, math.pi / 2)
        self.assertEqual((odo.x, odo.y), (1.0, 2.0))
        self.assertEqual(odo.gyro_rest, 8.25)
        odo.update(row(2, 10, 10))
        self.assertAlmostEqual(odo.x, 1.0)
        self.assertAlmostEqual(odo.y, 2.0 + 10 * od.M_PER_COUNT)

    def test_on_row_callable(self):
        odo = Odometry(gyro_rest=REST)
        odo(row(1, 10, 10))
        self.assertGreater(odo.x, 0)


if __name__ == "__main__":
    unittest.main()
