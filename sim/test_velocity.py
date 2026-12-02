"""Sim checks for the Jetson's speed/turn command, from the design's "Done means"
(docs/superpowers/specs/2026-11-25-jetson-drive-interface-design.md). Slow
(about a minute): each case simulates the robot for several seconds.

    python3 -m unittest sim/test_velocity.py
"""
import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs   # noqa: E402

TICKS_PER_S = 200
SEND_EVERY = 20            # one $V packet per 0.1 s, the slowest the Jetson may send

# `python3 sim/balance_sim.py --check` with the turn gyro's offset (GYRO_TURN_OFFSET)
# set to 0: the Jetson command must not change the key commands. Re-recorded
# 2026-12-01 for the retuned balance gains, dead zone and D-term gyro filter
# (app_mode.c, app_motor.c, pid_control.c).
KEY_TABLE_BEFORE = """\
Starts leaning 5 deg forward, then follows this script:

command     secs  max tilt      speed   turned    moved
stop         3.0     5.6 deg   0.03 m/s      0 deg   0.07 m
forward      3.0     3.1 deg   0.47 m/s      0 deg   1.09 m
stop         3.0     7.8 deg  -0.00 m/s      0 deg   0.30 m
right        0.5     2.3 deg   0.03 m/s    -27 deg   0.01 m
stop         2.0     3.0 deg   0.00 m/s     -4 deg   0.05 m
back         2.0     8.2 deg  -0.50 m/s     -0 deg   0.61 m
stop         3.0     3.5 deg   0.01 m/s      0 deg   0.31 m
spin left    1.0     3.6 deg   0.13 m/s    317 deg   0.03 m
stop         2.0     5.4 deg  -0.12 m/s     32 deg   0.06 m

Balanced the whole time.
"""


def standing_robot():
    robot = bs.Robot()
    robot.reset()
    for _ in range(2 * TICKS_PER_S):          # settle 2 s
        robot.tick()
    return robot


def forward_speed(robot):
    return robot.data.qvel[0:2] @ robot.orientation()[0:2, 0]


def drive(robot, speed_mm_s, turn_dps, seconds, send=True):
    """Run `seconds`, sending the command every 0.1 s if `send`. Returns per-tick
    (time, yaw rate deg/s, forward speed m/s, heading deg, max tilt so far)."""
    out, max_tilt = [], 0.0
    for i in range(round(seconds * TICKS_PER_S)):
        if send and i % SEND_EVERY == 0:
            robot.firmware.receive(f"$V,{speed_mm_s},{turn_dps}#".encode())
        robot.tick()
        max_tilt = max(max_tilt, abs(robot.pitch_deg()))
        out.append((i / TICKS_PER_S, math.degrees(robot.data.qvel[5]), forward_speed(robot),
                    robot.heading_deg(), max_tilt))
    return out


def mean(rows, col, start, end):
    vals = [r[col] for r in rows if start <= r[0] < end]
    return sum(vals) / len(vals)


class TestVelocity(unittest.TestCase):
    def test_turn_rate_steps(self):
        for target in (10, 30, 60, 120, -60):
            with self.subTest(target=target):
                rows = drive(standing_robot(), 0, target, 1.5)
                rate = mean(rows, 1, 1.0, 1.5)
                self.assertLess(abs(rate - target), 0.10 * abs(target),
                                f"asked {target} deg/s, got {rate:.1f} after 1 s")
                self.assertLess(rows[-1][4], 30, "fell over")

    def test_speed_steps(self):
        for target in (100, 200, 300, 500, -300):
            with self.subTest(target=target):
                rows = drive(standing_robot(), target, 0, 2.5)
                speed = mean(rows, 2, 2.0, 2.5) * 1000
                self.assertLess(abs(speed - target), 0.10 * abs(target),
                                f"asked {target} mm/s, got {speed:.0f} after 2 s")
                self.assertLess(rows[-1][4], 30, "fell over")

    def test_holds_heading(self):
        robot = standing_robot()
        start = robot.heading_deg()
        rows = drive(robot, 300, 0, 5.0)
        drift = (rows[-1][3] - start + 180) % 360 - 180
        self.assertLess(abs(drift), 5, f"heading moved {drift:.1f} deg in 5 s")

    def test_timeout_stops(self):
        robot = standing_robot()
        drive(robot, 300, 30, 2.0)
        self.assertEqual(robot.firmware.state, "velocity")
        rows = drive(robot, 0, 0, 4.0, send=False)          # the Jetson goes quiet
        # last packet went out at 1.9 s; 0.3 s later the targets are 0
        self.assertEqual(robot.firmware.state, "stop")
        self.assertEqual(robot.firmware.drive.cmd_speed(), 0)
        # Stopped travelling within 2 s. (Yahboom's speed loop then rocks the robot
        # back and forth at about 0.1 m/s, as it does after a key stop.)
        for start, end in ((1.0, 2.0), (2.0, 4.0)):
            speed = mean(rows, 2, start, end)
            self.assertLess(abs(speed), 0.05, f"travelling at {speed:.2f} m/s, {start}-{end} s")
        self.assertLess(abs(mean(rows, 1, 1.0, 2.0)), 5, "still turning")

    def test_key_commands_unchanged(self):
        saved = bs.GYRO_TURN_OFFSET
        bs.GYRO_TURN_OFFSET = 0
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bs.check()
        finally:
            bs.GYRO_TURN_OFFSET = saved
        self.assertEqual(out.getvalue(), KEY_TABLE_BEFORE)

    def test_key_handled_late_does_not_strand_the_stream(self):
        # A key packet's interrupt part runs at once, but Protocol() sets its state
        # later from the main loop. If a $V stream starts in between, Protocol()'s
        # late "stop" must not leave the robot ignoring the stream.
        fw = bs.Firmware()
        standing = (bs.MID_ANGLE, 0, bs.GYRO_TURN_OFFSET, 0, 0)
        key = b"$0,0,0,0,0,0,0,0,0,0#"
        fw.drive.on_packet(key, True)                # interrupt part only
        for _ in range(10):                          # 50 ms, main loop still busy
            fw.update(*standing)
        for tick in range(200):                      # 1 s of $V,300,0 every 50 ms
            if tick % 10 == 0:
                fw.receive(b"$V,300,0#")
            fw.update(*standing)
            if tick == 0:
                fw.state = bs.parse_packet(key)      # Protocol() runs the key now
        self.assertEqual(fw.state, "velocity")


if __name__ == "__main__":
    unittest.main()
