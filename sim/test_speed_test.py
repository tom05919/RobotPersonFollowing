"""jetson/speed_test.py against the sim: what it reports is what the sim's
robot and firmware really did, and it stops when the robot does.

    python3 -m unittest sim/test_speed_test.py
"""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "jetson"))
import drive_cmd              # noqa: E402
import speed_test             # noqa: E402
from follow import FollowController   # noqa: E402
from sim_link import SimLink  # noqa: E402

HOLD_S = 2.0        # shorter than on the robot: the sim settles in under a second
STAND_TICKS = 400   # 2 s for the sim to stand up before the test, as speed_test.main() gives it


class WatchedSim(SimLink):
    """The sim, keeping what the telemetry does not carry: the firmware's
    integral, where the robot is and how fast, and every command sent."""
    def __init__(self, motors_off_at=None):
        super().__init__()
        self.truth, self.sent = [], []
        tick = self.robot.tick

        def watched():
            row = tick()
            self.truth.append((self.robot.firmware.encoder_integral,
                               float(self.robot.data.qpos[0]), float(self.robot.data.qvel[0])))
            if motors_off_at is not None and len(self.truth) >= STAND_TICKS + motors_off_at:
                row["motors_off"] = 1
            return row
        self.robot.tick = watched
        self.advance(STAND_TICKS * 0.005)

    def drive(self, speed_mps, turn_dps):
        self.sent.append((len(self.truth), speed_mps, turn_dps))
        super().drive(speed_mps, turn_dps)


def run(sim, speeds):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = speed_test.run(sim, speed_test.sim_clock(sim), speeds, hold_s=HOLD_S)
    print(out.getvalue())
    return result, out.getvalue()


class TestSpeedTest(unittest.TestCase):
    def test_reports_what_the_sim_did(self):
        sim = WatchedSim()
        result, _ = run(sim, (0.5,))
        held, = result.runs
        full = [tick for tick, speed, _ in sim.sent if speed == 0.5]
        integral, x, v = zip(*sim.truth)
        window = v[(full[0] + full[-1]) // 2:full[-1]]
        true_speed = sum(window) / len(window)
        true_stop = max(x[full[-1]:]) - x[full[-1]]
        true_integral = max(integral[sim.sent[0][0]:]) / speed_test.INTEGRAL_CLAMP
        print(f"sim truth: {true_speed:.3f} m/s, integral {true_integral:.1%}, stop {true_stop:.3f} m")
        self.assertEqual(held.cmd_mm_s, 500)
        self.assertAlmostEqual(held.speed, true_speed, delta=0.01)
        self.assertAlmostEqual(held.integral, true_integral, delta=0.01)
        self.assertAlmostEqual(held.stop_m, true_stop, delta=0.03)
        self.assertEqual(held.ended, "")
        self.assertAlmostEqual(result.standing_integral,
                               integral[STAND_TICKS + 100] / speed_test.INTEGRAL_CLAMP, delta=0.01)

    def test_commands_ramp_as_the_follow_stack_ramps(self):
        sim = WatchedSim()
        run(sim, (0.5, 0.6))
        speeds = [speed for _, speed, _ in sim.sent]
        steps = [b - a for a, b in zip(speeds, speeds[1:])]
        print(f"{len(speeds)} commands, top {max(speeds)}, steepest up {max(steps):.3f}, down {min(steps):.3f}")
        self.assertEqual(max(speeds), 0.6)
        self.assertLessEqual(max(steps), FollowController.ACCEL * speed_test.SEND_EVERY + 1e-9)
        self.assertGreaterEqual(min(steps), -FollowController.BRAKE * speed_test.SEND_EVERY - 1e-9)
        self.assertTrue(all(turn == 0 for _, _, turn in sim.sent))
        self.assertEqual(speeds[-1], 0.0)

    def test_firmware_with_the_old_limit_fails_the_faster_runs(self):
        with mock.patch.object(drive_cmd, "DRIVE_SPEED_LIMIT", 500):
            result, text = run(WatchedSim(), (0.5, 0.6))
        slow, fast = result.runs
        self.assertEqual((slow.cmd_mm_s, fast.cmd_mm_s), (500, 500))
        self.assertEqual([p for p in slow.problems() if "firmware" in p], [])
        self.assertFalse(fast.ok)
        self.assertIn("firmware", text)

    def test_motors_off_ends_the_test(self):
        # Fell, was picked up, or the battery is low: nothing more is asked of it.
        sim = WatchedSim(motors_off_at=600)             # 3 s in: holding the first speed
        result, text = run(sim, (0.5, 0.6))
        self.assertEqual(len(result.runs), 1)
        self.assertIn("motors off", result.runs[0].ended)
        self.assertFalse(result.runs[0].ok)
        after = [speed for tick, speed, _ in sim.sent if tick > STAND_TICKS + 600 + 20]
        print(f"commands after the motors went off: {after}")
        self.assertEqual([s for s in after if s], [])
        self.assertIn("motors off", text)

    def test_no_telemetry_sends_nothing(self):
        class Silent:
            on_row = None
            sent = []

            def drive(self, speed, turn):
                self.sent.append((speed, turn))

            def advance(self, seconds):
                pass

        result, text = run(Silent(), (0.5,))
        self.assertEqual(result.runs, [])
        self.assertEqual(Silent.sent, [])
        self.assertIn("No telemetry", text)


if __name__ == "__main__":
    unittest.main()
