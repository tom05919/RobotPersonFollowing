"""jetson/step_test.py against the sim: the sign check passes and every step is
within tolerance, so a failure on the robot means the robot differs.

    python3 -m unittest sim/test_step_test.py
"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "jetson"))
import step_test              # noqa: E402
from sim_link import SimLink  # noqa: E402


class FlippedGyroSim(SimLink):
    """A robot whose turn gyro reports the other way round (in its telemetry)."""
    def __init__(self):
        super().__init__()
        tick = self.robot.tick

        def flipped():
            row = tick()
            row["gyro_turn"] = 15 - row["gyro_turn"]                   # mirror about 7.5
            return row
        self.robot.tick = flipped


class TestStepTest(unittest.TestCase):
    def test_sim_passes(self):
        sim = SimLink()
        with contextlib.redirect_stdout(io.StringIO()):
            result = step_test.run(sim, step_test.sim_clock(sim))
        self.assertTrue(result.sign_ok)
        failed = [r for r in result.steps if not r.ok]
        self.assertEqual(failed, [], "\n".join(map(str, failed)))
        self.assertTrue(result.timeout_ok)

    def test_flipped_gyro_aborts_before_closed_loop(self):
        sim = FlippedGyroSim()
        sent = []
        real_drive = sim.drive
        sim.drive = lambda s, t: (sent.append((s, t)), real_drive(s, t))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            result = step_test.run(sim, step_test.sim_clock(sim))
        self.assertFalse(result.sign_ok)
        self.assertEqual(result.steps, [])
        self.assertTrue(all(t == 0 for _, t in sent), "sent a turn command anyway")
        self.assertIn("TURN_GYRO_SIGN", out.getvalue())

    def test_final_stop_sends_no_closed_loop_command(self):
        # The final stop also runs after a failed sign check (or Ctrl-C during it):
        # a $V there would run the turn loop with the wrong sign.
        sent = []

        class Recorder:
            def drive(self, speed, turn):
                sent.append(("drive", speed, turn))

            def stop(self):
                sent.append(("drive", 0.0, 0.0))

            def send_key(self, packet):
                sent.append(("key", packet))

        step_test.stop_robot(Recorder(), wait=lambda seconds: None)
        self.assertTrue(sent)
        self.assertEqual(set(sent), {("key", step_test.KEY_STOP)})


if __name__ == "__main__":
    unittest.main()
