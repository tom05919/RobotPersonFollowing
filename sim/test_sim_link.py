"""SimLink: the RobotLink interface on top of the MuJoCo robot.

    python3 -m unittest sim/test_sim_link.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_link import SimLink   # noqa: E402


class TestSimLink(unittest.TestCase):
    def test_drives_and_stops(self):
        sim = SimLink()
        sim.advance(1.0)                                   # stand
        x0 = sim.robot.data.qpos[:2].copy()
        for _ in range(30):                                # 0.3 m/s for 3 s, every 0.1 s
            sim.drive(0.3, 0)
            sim.advance(0.1)
        moved = float(((sim.robot.data.qpos[:2] - x0) ** 2).sum() ** 0.5)
        self.assertTrue(0.6 < moved < 1.0, f"moved {moved:.2f} m")
        self.assertEqual(sim.latest["state"], 14)
        self.assertEqual(sim.latest["cmd_speed"], 300)
        sim.advance(0.5)                                   # stop sending: times out
        self.assertEqual(sim.latest["state"], 0)

    def test_key_packet_latches(self):
        sim = SimLink()
        sim.drive(0.2, 0)
        sim.advance(0.1)
        sim.send_key(b"$0,0,0,0,0,0,0,0,0,0#")             # Bluetooth stop
        sim.drive(0.2, 0)
        sim.advance(0.1)
        self.assertTrue(sim.locked_out)
        self.assertEqual(sim.latest["state"], 0)

    def test_rows_counted(self):
        sim = SimLink()
        got = []
        sim.on_row = got.append
        sim.advance(0.5)
        self.assertEqual(sim.rows, 100)
        self.assertEqual(len(got), 100)


if __name__ == "__main__":
    unittest.main()
