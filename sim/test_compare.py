"""sim/compare.py must read old (15-column) and new (18-column) logs and replay
Jetson-driven stretches (state 14) with the logged speed/turn commands.

    python3 -m unittest sim/test_compare.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_sim as bs   # noqa: E402
import compare             # noqa: E402
from test_velocity import standing_robot   # noqa: E402


def sim_log(path, columns):
    """A log made by the sim: stand, drive by $V for 2 s, then stand again."""
    robot = standing_robot()
    rows = []
    for i in range(3 * 200):
        if i < 400 and i % 20 == 0:
            robot.firmware.receive(b"$V,300,40#")
        rows.append(robot.tick())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([r[c] for c in columns])
    return rows


class TestCompare(unittest.TestCase):
    def test_replays_velocity_commands(self):
        path = Path(tempfile.mkdtemp()) / "v.csv"
        original = sim_log(path, bs.COLUMNS)
        log = compare.load(path)
        sim = compare.replay(log, 0, len(original) - 1)
        self.assertIn(bs.STATE_CODES["velocity"], set(log["state"]))
        self.assertEqual(list(sim["state"][:400]), list(log["state"][:400]))
        # same model, same commands: the replay turns and drives like the original
        turned_log = sum(log["gyro_turn"][:400]) / 16.4 * 0.005
        turned_sim = sum(sim["gyro_turn"][:400]) / 16.4 * 0.005
        self.assertAlmostEqual(turned_sim, turned_log, delta=5)
        self.assertGreater(turned_sim, 40)

    def test_reads_old_15_column_logs(self):
        path = Path(tempfile.mkdtemp()) / "old.csv"
        robot = standing_robot()
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(bs.COLUMNS[:15])
            for _ in range(300):
                r = robot.tick()
                w.writerow([r[c] for c in bs.COLUMNS[:15]])
        log = compare.load(path)
        self.assertNotIn("cmd_speed", log)
        sim = compare.replay(log, 0, 299)
        self.assertEqual(len(sim["tick"]), 300)


if __name__ == "__main__":
    unittest.main()
