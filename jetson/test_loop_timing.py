"""Tests for the follow log's timing summary (jetson/loop_timing.py).

    python3 -m unittest jetson/test_loop_timing.py

No robot and no extra packages needed.
"""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_timing                                                     # noqa: E402
from link import STATE_VELOCITY                                        # noqa: E402

COLUMNS = ["t", "frame", "people", "cmd_speed", "cmd_turn", "follow", "robot_state",
           "ms_track", "ms_looks", "ms_scan", "ms_stack", "age_ms"]


def _row(t, frame, follow=0, state=0, speed=0.0, turn=0.0, track=70.0, looks=20.0, scan=0.0,
         stack=1.0, age=130.0):
    return [f"{t:.3f}", frame, 2, speed, turn, follow, state, track, looks, scan, stack, age]


def _write(folder, rows, columns=COLUMNS):
    path = Path(folder) / "follow_test.csv"
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(columns)
        out.writerows(rows)
    return path


def _log(folder):
    """20 frames standing still at 10 Hz, then 10 driving at 5 Hz, one of them 0.4 s late."""
    rows, t = [], 100.0
    for k in range(20):
        t += 0.1
        rows.append(_row(t, k))
    for k in range(20, 30):
        t += 0.4 if k == 25 else 0.2
        rows.append(_row(t, k, follow=1, state=STATE_VELOCITY, speed=0.3, track=80.0 + (k - 20),
                         scan=17.0, stack=45.0 if k % 2 else 5.0, age=140.0))
    return _write(folder, rows)


class TestLoopTiming(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_splits_standing_still_from_driving(self):
        frames = loop_timing.read(_log(self.folder.name))
        phases = loop_timing.phases(frames)
        print("  " + ", ".join(f"{name}: {len(rows)} frames" for name, rows in phases.items()))
        self.assertEqual({name: len(rows) for name, rows in phases.items()},
                         {loop_timing.STILL: 19, loop_timing.DRIVING: 10})

    def test_the_numbers_of_each_phase(self):
        phases = loop_timing.phases(loop_timing.read(_log(self.folder.name)))
        still = loop_timing.summary(phases[loop_timing.STILL])
        driving = loop_timing.summary(phases[loop_timing.DRIVING])
        print(f"  still {still}\n  driving {driving}")
        self.assertAlmostEqual(still["hz"], 10.0, places=1)
        self.assertAlmostEqual(still["period_ms"]["median"], 100.0, places=0)
        self.assertEqual(still["late"], 0)
        self.assertAlmostEqual(still["steps"]["ms_track"]["median"], 70.0)
        self.assertAlmostEqual(driving["hz"], 5.0, places=1)
        self.assertAlmostEqual(driving["period_ms"]["worst"], 400.0, places=0)
        self.assertEqual(driving["late"], 1)                       # the 0.4 s one
        self.assertAlmostEqual(driving["steps"]["ms_track"]["median"], 84.5)
        self.assertAlmostEqual(driving["steps"]["ms_stack"]["mean"], 25.0)
        self.assertAlmostEqual(driving["steps"]["ms_stack"]["p90"], 45.0)
        self.assertEqual(list(driving["steps"]), ["ms_track", "ms_looks", "ms_scan", "ms_stack", "age_ms"])

    def test_last_keeps_only_the_end_of_the_log(self):
        frames = loop_timing.read(_log(self.folder.name), last_s=1.0)
        print(f"  the last 1.0 s: {len(frames)} frames, from frame {frames[0]['frame']:.0f}")
        self.assertEqual([f["frame"] for f in frames], [25.0, 26.0, 27.0, 28.0, 29.0])

    def test_a_log_without_timing_columns_says_so(self):
        """Logs from before 2026-12-11 (d8c8715) have no ms_* columns."""
        columns = [c for c in COLUMNS if not c.startswith("ms_") and c != "age_ms"]
        path = _write(self.folder.name, [[100.0 + 0.1 * k, k, 2, 0, 0, 0, 0] for k in range(5)], columns)
        with self.assertRaises(loop_timing.NoTimings) as raised:
            loop_timing.read(path)
        print(f"  {raised.exception}")

    def test_an_empty_phase_is_left_out_of_the_report(self):
        path = _write(self.folder.name, [_row(100.0 + 0.1 * k, k) for k in range(10)])
        out = io.StringIO()
        with redirect_stdout(out):
            loop_timing.main([str(path)])
        print("  " + out.getvalue().replace("\n", "\n  "))
        self.assertIn(loop_timing.STILL, out.getvalue())
        self.assertNotIn(loop_timing.DRIVING + ":", out.getvalue())
        self.assertIn("ms_track", out.getvalue())


if __name__ == "__main__":
    unittest.main()
