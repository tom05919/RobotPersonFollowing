"""Tests for the W9 perception-check tools: run files, the colour/OSNet replay,
the YOLO benchmark's box matching and the field-of-view maths. No camera,
OpenCV, torch or Ultralytics needed."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bench_yolo
import camera_check
import reid_compare
import target_lock
from run_files import Run, RunWriter, read_labels, write_labels


def hist(k, n=28):
    """A look that is all colour bin k."""
    h = np.full(n, 0.01)
    h[k] = 1.0
    return h / h.sum()


def crossing_run(folder, swap=True):
    """Two people cross: A (clicked, look bin 3) goes left to right, B (bin 20)
    right to left. When they meet the tracker swaps their numbers if swap."""
    w = RunWriter(folder, {"frame_size": [1280, 720]})
    labels, looks = {}, {}
    for f in range(1, 61):
        t = f / 20
        ax = 200 + 15 * f
        bx = 1100 - 15 * f
        a, b = (ax, 200, ax + 150, 650), (bx, 200, bx + 150, 650)
        ids = (1, 2) if not swap or f < 30 else (2, 1)
        w.frame(f, t, [(ids[0], a, 0.9), (ids[1], b, 0.9)], inference_ms=30.0)
        looks[f] = [hist(3), hist(20)]
        if f % 5 == 1:
            labels[f] = (ax + 75, 400)
    w.close()
    write_labels(folder, labels)
    return looks


class RunFilesTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "r"
            w = RunWriter(run, {"note": "x", "frame_size": [640, 480]}, telemetry_columns=["tick", "angle_x100"])
            w.frame(1, 0.5, [(7, (1, 2, 3, 4), 0.8), (None, (5, 6, 7, 8), None)], 12.3)
            w.frame(2, 0.55, [])
            w.telemetry(0.51, {"tick": 10, "angle_x100": -120})
            w.update_meta(frames=2)
            w.close()
            write_labels(run, {2: None, 1: (2.0, 3.0)})
            r = Run(run)
            self.assertEqual(r.frames, [(1, 0.5, 12.3), (2, 0.55, None)])
            self.assertEqual(r.boxes[1], [(7, (1.0, 2.0, 3.0, 4.0), 0.8), (None, (5.0, 6.0, 7.0, 8.0), None)])
            self.assertEqual(r.labels, {1: (2.0, 3.0), 2: None})
            self.assertEqual(r.size, (640, 480))
            self.assertEqual(r.meta["frames"], 2)
            self.assertIn("-120", (run / "telemetry.csv").read_text())

    def test_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            RunWriter(Path(d) / "r", {}).close()
            with self.assertRaises(FileExistsError):
                RunWriter(Path(d) / "r", {})

    def test_no_labels_yet(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(read_labels(d), {})

    def test_lock_round_trip(self):
        """lock.csv: the box the follow app chose each frame (None: none)."""
        with tempfile.TemporaryDirectory() as d:
            w = RunWriter(Path(d) / "r", {})
            w.lock(1, (1, 2, 3, 4))
            w.lock(2, None)
            w.close()
            self.assertEqual(Run(Path(d) / "r").lock, {1: (1.0, 2.0, 3.0, 4.0), 2: None})

    def test_run_without_lock_csv(self):
        """Runs from record_run.py before lock.csv existed still read."""
        with tempfile.TemporaryDirectory() as d:
            RunWriter(Path(d) / "r", {}).close()
            (Path(d) / "r" / "lock.csv").unlink(missing_ok=True)
            self.assertEqual(Run(Path(d) / "r").lock, {})


class ReidCompareTest(unittest.TestCase):
    def test_outcomes(self):
        box = (0, 0, 10, 10)
        self.assertEqual(reid_compare.outcome(box, (5, 5)), reid_compare.RIGHT)
        self.assertEqual(reid_compare.outcome(box, (50, 5)), reid_compare.WRONG)
        self.assertEqual(reid_compare.outcome(None, (5, 5)), reid_compare.LOST)
        self.assertEqual(reid_compare.outcome(None, None), reid_compare.CLEAR)
        self.assertEqual(reid_compare.outcome(box, None), reid_compare.WRONG_HIDDEN)

    def test_summary_counts_switches(self):
        s = reid_compare.summarise(["right", "right", "wrong", "right", "lost", "clear"])
        self.assertEqual(s["switches"], 1)
        self.assertEqual(s["right"], 3)
        self.assertAlmostEqual(s["right_pct"], 60.0)

    def test_lock_survives_a_swap_the_tracker_does_not(self):
        with tempfile.TemporaryDirectory() as d:
            looks = crossing_run(Path(d) / "r")
            run = Run(Path(d) / "r")
            lock = reid_compare.summarise(reid_compare.replay_lock(run, looks, reid_compare.Colour()))
            tracker = reid_compare.summarise(reid_compare.replay_tracker(run))
            self.assertEqual(lock["wrong"] + lock["wrong_hidden"], 0)
            self.assertGreater(tracker["wrong"], 0)
            self.assertEqual(tracker["switches"], 1)

    def test_replay_leaves_module_constants_alone(self):
        """The replay hands the method to TargetLock; target_lock's own constants stay."""
        before = (target_lock.similarity, target_lock.LOOK_NEAR, target_lock.LOOK_FAR)

        class Stub:                                  # appearance.py's shape, no thresholds tuple
            name, near, far, margin = "stub", 0.1, 0.2, 0.3
            similarity = staticmethod(target_lock.similarity)
        with tempfile.TemporaryDirectory() as d:
            looks = crossing_run(Path(d) / "r")
            outcomes = reid_compare.replay_lock(Run(Path(d) / "r"), looks, Stub())
        self.assertTrue(outcomes)
        self.assertEqual((target_lock.similarity, target_lock.LOOK_NEAR, target_lock.LOOK_FAR), before)

    def test_ranking(self):
        with tempfile.TemporaryDirectory() as d:
            looks = crossing_run(Path(d) / "r")
            first, tested, same, other = reid_compare.ranking(Run(Path(d) / "r"), looks, reid_compare.Colour())
            self.assertEqual(first, tested)
            self.assertGreater(tested, 5)
            self.assertGreater(min(same), max(other))

    def test_matched_thresholds_accept_the_same_share(self):
        rng = np.random.default_rng(0)
        colour_same = list(rng.uniform(0.4, 1.0, 500))
        osnet_same = list(rng.uniform(0.6, 0.9, 500))
        near, far, margin = reid_compare.matched_thresholds(colour_same, [0.3] * 10, osnet_same, [0.4] * 10)
        share = lambda v, t: sum(x >= t for x in v) / len(v)
        self.assertAlmostEqual(share(osnet_same, near), share(colour_same, target_lock.LOOK_NEAR), delta=0.02)
        self.assertAlmostEqual(share(osnet_same, far), share(colour_same, target_lock.LOOK_FAR), delta=0.02)
        self.assertGreater(margin, 0)

    def test_cosine(self):
        a = np.array([1.0, 0.0])
        self.assertEqual(reid_compare.OSNet.similarity(a, a), 1.0)
        self.assertIsNone(reid_compare.OSNet.similarity(a, None))


class BenchYoloTest(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(bench_yolo.iou((0, 0, 2, 2), (0, 0, 2, 2)), 1.0)
        self.assertAlmostEqual(bench_yolo.iou((0, 0, 2, 2), (1, 0, 3, 2)), 1 / 3)
        self.assertEqual(bench_yolo.iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)

    def test_matching(self):
        ref = [(0, 0, 10, 10), (20, 0, 30, 10)]
        other = [(1, 0, 11, 10), (50, 50, 60, 60)]
        ious, missed, extra = bench_yolo.match_boxes(ref, other)
        self.assertEqual((len(ious), missed, extra), (1, 1, 1))
        ag = bench_yolo.agreement([ref, ref], [other, ref])
        self.assertEqual((ag["ref_boxes"], ag["matched"], ag["missed"], ag["extra"]), (4, 3, 1, 1))

    def test_stats(self):
        s = bench_yolo.stats_ms(list(range(1, 101)))
        self.assertEqual((s["p50"], s["p95"], s["n"]), (51, 95, 100))
        self.assertIsNone(bench_yolo.stats_ms([])["mean"])

    def test_reid_source(self):
        app = (Path(bench_yolo.HERE) / "botsort_reid.yaml").read_text()
        self.assertEqual(bench_yolo.reid_source("m.pt", app), "detector features")
        self.assertIn("second network", bench_yolo.reid_source("m.engine", app))
        self.assertEqual(bench_yolo.reid_source("m.engine", "with_reid: False\nmodel: auto\n"), "none")


class CameraCheckTest(unittest.TestCase):
    def test_wall(self):
        self.assertAlmostEqual(camera_check.hfov_from_wall(2.0, 1.0), 90.0)

    def test_marks_match_a_pinhole(self):
        hfov, w, d = 100.0, 1280, 1.5
        f = (w / 2) / math.tan(math.radians(hfov) / 2)
        cols = [w / 2 + f * u / d for u in (-0.2, 0.5)]          # off-centre marks 0.7 m apart
        self.assertAlmostEqual(camera_check.hfov_from_marks(*cols, 0.7, d, w), hfov, places=6)


if __name__ == "__main__":
    unittest.main()
