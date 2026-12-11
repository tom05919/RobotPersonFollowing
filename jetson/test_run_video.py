"""Tests for drawing a recorded run as a video (jetson/run_video.py). Needs OpenCV.

    python3 -m unittest jetson/test_run_video.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2                                                   # noqa: E402
import run_video                                             # noqa: E402
from run_files import RunWriter, frame_path, write_labels   # noqa: E402


class TestRunVideo(unittest.TestCase):
    def test_render_writes_every_frame(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "r"
            w = RunWriter(run, {"frame_size": [64, 48]})
            for f in (1, 2, 3):
                cv2.imwrite(str(frame_path(run, f)), np.full((48, 64, 3), 40 * f, dtype=np.uint8))
                w.frame(f, 0.1 * f, [(5, (4.0, 4.0, 30.0, 40.0), 0.9), (None, (35.0, 5.0, 60.0, 44.0), 0.5)])
                w.lock(f, (4.0, 4.0, 30.0, 40.0) if f != 2 else None)
            w.close()
            write_labels(run, {1: (10.0, 20.0), 3: None})
            self.assertEqual(run_video.render(run), 3)
            video = cv2.VideoCapture(str(run / "video.mp4"))
            frames = 0
            while video.read()[0]:
                frames += 1
            self.assertEqual(frames, 3)


if __name__ == "__main__":
    unittest.main()
