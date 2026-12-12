"""Tests for OSNet looks (jetson/appearance.py).

    python3 -m unittest jetson/test_appearance.py

They need torch and models/osnet_ain_x1_0_msmt17.pth, so they run in
~/.venvs/carlab-sim on the Mac and in ~/carlab/.venv on the Jetson, and are
skipped elsewhere. The CUDA test runs only on the Jetson.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import appearance                                                      # noqa: E402


def _torch_works():
    try:
        import torch                                                   # noqa: F401
        return True
    except Exception:                  # not installed, or (Mac base python) a broken install
        return False


HAVE_OSNET = _torch_works() and appearance.DEFAULT_WEIGHTS.exists()
IMAGE = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
A = (100.0, 100.0, 300.0, 600.0)
B = (700.0, 150.0, 900.0, 700.0)


def _cosines(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.sum(a * b, axis=1)


@unittest.skipUnless(HAVE_OSNET, "needs torch and models/osnet_ain_x1_0_msmt17.pth")
class TestOSNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.osnet = appearance.OSNet(device="cpu")

    def test_embedding_is_unit_length_512(self):
        (f,) = self.osnet.looks(IMAGE, [A])
        self.assertEqual(f.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(f)), 1.0, places=5)

    def test_same_crop_scores_one(self):
        (f,) = self.osnet.looks(IMAGE, [A])
        self.assertAlmostEqual(self.osnet.similarity(f, f), 1.0, places=5)

    def test_tiny_box_gets_no_look(self):
        out = self.osnet.looks(IMAGE, [(10.0, 10.0, 15.0, 200.0), A])
        self.assertIsNone(out[0])
        self.assertIsNotNone(out[1])

    def test_box_partly_outside_is_clipped(self):
        (out,) = self.osnet.looks(IMAGE, [(-50.0, -20.0, 200.0, 800.0)])
        (inside,) = self.osnet.looks(IMAGE, [(0.0, 0.0, 200.0, 720.0)])
        np.testing.assert_allclose(out, inside, atol=1e-4)

    def test_batch_matches_single(self):
        both = self.osnet.looks(IMAGE, [A, B])
        np.testing.assert_allclose(both[0], self.osnet.looks(IMAGE, [A])[0], atol=1e-4)
        np.testing.assert_allclose(both[1], self.osnet.looks(IMAGE, [B])[0], atol=1e-4)

    def test_a_blurred_crop_gets_no_look(self):
        """Motion blur (the robot turning or rocking): no look, so nothing is
        learned or judged from it. Sharp crops still get one."""
        import cv2
        img = IMAGE.copy()
        yy, xx = np.mgrid[0:500, 0:200]
        checks = np.where((yy // 25 + xx // 25) % 2, 200, 50).astype(np.uint8)   # edges, like a photo
        img[100:600, 100:300] = cv2.GaussianBlur(np.dstack([checks] * 3), (0, 0), 6)
        out = self.osnet.looks(img, [A, B])
        self.assertIsNone(out[0])
        self.assertIsNotNone(out[1])

    def test_no_boxes(self):
        self.assertEqual(self.osnet.looks(IMAGE, []), [])

    def test_only_the_8_biggest_get_looks(self):
        boxes = [(100.0 * k, 0.0, 100.0 * k + 20 + 5 * k, 300.0) for k in range(10)]   # wider each time
        out = self.osnet.looks(IMAGE, boxes)
        self.assertEqual([o is None for o in out], [True, True] + [False] * 8)

    def test_folding_batchnorm_changes_nothing(self):
        import torch
        raw = appearance.load_model(appearance.DEFAULT_WEIGHTS)
        folded = appearance.load_model(appearance.DEFAULT_WEIGHTS)
        self.assertGreater(appearance.fold_batchnorm(folded), 60)
        x = torch.randn(3, 3, 256, 128)
        with torch.no_grad():
            cos = _cosines(raw(x).numpy(), folded(x).numpy())
        self.assertGreater(float(cos.min()), 0.9999)

    def test_missing_weights_says_how_to_get_them(self):
        with self.assertRaises(FileNotFoundError) as caught:
            appearance.OSNet(weights="/nope.pth", device="cpu")
        self.assertIn("osnet_ain_x1_0", str(caught.exception))

    def test_picks_cpu_without_cuda(self):
        import torch
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(appearance.OSNet.pick_device(), "cpu")


@unittest.skipUnless(HAVE_OSNET and _torch_works() and __import__("torch").cuda.is_available(),
                     "needs CUDA (the Jetson)")
class TestOSNetCuda(unittest.TestCase):
    def test_fast_path_matches_the_cpu(self):
        """fp16 and CUDA graphs on the GPU give the same looks as fp32 on the CPU."""
        gpu = appearance.OSNet(device="cuda")
        cpu = appearance.OSNet(device="cpu")
        for n in (1, 3, 8):
            boxes = [(50.0 + 140 * k, 40.0, 170.0 + 140 * k, 700.0) for k in range(n)]
            g, c = np.array(gpu.looks(IMAGE, boxes)), np.array(cpu.looks(IMAGE, boxes))
            self.assertGreater(float(_cosines(g, c).min()), 0.999)


if __name__ == "__main__":
    unittest.main()
