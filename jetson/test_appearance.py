"""Tests for the two looks TargetLock can use (jetson/appearance.py): today's
colour histograms and OSNet-AIN embeddings.

    python3 -m unittest jetson/test_appearance.py

The OSNet tests need torch and models/osnet_ain_x1_0_msmt17.pth, so they run
in ~/.venvs/carlab-sim on the Mac and in ~/carlab/.venv on the Jetson, and
are skipped elsewhere.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import appearance                                                      # noqa: E402
from appearance import Colour, make                                    # noqa: E402
from target_lock import LOOK_FAR, LOOK_MARGIN, LOOK_NEAR, look, similarity   # noqa: E402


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


class TestColour(unittest.TestCase):
    def test_colour_matches_target_lock(self):
        mine = Colour().looks(IMAGE, [A, B])
        np.testing.assert_allclose(mine[0], look(IMAGE, A))
        np.testing.assert_allclose(mine[1], look(IMAGE, B))
        self.assertEqual(Colour.similarity(mine[0], mine[1]), similarity(mine[0], mine[1]))

    def test_colour_thresholds_are_todays(self):
        self.assertEqual(Colour().thresholds, (LOOK_NEAR, LOOK_FAR, LOOK_MARGIN))

    def test_make(self):
        self.assertIsInstance(make("colour"), Colour)
        with self.assertRaises(ValueError):
            make("nope")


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

    def test_no_boxes(self):
        self.assertEqual(self.osnet.looks(IMAGE, []), [])

    def test_missing_weights_says_how_to_get_them(self):
        with self.assertRaises(FileNotFoundError) as caught:
            appearance.OSNet(weights="/nope.pth", device="cpu")
        self.assertIn("osnet_ain_x1_0", str(caught.exception))

    def test_picks_cpu_without_cuda(self):
        import torch
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(appearance.OSNet.pick_device(), "cpu")

    def test_make_osnet(self):
        self.assertIsInstance(make("osnet", device="cpu"), appearance.OSNet)


if __name__ == "__main__":
    unittest.main()
