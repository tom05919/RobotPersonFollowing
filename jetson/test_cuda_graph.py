"""Tests for running a network as one CUDA graph (jetson/cuda_graph.py).

    python3 -m unittest jetson/test_cuda_graph.py

They need torch, so they run in ~/.venvs/carlab-sim on the Mac and in
~/carlab/.venv on the Jetson, and are skipped elsewhere. The Mac has no CUDA:
there a stand-in for the graph checks when GraphForward replays and when it
runs the network the ordinary way. The real graph, and YOLO through it, are
checked on the Jetson only.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_graph                                                      # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"


def _torch():
    try:
        import torch
        return torch
    except Exception:                  # not installed, or (Mac base python) a broken install
        return None


torch = _torch()
HAVE_CUDA = torch is not None and torch.cuda.is_available()


class _FakeGraph:
    """Stands in for torch.cuda.CUDAGraph off the Jetson: replay() runs forward
    on the captured input and writes the captured output in place."""

    def __init__(self, forward, x, y):
        self.forward, self.x, self.y = forward, x, y

    def replay(self):
        with torch.no_grad():
            self.y.copy_(self.forward(self.x))


def _fake_capture(forward, example):
    x = torch.zeros_like(example)
    with torch.no_grad():
        y = forward(x)
    return _FakeGraph(forward, x, y), x, y


def _net():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU()).eval()


@unittest.skipUnless(torch is not None, "needs torch")
class TestGraphForward(unittest.TestCase):
    def setUp(self):
        self.net = _net()
        self.reference = _net()
        self.fast = cuda_graph.GraphForward(self.net, half=False, capture=_fake_capture)
        self.net.forward = self.fast

    def _expect(self, x):
        with torch.no_grad():
            return self.reference(x)

    def test_same_shape_replays_with_the_right_answer_each_time(self):
        for seed in range(3):
            x = torch.randn(1, 3, 8, 12, generator=torch.Generator().manual_seed(seed))
            y = self.net(x)
            print(f"  frame {seed}: replays {self.fast.replays}, ordinary calls {self.fast.eager_calls}, "
                  f"largest difference {float((y - self._expect(x)).abs().max()):.2e}")
            torch.testing.assert_close(y, self._expect(x))
        self.assertEqual((self.fast.replays, self.fast.eager_calls), (3, 0))

    def test_another_shape_runs_the_ordinary_way(self):
        self.net(torch.randn(1, 3, 8, 12))
        x = torch.randn(1, 3, 16, 16)
        torch.testing.assert_close(self.net(x), self._expect(x))
        self.assertEqual((self.fast.replays, self.fast.eager_calls), (1, 1))

    def test_an_ordinary_pass_drops_the_graph_and_the_next_plain_call_builds_it_again(self):
        """Forward hooks run in an ordinary pass and not in a replay, so a
        graph older than the last ordinary pass would leave them a frame behind."""
        captures = []

        def counting_capture(forward, example):
            captures.append(tuple(example.shape))
            return _fake_capture(forward, example)

        fast = cuda_graph.GraphForward(self.reference, half=False, capture=counting_capture)
        small, big = torch.randn(1, 3, 8, 12), torch.randn(1, 3, 16, 16)
        fast(small)
        fast(small)
        self.assertEqual((captures, fast.replays, fast.eager_calls), ([(1, 3, 8, 12)], 2, 0))
        odd = torch.randn(1, 3, 4, 4)
        torch.testing.assert_close(fast(odd), self._expect(odd))       # the ordinary way
        self.assertIsNone(fast.graph)
        torch.testing.assert_close(fast(big), self._expect(big))
        torch.testing.assert_close(fast(big), self._expect(big))
        print(f"  captures {captures}, replays {fast.replays}, ordinary calls {fast.eager_calls}")
        self.assertEqual((captures, fast.replays, fast.eager_calls), ([(1, 3, 8, 12), (1, 3, 16, 16)], 4, 1))

    def test_extra_arguments_run_the_ordinary_way(self):
        """Ultralytics passes embed= to read features out of the middle of
        the network: a replayed graph can't do that."""
        calls = []
        net = torch.nn.Identity()
        net.forward = lambda x, embed=None, augment=False: calls.append(embed) or x
        fast = cuda_graph.GraphForward(net, half=False, capture=_fake_capture)
        x = torch.ones(1, 3)
        fast(x, embed=[1, 2])
        self.assertEqual((fast.replays, fast.eager_calls, fast.graph), (0, 1, None))
        fast(x, embed=None, augment=False)             # Ultralytics' defaults: still plain
        self.assertEqual((fast.replays, fast.eager_calls), (1, 1))
        self.assertEqual(calls[0], [1, 2])

    def test_as_float_keeps_the_structure(self):
        half = torch.ones(2, dtype=torch.float16)
        out = cuda_graph.as_float((half, {"boxes": half, "feats": [half, torch.ones(1, dtype=torch.int64)]}))
        self.assertIsInstance(out, tuple)
        self.assertEqual(out[0].dtype, torch.float32)
        self.assertEqual(out[1]["boxes"].dtype, torch.float32)
        self.assertEqual([t.dtype for t in out[1]["feats"]], [torch.float32, torch.int64])

    def test_speed_up_leaves_a_cpu_network_alone(self):
        net = _net()
        before = net.forward
        self.assertIsNone(cuda_graph.speed_up(net))
        self.assertEqual(net.forward, before)
        self.assertEqual(next(net.parameters()).dtype, torch.float32)


@unittest.skipUnless(HAVE_CUDA, "needs CUDA (the Jetson)")
class TestGraphForwardCuda(unittest.TestCase):
    def test_graph_matches_the_ordinary_pass(self):
        net, reference = _net().cuda(), _net().cuda()
        fast = cuda_graph.speed_up(net, half=False)
        for seed in range(3):
            x = torch.randn(1, 3, 64, 96, device="cuda")
            with torch.no_grad():
                torch.testing.assert_close(net(x).clone(), reference(x), atol=1e-5, rtol=1e-4)
        self.assertEqual((fast.replays, fast.eager_calls), (3, 0))

    @unittest.skipUnless((MODELS / "yolo26n.pt").exists(), "needs models/yolo26n.pt")
    def test_yolo_finds_the_same_people_in_fp16_through_the_graph(self):
        """The follow app's detector on a real picture: same boxes with and without."""
        from ultralytics import YOLO
        from bench_yolo import agreement, person_boxes
        bus = MODELS / "bus.jpg"
        import cv2
        image = cv2.imread(str(bus)) if bus.exists() else None
        if image is None:
            self.skipTest("needs models/bus.jpg")
        image = cv2.resize(image, (1280, 720))
        plain, fast = YOLO(str(MODELS / "yolo26n.pt")), YOLO(str(MODELS / "yolo26n.pt"))
        kwargs = dict(classes=[0], device=0, verbose=False)
        ref = person_boxes(plain.predict(image, **kwargs)[0])
        fast.predict(image, **kwargs)                              # builds the predictor
        graph = cuda_graph.speed_up(fast.predictor.model.model)
        got = [person_boxes(fast.predict(image, **kwargs)[0]) for _ in range(3)]
        a = agreement([ref] * 3, got)
        print(f"  YOLO through the graph: {a}, replays {graph.replays}, ordinary calls {graph.eager_calls}")
        self.assertGreater(len(ref), 0)
        self.assertEqual((a["missed"], a["extra"]), (0, 0))
        self.assertGreater(a["mean_iou"], 0.97)
        self.assertEqual(graph.replays, 3)


    @unittest.skipUnless((MODELS / "yolo26n.pt").exists(), "needs models/yolo26n.pt")
    def test_the_trackers_reid_features_are_this_frames_after_a_replay(self):
        """BoT-SORT's ReID reads the Detect head's inputs through a forward
        hook (Ultralytics trackers/track.py). A replay runs no hooks: the
        tensors the hook kept at capture are the graph's own, refilled by each
        replay. Checked against an ordinary model on two pictures, and again
        after an ordinary pass has pointed the hook somewhere else."""
        from ultralytics import YOLO
        import cv2
        bus = cv2.imread(str(MODELS / "bus.jpg")) if (MODELS / "bus.jpg").exists() else None
        if bus is None:
            self.skipTest("needs models/bus.jpg")
        pictures = [cv2.resize(bus, (1280, 720)), cv2.flip(cv2.resize(bus, (1280, 720)), 1)]
        kwargs = dict(persist=True, classes=[0], device=0, verbose=False,
                      tracker=str(Path(__file__).resolve().parent / "botsort_reid.yaml"))
        plain, fast = YOLO(str(MODELS / "yolo26n.pt")), YOLO(str(MODELS / "yolo26n.pt"))

        def feats(model, image):
            model.track(image, **kwargs)
            return torch.cat([f.float().mean((2, 3)) for f in model.predictor._feats], 1)[0].clone()

        ref = [feats(plain, image) for image in pictures]
        feats(fast, pictures[0])                                   # builds the predictor
        graph = cuda_graph.speed_up(fast.predictor.model.model)
        cos = torch.nn.functional.cosine_similarity
        for step, k in enumerate([0, 1, 0, "ordinary", 1, 0]):
            if k == "ordinary":                                    # another shape: hooks re-pointed
                with torch.no_grad():
                    fast.predictor.model.model(torch.zeros(1, 3, 320, 320, device="cuda"))
                continue
            got = feats(fast, pictures[k])
            same, other = float(cos(got, ref[k], 0)), float(cos(got, ref[1 - k], 0))
            print(f"  step {step}: picture {k}, features vs the ordinary model's: same picture {same:.5f}, "
                  f"other picture {other:.5f}; replays {graph.replays}, ordinary calls {graph.eager_calls}")
            self.assertGreater(same, 0.999)
            self.assertLess(other, same)
        self.assertEqual(graph.eager_calls, 1)
        self.assertGreaterEqual(graph.replays, 5)


if __name__ == "__main__":
    unittest.main()
