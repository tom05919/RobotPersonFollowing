"""The looks TargetLock can tell people apart by, behind one interface.

    Colour   a colour histogram of each box's middle (target_lock.look()) and
             the Bhattacharyya likeness: what the app used until 2026-12-11.
    OSNet    an OSNet-AIN x1.0 embedding of each box (512 numbers, unit
             length) and the cosine likeness. The network was trained to tell
             people apart across cameras (torchreid model zoo, MSMT17).

Each has looks(image, boxes) -> [look or None per box], similarity(a, b)
-> float or None, and the three thresholds TargetLock uses: near (a box where
they just were), far (a box anywhere) and margin (that much more like them
than anyone else). Colour and cosine scores sit on different scales, so each
look carries its own.

OSNet needs torch and the weights file (DEFAULT_WEIGHTS, not in git). The
weights: osnet_ain_x1_0 trained on MSMT17 from the torchreid model zoo,
https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO (cross-domain table,
"msmt17 -> market1501", 70.1 Rank-1), SHA-256 8a07e8da...d919f. They are
loaded with weights_only=True, so the file can't run code.
"""
from pathlib import Path

import numpy as np

import target_lock

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "osnet_ain_x1_0_msmt17.pth"


class Colour:
    name = "colour"
    near, far, margin = target_lock.LOOK_NEAR, target_lock.LOOK_FAR, target_lock.LOOK_MARGIN

    @property
    def thresholds(self):
        return self.near, self.far, self.margin

    def looks(self, image, boxes):
        return [target_lock.look(image, box) for box in boxes]

    @staticmethod
    def similarity(a, b):
        return target_lock.similarity(a, b)


class OSNet:
    name = "osnet"
    # Fitted 2026-12-11: reid_compare.py's matched acceptance on the realistic sim's
    # crossing, bystander and lookalike runs, seed 0 (logs/reid_sim.md). Colour's
    # thresholds let through nearly all of the target's own boxes there, so these sit
    # at the bottom of OSNet's own scores, inside other people's (up to ~0.46). The
    # sim check failed with them (crossing seed 2), so OSNet is not the default.
    near, far, margin = 0.43, 0.43, 0.27
    MIN_SIDE_PX = 8                        # smaller crops get no look, as look() does
    WIDTH, HEIGHT = 128, 256               # the network's input, as it was trained
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)    # ImageNet, RGB
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, weights=DEFAULT_WEIGHTS, device=None, half=False):
        import torch
        import osnet_ain
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} not found: the OSNet look needs OSNet-AIN x1.0 (osnet_ain_x1_0, MSMT17) "
                "from the torchreid model zoo, see docs/superpowers/specs/2026-12-11-osnet-look-design.md")
        self.torch = torch
        self.device = device or self.pick_device()
        self.half = half
        try:
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        except UnicodeDecodeError:         # checkpoints pickled by Python 2
            ckpt = torch.load(weights, map_location="cpu", weights_only=True, encoding="latin1")
        state = {k.removeprefix("module."): v for k, v in ckpt.get("state_dict", ckpt).items()}
        model = osnet_ain.osnet_ain_x1_0(num_classes=1, pretrained=False)
        missing, unexpected = model.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("classifier.")}, strict=False)
        bad = [k for k in missing if not k.startswith("classifier.")] + list(unexpected)
        if bad:
            raise RuntimeError(f"{weights}: not OSNet-AIN x1.0 weights ({bad[:3]} ...)")
        model = model.to(self.device).eval()
        self.model = model.half() if half else model

    @staticmethod
    def pick_device():
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def thresholds(self):
        return self.near, self.far, self.margin

    def looks(self, image, boxes):
        import cv2
        h, w = image.shape[:2]
        crops, keep = [], []
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            xa, ya, xb, yb = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
            if xb - xa < self.MIN_SIDE_PX or yb - ya < self.MIN_SIDE_PX:
                continue
            crop = cv2.resize(image[ya:yb, xa:xb], (self.WIDTH, self.HEIGHT), interpolation=cv2.INTER_LINEAR)
            crops.append((crop[:, :, ::-1].astype(np.float32) / 255.0 - self.MEAN) / self.STD)
            keep.append(k)
        out = [None] * len(boxes)
        if not crops:
            return out
        torch = self.torch
        batch = torch.from_numpy(np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2)))
        batch = batch.to(self.device)
        with torch.no_grad():
            feats = self.model(batch.half() if self.half else batch).float().cpu().numpy()
        feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
        for k, f in zip(keep, feats):
            out[k] = f
        return out

    @staticmethod
    def similarity(a, b):
        if a is None or b is None:
            return None
        return float(np.dot(a, b))


def make(name, **kwargs):
    """The look called name: "colour" or "osnet" (kwargs go to OSNet)."""
    if name == "colour":
        return Colour()
    if name == "osnet":
        return OSNet(**kwargs)
    raise ValueError(f"unknown look {name!r}: colour or osnet")
