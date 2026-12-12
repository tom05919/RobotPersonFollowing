"""OSNet looks: what TargetLock tells people apart by.

Each box's look is an OSNet-AIN x1.0 embedding: 512 numbers of unit length.
The network was trained to tell people apart across cameras (torchreid model
zoo, MSMT17), so two pictures of one person give nearly the same vector and two
people don't. Likeness is the cosine between two looks.

Weights: DEFAULT_WEIGHTS, not in git. osnet_ain_x1_0 trained on MSMT17 from
https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO (cross-domain table,
"msmt17 -> market1501", 70.1 Rank-1), SHA-256 8a07e8da...d919f. They're loaded
with weights_only=True, so the file can't run code.

Speed on the Jetson (measured 2026-12-11, 5 boxes): 56 ms as trained, because
PyTorch launches 541 small GPU steps one by one and runs them in fp32. Here
BatchNorm is folded into the convolution before it (exact), and on CUDA the
network runs in fp16 and replays one CUDA graph per batch size: 5.2 ms for 1
box, 15.4 for 4, 30.7 for 8. At most the MAX_BOXES biggest boxes get a look.
"""
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "osnet_ain_x1_0_msmt17.pth"
MAX_BOXES = 8                 # boxes per frame that get a look: the biggest ones
MIN_SIDE_PX = 8               # smaller crops get no look
BLUR_MIN = 0.12               # sharpness (Laplacian variance / variance, crop in grey at 128x256) under
                              # which a crop is too blurred for a look. Measured 2026-12-11 on the
                              # robot's recorded sessions: blurred crops 0.02-0.19, sharp ones 0.12-0.51;
                              # 0.12 drops 7 of 10 blurred and none of 14 sharp
WIDTH, HEIGHT = 128, 256      # the network's input, as it was trained
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)    # ImageNet, RGB
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(weights):
    """OSNet-AIN x1.0 with weights, fp32, on the CPU, in eval mode."""
    import torch
    import osnet_ain
    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(
            f"{weights} not found: the app needs OSNet-AIN x1.0 (osnet_ain_x1_0, MSMT17) from the "
            "torchreid model zoo, see docs/superpowers/specs/2026-12-11-osnet-look-design.md")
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
    return model.eval()


def _fold(layer, bn):
    """Fold eval-mode BatchNorm bn into the conv or linear layer before it."""
    import torch
    with torch.no_grad():
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = layer.weight * s.reshape(-1, *([1] * (layer.weight.dim() - 1)))
        b = layer.bias if layer.bias is not None else torch.zeros_like(bn.running_mean)
        layer.weight = torch.nn.Parameter(w)
        layer.bias = torch.nn.Parameter((b - bn.running_mean) * s + bn.bias)


def fold_batchnorm(model):
    """Fold every BatchNorm that directly follows a conv (or the fc layer) into it.
    InstanceNorm can't be folded (it uses each picture's own statistics) and
    stays. Returns how many were folded."""
    from torch import nn
    n = 0
    for m in model.modules():
        if isinstance(getattr(m, "bn", None), nn.BatchNorm2d):
            layer = getattr(m, "conv", None) if hasattr(m, "conv") else getattr(m, "conv2", None)
            if isinstance(layer, nn.Conv2d):
                _fold(layer, m.bn)
                m.bn = nn.Identity()
                n += 1
    fc = getattr(model, "fc", None)
    if isinstance(fc, nn.Sequential) and len(fc) > 1 and isinstance(fc[1], nn.BatchNorm1d):
        _fold(fc[0], fc[1])
        fc[1] = nn.Identity()
        n += 1
    return n


def sharpness(crop):
    """How sharp a BGR crop is: the variance of its Laplacian over the variance
    of its grey levels, so a dark jacket with little texture isn't taken for
    blur. Motion blur scores low."""
    import cv2
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(cv2.Laplacian(g, cv2.CV_64F).var() / max(g.var(), 1e-6))


class OSNet:
    name = "osnet"

    def __init__(self, weights=DEFAULT_WEIGHTS, device=None):
        import torch
        self.torch = torch
        model = load_model(weights)
        fold_batchnorm(model)
        self.device = device or self.pick_device()
        self.cuda = str(self.device).startswith("cuda")
        self.model = model.to(self.device)
        dtype = torch.float16 if self.cuda else torch.float32
        self.mean = torch.tensor(MEAN, dtype=dtype).reshape(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(STD, dtype=dtype).reshape(1, 3, 1, 1).to(self.device)
        self.graphs = {}
        if self.cuda:
            self.model.half()
            for n in range(1, MAX_BOXES + 1):
                self.graphs[n] = self._capture(n)

    @staticmethod
    def pick_device():
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _forward(self, crops):
        """crops: (n, H, W, 3) uint8 BGR tensor on the device -> (n, 512): to RGB,
        0..1, ImageNet mean and std, then the network. On CUDA all of it is in
        the graph, so the CPU only resizes the crops."""
        torch = self.torch
        dtype = torch.float16 if self.cuda else torch.float32
        x = crops.permute(0, 3, 1, 2).flip(1).to(dtype) / 255.0
        return self.model((x - self.mean) / self.std)

    def _capture(self, n):
        """A CUDA graph of one pass for a batch of n: (graph, input, output)."""
        torch = self.torch
        x = torch.zeros(n, HEIGHT, WIDTH, 3, device=self.device, dtype=torch.uint8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):                         # warm up cuDNN before capture
                self._forward(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            y = self._forward(x)
        return graph, x, y

    def _embed(self, crops):
        """(n, H, W, 3) uint8 BGR numpy -> (n, 512) float32 numpy."""
        torch = self.torch
        if not self.cuda:
            with torch.no_grad():
                return self._forward(torch.from_numpy(crops).to(self.device)).numpy()
        graph, x, y = self.graphs[len(crops)]
        x.copy_(torch.from_numpy(crops), non_blocking=False)
        graph.replay()
        return y.float().cpu().numpy()

    def looks(self, image, boxes):
        """[look or None per box]: the MAX_BOXES biggest boxes at least MIN_SIDE_PX
        a side whose crops aren't too blurred (sharpness() at least BLUR_MIN)."""
        import cv2
        h, w = image.shape[:2]
        clipped = []
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            xa, ya, xb, yb = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
            if xb - xa >= MIN_SIDE_PX and yb - ya >= MIN_SIDE_PX:
                clipped.append(((xb - xa) * (yb - ya), k, (xa, ya, xb, yb)))
        clipped = sorted(clipped, reverse=True)[:MAX_BOXES]
        out = [None] * len(boxes)
        if not clipped:
            return out
        crops, kept = [], []
        for item in clipped:
            xa, ya, xb, yb = item[2]
            crop = cv2.resize(image[ya:yb, xa:xb], (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
            if sharpness(crop) >= BLUR_MIN:
                crops.append(crop)
                kept.append(item)
        clipped = kept
        if not crops:
            return out
        feats = self._embed(np.stack(crops))
        feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
        for (_, k, _), f in zip(clipped, feats):
            out[k] = f.astype(np.float32)
        return out

    @staticmethod
    def similarity(a, b):
        """Cosine between two looks; None if either is missing."""
        if a is None or b is None:
            return None
        return float(np.dot(a, b))
