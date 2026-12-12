"""Run a network as one CUDA graph: one launch from the CPU instead of hundreds.

PyTorch starts each layer's GPU work from Python, one small step at a time. On
the Jetson that CPU work, not the GPU's, is most of a small network's time.
Measured 2026-12-12 on recorded frames (25 W mode, CPU at 1.34 GHz, the follow
service running beside it):

    YOLO26n forward, as Ultralytics runs it   33 ms, the same at 640, 480 and
                                              320 px and in fp16 as in fp32
    captured as one CUDA graph, fp32          11 ms
    captured as one CUDA graph, fp16           6 ms, same output

A graph is fixed to one input shape and replays the same steps whatever the
numbers, so it suits a network fed same-sized pictures: the camera's frames
through YOLO (speed_up), a batch of crops through OSNet (appearance.py).
"""

MAX_WARMUP = 3                # passes before capture, so cuDNN has picked its algorithms


def capture(forward, example):
    """forward(x) captured for inputs shaped and typed like example: (graph, x, y).
    To run it: x.copy_(input), graph.replay(), read y. The next replay
    overwrites y, so copy what must outlive it."""
    import torch
    x = torch.zeros_like(example)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        for _ in range(MAX_WARMUP):
            forward(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        y = forward(x)
    return graph, x, y


def as_float(y):
    """y with every fp16 tensor in it as fp32; tuples, lists and dicts keep their shape."""
    import torch
    if torch.is_tensor(y):
        return y.float() if y.dtype == torch.float16 else y
    if isinstance(y, dict):
        return {k: as_float(v) for k, v in y.items()}
    if isinstance(y, (list, tuple)):
        return type(y)(as_float(v) for v in y)
    return y


class GraphForward:
    """A network's forward() replayed from a CUDA graph.

    The graph is built on a plain call, forward(x), for that x's shape. Later
    calls with the same shape replay it. Anything else (another shape, extra
    arguments such as Ultralytics' embed= or augment=) runs the network the
    ordinary way and drops the graph; the next plain call builds a new one.
    half: the network runs in fp16; inputs and outputs stay fp32, as the
    caller expects.

    The output tensors are reused: the next call overwrites them.

    Forward hooks run while the graph is built and not in a replay. What a
    hook kept then (Ultralytics keeps the Detect head's inputs for BoT-SORT's
    ReID) is the graph's own memory, which each replay refills, so it stays
    this frame's. An ordinary pass points the hook at its own tensors instead:
    that is why it drops the graph. A network fed mixed shapes would rebuild
    the graph every time: don't speed that one up.
    """

    def __init__(self, net, half=True, capture=capture):
        import torch
        self.eager = net.forward
        self.dtype = torch.float16 if half else torch.float32
        if half:
            net.half()
        self._capture = capture
        self.shape = self.graph = self.x = self.y = None
        self.replays = self.eager_calls = 0

    def _run(self, x, *args, **kwargs):
        """The network itself: input cast to its precision, output back to fp32."""
        return as_float(self.eager(x.to(self.dtype), *args, **kwargs))

    def __call__(self, x, *args, **kwargs):
        plain = not args and not any(v is not None and v is not False for v in kwargs.values())
        if plain and self.graph is None:
            self.shape = tuple(x.shape)
            self.graph, self.x, self.y = self._capture(self._run, x)
        if plain and tuple(x.shape) == self.shape:
            self.x.copy_(x)
            self.graph.replay()
            self.replays += 1
            return self.y
        self.eager_calls += 1
        self.shape = self.graph = self.x = self.y = None
        return self._run(x, *args, **kwargs)


def speed_up(net, half=True):
    """Make net(x) replay a CUDA graph (GraphForward) from now on. Returns the
    GraphForward, or None, with net untouched, when it isn't on a CUDA device."""
    try:
        on_cuda = next(net.parameters()).is_cuda
    except StopIteration:
        on_cuda = False
    if not on_cuda:
        return None
    net.forward = GraphForward(net, half=half)
    return net.forward
