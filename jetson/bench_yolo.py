"""Export YOLO to TensorRT and time it against the PyTorch model on the Jetson.

    # 1. Build the engine (a few minutes; writes models/yolo26n.engine next to the .pt):
    ~/carlab/.venv/bin/python ~/carlab/jetson/bench_yolo.py export
    # 2. Time both on a recorded run's frames (or --camera, or --images DIR):
    ~/carlab/.venv/bin/python ~/carlab/jetson/bench_yolo.py bench --run ~/carlab/runs/crossing_01

export: FP16 engine at 640, the size the app runs. If it fails (TensorRT
10.x vs 11.x on JetPack 7.2 is untried), the error and versions go to
models/export_<time>.json: that is the "ruled out" record. Pass --onnx-only to
stop at the ONNX step and see whether that much works.

bench: for each model (yolo26n.pt+graph is the .pt run as one fp16 CUDA graph,
cuda_graph.py: what the follow app does), the same frames through
  predict  YOLO alone: Ultralytics' own pre / inference / post times
  track    model.track() with each tracker config, wall time per frame: what
           the follow app's loop pays (it calls track() once per frame)
and, for each model after the first, how its person boxes agree with the
first's (FP16 can move or drop low-confidence boxes).

A catch for the follow app: BoT-SORT's "model: auto" ReID (botsort_reid.yaml)
takes features from inside a PyTorch detector. A .engine has no inside to
read, so Ultralytics 8.4.218 quietly loads yolo26n-cls.pt as a second network
for every box instead. bench times track() with and without ReID so the cost
shows, and says which ReID each model got.

Results print as a table and go to logs/bench_<time>.json.
"""
import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

from platform_info import platform_info

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
LOGS = HERE.parent / "logs"
PERSON = 0
IMGSZ = 640
MATCH_IOU = 0.5
TRACKERS = [str(HERE / "botsort_reid.yaml"), "botsort.yaml"]   # the app's; Ultralytics' own, no ReID


# --- pure helpers (tested) ------------------------------------------------------

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match_boxes(ref, other, threshold=MATCH_IOU):
    """Greedy one-to-one matching by IoU. Returns (matched IoUs, unmatched in ref, unmatched in other)."""
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(ref) for j, b in enumerate(other)),
                   reverse=True)
    used_i, used_j, ious = set(), set(), []
    for v, i, j in pairs:
        if v < threshold:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        ious.append(v)
    return ious, len(ref) - len(used_i), len(other) - len(used_j)


def agreement(ref_frames, other_frames):
    """Box agreement over frames: lists of boxes per frame, same order."""
    ious, missed, extra, total = [], 0, 0, 0
    for ref, other in zip(ref_frames, other_frames):
        m, a, b = match_boxes(ref, other)
        ious += m
        missed += a
        extra += b
        total += len(ref)
    return {"ref_boxes": total, "matched": len(ious), "missed": missed, "extra": extra,
            "mean_iou": statistics.mean(ious) if ious else None}


def stats_ms(values):
    """Mean, median and 95th percentile of a list of times in ms."""
    if not values:
        return {"mean": None, "p50": None, "p95": None, "n": 0}
    s = sorted(values)
    return {"mean": statistics.mean(s), "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], "n": len(s)}


def reid_source(model_path, tracker_yaml_text):
    """Which ReID BoT-SORT gets with this model and tracker config (Ultralytics 8.4.218 rule)."""
    import re
    if not re.search(r"^\s*with_reid:\s*True", tracker_yaml_text, re.M):
        return "none"
    m = re.search(r"^\s*model:\s*(\S+)", tracker_yaml_text, re.M)
    reid_model = m.group(1) if m else "auto"
    if reid_model != "auto":
        return reid_model
    return "detector features" if str(model_path).endswith(".pt") else "yolo26n-cls.pt (second network)"


# --- frames -------------------------------------------------------------------

def load_frames(args):
    import cv2
    if args.run:
        from run_files import Run
        run = Run(args.run)
        frames = [f for f, _, _ in run.frames]
        step = max(1, len(frames) // args.frames)
        return [run.read_frame(f) for f in frames[::step][:args.frames]], f"run {args.run}"
    if args.images:
        paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        images = [cv2.imread(str(p)) for p in paths]
        images = [im for im in images if im is not None]
        if not images:
            sys.exit(f"No pictures in {args.images}")
        return [images[k % len(images)] for k in range(args.frames)], f"images {args.images}"
    from camera import Camera
    from record_run import CAMERA, WIDTH, HEIGHT
    camera = Camera(CAMERA, WIDTH, HEIGHT)
    frames, last = [], 0
    while len(frames) < args.frames:
        frame, count = camera.latest()
        if frame is not None and count != last:
            frames.append(frame.copy())
            last = count
        time.sleep(0.002)
    return frames, "camera (frames grabbed first, then timed)"


# --- commands -------------------------------------------------------------------

def export(args):
    from ultralytics import YOLO
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": args.model, "platform": platform_info(),
              "format": "onnx" if args.onnx_only else "engine", "half": not args.fp32, "imgsz": IMGSZ}
    t0 = time.monotonic()
    try:
        out = YOLO(args.model).export(format=record["format"], half=not args.fp32, imgsz=IMGSZ,
                                      device=args.device, workspace=args.workspace)
        record.update(ok=True, output=str(out))
    except Exception as e:
        record.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
    record["seconds"] = round(time.monotonic() - t0, 1)
    MODELS.mkdir(exist_ok=True)
    path = MODELS / time.strftime("export_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(("Exported " + record["output"]) if record["ok"] else f"Export FAILED: {record['error']}")
    print(f"Record: {path}")
    return 0 if record["ok"] else 1


def person_boxes(result):
    b = result.boxes
    return [] if b is None else [tuple(v) for v in b.xyxy.tolist()]


GRAPH = "+graph"                # a model named yolo26n.pt+graph: the .pt run as one fp16 CUDA graph


def bench_model(name, frames, args):
    from ultralytics import YOLO
    import cuda_graph
    out = {"model": str(name)}
    graph = str(name).endswith(GRAPH)
    path = str(name).removesuffix(GRAPH)
    model = YOLO(str(path), task="detect")
    for k, frame in enumerate(frames[:args.warmup]):
        model.predict(frame, classes=[PERSON], device=args.device, imgsz=IMGSZ, verbose=False)
        if graph and k == 0 and cuda_graph.speed_up(model.predictor.model.model) is None:
            raise RuntimeError("no CUDA here: a CUDA graph needs the Jetson's GPU")
    pre, inf, post, wall, boxes = [], [], [], [], []
    for frame in frames:
        t0 = time.perf_counter()
        r = model.predict(frame, classes=[PERSON], device=args.device, imgsz=IMGSZ, verbose=False)[0]
        wall.append(1000 * (time.perf_counter() - t0))
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])
        boxes.append(person_boxes(r))
    out["predict"] = {"preprocess": stats_ms(pre), "inference": stats_ms(inf),
                      "postprocess": stats_ms(post), "wall": stats_ms(wall)}
    out["track"] = {}
    for tracker in args.trackers:
        model = YOLO(str(path), task="detect")            # a fresh tracker each time
        try:
            from ultralytics.utils.checks import check_yaml
            yaml_text = Path(check_yaml(tracker)).read_text()
        except Exception:
            yaml_text = ""
        times = []
        try:
            for k, frame in enumerate(frames[:args.warmup] + frames):
                t0 = time.perf_counter()
                model.track(frame, persist=True, classes=[PERSON], tracker=tracker, device=args.device,
                            imgsz=IMGSZ, verbose=False)
                if graph and k == 0:
                    cuda_graph.speed_up(model.predictor.model.model)
                if k >= args.warmup:
                    times.append(1000 * (time.perf_counter() - t0))
            ms = stats_ms(times)
            out["track"][Path(tracker).name] = {"wall": ms, "fps": 1000 / ms["mean"],
                                                "reid": reid_source(path, yaml_text)}
        except Exception as e:
            out["track"][Path(tracker).name] = {"error": f"{type(e).__name__}: {e}",
                                                "reid": reid_source(path, yaml_text)}
    return out, boxes


def fmt(v, digits=1):
    return "-" if v is None else f"{v:.{digits}f}"


def bench(args):
    frames, source = load_frames(args)
    models = args.models or [str(p) for p in (MODELS / "yolo26n.pt", MODELS / "yolo26n.engine") if p.exists()]
    if not args.models and (MODELS / "yolo26n.pt").exists():
        models.insert(1, str(MODELS / "yolo26n.pt") + GRAPH)
    if not models:
        sys.exit("No models: pass --models, or put yolo26n.pt (and yolo26n.engine) in ~/carlab/models")
    results, all_boxes = [], []
    for m in models:
        print(f"Timing {m} on {len(frames)} frames ...", flush=True)
        try:
            r, boxes = bench_model(m, frames, args)
        except Exception as e:
            r, boxes = {"model": m, "error": f"{type(e).__name__}: {e}"}, None
            print(f"  FAILED: {r['error']}", flush=True)
        if boxes is not None and all_boxes and all_boxes[0] is not None:
            r["agreement_with_first"] = agreement(all_boxes[0], boxes)
        results.append(r)
        all_boxes.append(boxes)

    lines = ["| Model | Inference p50 / p95 ms | predict() wall ms | " +
             " | ".join(f"track {Path(t).name}: fps (ReID)" for t in args.trackers) + " | Boxes vs first |",
             "|---|---|---|" + "---|" * len(args.trackers) + "---|"]
    for r in results:
        if "error" in r:
            lines.append(f"| {Path(r['model']).name} | failed: {r['error']} |")
            continue
        p = r["predict"]
        cells = []
        for t in args.trackers:
            tr = r["track"][Path(t).name]
            cells.append(f"failed ({tr['reid']})" if "error" in tr else f"{tr['fps']:.1f} ({tr['reid']})")
        ag = r.get("agreement_with_first")
        ag_text = "-" if not ag else (f"{ag['matched']}/{ag['ref_boxes']} matched, IoU {fmt(ag['mean_iou'], 2)}, "
                                      f"{ag['extra']} extra")
        lines.append(f"| {Path(r['model']).name} | {fmt(p['inference']['p50'])} / {fmt(p['inference']['p95'])} "
                     f"| {fmt(p['wall']['mean'])} | " + " | ".join(cells) + f" | {ag_text} |")
    table = "\n".join(lines)
    print("\n" + table)
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source, "frames": len(frames),
              "frame_size": list(frames[0].shape[1::-1]), "platform": platform_info(), "results": results,
              "table": table}
    LOGS.mkdir(exist_ok=True)
    path = LOGS / time.strftime("bench_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"\nSaved {path}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="build the TensorRT engine")
    e.add_argument("--model", default=str(MODELS / "yolo26n.pt"))
    e.add_argument("--fp32", action="store_true", help="FP32 engine instead of FP16")
    e.add_argument("--onnx-only", action="store_true", help="stop at ONNX (does that much work?)")
    e.add_argument("--workspace", type=float, default=None, help="TensorRT workspace, GiB")
    e.add_argument("--device", default="0")
    b = sub.add_parser("bench", help="time the models")
    src = b.add_mutually_exclusive_group()
    src.add_argument("--run", help="a recorded run folder (record_run.py): its frames")
    src.add_argument("--images", help="a folder of pictures")
    b.add_argument("--models", nargs="+",
                   help="default: models/yolo26n.pt, the same as one CUDA graph (yolo26n.pt+graph, "
                        "cuda_graph.py) and models/yolo26n.engine")
    b.add_argument("--trackers", nargs="+", default=TRACKERS)
    b.add_argument("--frames", type=int, default=300)
    b.add_argument("--warmup", type=int, default=20)
    b.add_argument("--device", default="0", help="0 = the Jetson's GPU; cpu to try on a laptop")
    args = p.parse_args()
    return export(args) if args.command == "export" else bench(args)


if __name__ == "__main__":
    sys.exit(main())
