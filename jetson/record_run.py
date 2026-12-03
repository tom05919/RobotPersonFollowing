"""Record a real run for offline checks: camera frames, tracked boxes, telemetry.

Runs on the Jetson, instead of follow_person.py (only one program can hold the
camera):
    ~/carlab/.venv/bin/python ~/carlab/jetson/record_run.py crossing_01 --seconds 30
writes ~/carlab/runs/crossing_01/ (run_files.py says what is in it). It
never drives the robot: hold it, let it balance in place, or drive it over
Bluetooth (tools/drive.py on the Mac) while this records its telemetry over
the USB cable.

Each frame is tracked with the same model, tracker and settings as the follow
app, so the boxes are the ones TargetLock would have seen. --no-yolo saves
frames only (full camera rate); reid_compare.py needs the boxes, so keep YOLO
on for identity clips. Frames are saved as JPEG in a background thread; if the
disk can't keep up, frames are dropped and counted in meta.json.

Copy a run to the Mac to label it (label_run.py):
    rsync -a jetson:carlab/runs/crossing_01 runs/
"""
import argparse
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from run_files import RunWriter, frame_path
from platform_info import platform_info

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
RUNS = HERE.parent / "runs"                # ~/carlab/runs on the Jetson (not in git)
PERSON = 0
CAMERA, WIDTH, HEIGHT = 0, 1280, 720       # as follow_person.py
SAVE_QUEUE = 90                            # frames waiting for the disk (3 s at 30 fps)


def tracked_boxes(result):
    """[(track_id or None, (x1, y1, x2, y2), conf), ...] for the people in one result.
    Boxes the tracker hasn't numbered yet are kept with track_id None."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
    return [(None if i is None else int(i), tuple(float(v) for v in box), float(c))
            for i, box, c in zip(ids, boxes.xyxy.tolist(), boxes.conf.tolist())]


class FrameSaver:
    """Writes JPEGs in a thread so the camera loop keeps its pace."""

    def __init__(self, run, quality):
        import cv2
        self.cv2, self.run, self.params = cv2, run, [cv2.IMWRITE_JPEG_QUALITY, quality]
        self.queue = queue.Queue(maxsize=SAVE_QUEUE)
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, frame, image):
        try:
            self.queue.put_nowait((frame, image))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            frame, image = item
            self.cv2.imwrite(str(frame_path(self.run, frame)), image, self.params)

    def close(self):
        self.queue.put(None)
        self.thread.join()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("name", nargs="?", default=time.strftime("run_%Y%m%d_%H%M%S"),
                   help="run name: the folder under ~/carlab/runs")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long (default: Ctrl-C)")
    p.add_argument("--no-yolo", action="store_true", help="frames only, no boxes")
    p.add_argument("--model", default=str(MODELS / "yolo26n.pt"),
                   help="the follow app's model (a .engine works too)")
    p.add_argument("--tracker", default=str(HERE / "botsort_reid.yaml"))
    p.add_argument("--no-robot", action="store_true", help="don't look for the robot's telemetry")
    p.add_argument("--port", default=None, help="robot serial port (default: find it)")
    p.add_argument("--quality", type=int, default=90, help="JPEG quality")
    p.add_argument("--note", default="", help="what happens in this clip, kept in meta.json")
    p.add_argument("--runs", default=str(RUNS), help="folder that holds the runs")
    args = p.parse_args()

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    from camera import Camera              # OpenCV; imported here so --help works anywhere
    import link

    run = Path(args.runs) / args.name
    model = None
    if not args.no_yolo:
        from ultralytics import YOLO
        model = YOLO(args.model)
    meta = {"name": args.name, "note": args.note, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "frame_size": [WIDTH, HEIGHT], "camera": CAMERA,
            "model": None if args.no_yolo else args.model,
            "tracker": None if args.no_yolo else args.tracker,
            "platform": platform_info()}
    writer = RunWriter(run, meta, telemetry_columns=None if args.no_robot else link.COLUMNS)

    robot = None
    if not args.no_robot:
        try:
            robot = link.RobotLink(port=args.port,
                                   on_row=lambda row: writer.telemetry(time.monotonic(), row))
            print(f"Robot telemetry from {robot.port.port}", flush=True)
        except Exception as e:
            print(f"No robot telemetry ({e}); recording without it", flush=True)

    camera = Camera(CAMERA, WIDTH, HEIGHT)
    saver = FrameSaver(run, args.quality)
    print(f"Recording to {run} (Ctrl-C to stop)", flush=True)
    started = last_print = time.monotonic()
    last_count, frame = 0, 0
    try:
        while args.seconds is None or time.monotonic() - started < args.seconds:
            image, count = camera.latest()
            if image is None or count == last_count:
                time.sleep(0.002)
                continue
            last_count = count
            t = time.monotonic()
            boxes, inference_ms = [], None
            if model is not None:
                result = model.track(image, persist=True, classes=[PERSON], tracker=args.tracker,
                                     device=0, verbose=False)[0]
                boxes, inference_ms = tracked_boxes(result), result.speed["inference"]
            frame += 1
            if saver.put(frame, image):
                writer.frame(frame, t, boxes, inference_ms)
            if t - last_print > 5:
                print(f"{frame} frames, {frame / (t - started):.1f} fps, "
                      f"{len(boxes)} people now, {saver.dropped} dropped", flush=True)
                last_print = t
    except KeyboardInterrupt:
        pass
    finally:
        saver.close()
        if robot is not None:
            robot.close()
        elapsed = time.monotonic() - started
        writer.update_meta(seconds=round(elapsed, 2), frames=writer.frames,
                           dropped_frames=saver.dropped, telemetry_rows=writer.telemetry_rows)
        writer.close()
        print(f"Saved {writer.frames} frames ({writer.frames / max(elapsed, 1e-3):.1f} fps), "
              f"{saver.dropped} dropped, {writer.telemetry_rows} telemetry rows -> {run}",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
