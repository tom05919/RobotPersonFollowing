"""A recorded real run on disk: camera frames, the tracker's boxes, telemetry.

Written by record_run.py on the Jetson, read by label_run.py and
reid_compare.py (Mac or Jetson). One folder per run:

    runs/<name>/
      meta.json        what recorded it (model, tracker, versions, camera size, notes)
      frames.csv       frame, t, inference_ms (t: time.monotonic() when the frame was taken)
      frames/000001.jpg ...   the camera picture, as it came (no boxes drawn)
      boxes.csv        frame, track_id, x1, y1, x2, y2, conf (YOLO + BoT-SORT, as the app sees them)
      telemetry.csv    t, then link.COLUMNS: every 5 ms row from the robot, if it was connected
      labels.csv       frame, x, y: who the target is (label_run.py); x empty = not in view
      lock.csv         frame, x1, y1, x2, y2: the box the follow app chose (follow_person.py
                       --record); empty = none. Runs from record_run.py have no choices in it

Every file is plain CSV or JSON so a run can be read without this module.
Scans (LD19) get their own scans.csv here once the LiDAR reader exists.
Pure Python apart from read_frame() (OpenCV).
"""
import csv
import json
import queue
import threading
from pathlib import Path

FRAME_COLUMNS = ["frame", "t", "inference_ms"]
BOX_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2", "conf"]
LABEL_COLUMNS = ["frame", "x", "y"]
LOCK_COLUMNS = ["frame", "x1", "y1", "x2", "y2"]
SAVE_QUEUE = 90                            # frames waiting for the disk (3 s at 30 fps)


def frame_path(run, frame):
    return Path(run) / "frames" / f"{frame:06d}.jpg"


class RunWriter:
    """Writes one run folder. Thread-safe: telemetry rows arrive from the
    robot link's reader thread while the main loop adds frames."""

    def __init__(self, run, meta, telemetry_columns=None):
        self.run = Path(run)
        if self.run.exists() and any(self.run.iterdir()):
            raise FileExistsError(f"{self.run} already holds a run: pick another name")
        (self.run / "frames").mkdir(parents=True, exist_ok=True)
        (self.run / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
        self._lock = threading.Lock()
        self._files = []
        self._frames = self._open("frames.csv", FRAME_COLUMNS)
        self._boxes = self._open("boxes.csv", BOX_COLUMNS)
        self._locks = self._open("lock.csv", LOCK_COLUMNS)
        self.telemetry_columns = list(telemetry_columns or [])
        self._telemetry = (self._open("telemetry.csv", ["t"] + self.telemetry_columns)
                           if telemetry_columns else None)
        self.frames = self.boxes = self.telemetry_rows = 0

    def _open(self, name, header):
        f = open(self.run / name, "w", newline="", buffering=1)
        self._files.append(f)
        w = csv.writer(f)
        w.writerow(header)
        return w

    def frame(self, frame, t, boxes, inference_ms=None):
        """One frame's row and its boxes [(track_id, (x1, y1, x2, y2), conf), ...].
        The picture itself goes to frame_path(run, frame), written by the caller."""
        with self._lock:
            self._frames.writerow([frame, f"{t:.4f}",
                                   "" if inference_ms is None else f"{inference_ms:.1f}"])
            for track_id, box, conf in boxes:
                self._boxes.writerow([frame, "" if track_id is None else track_id,
                                      *(f"{v:.1f}" for v in box),
                                      "" if conf is None else f"{conf:.3f}"])
            self.frames += 1
            self.boxes += len(boxes)

    def lock(self, frame, box):
        """The box the follow app chose in this frame, or None."""
        with self._lock:
            self._locks.writerow([frame] + (["", "", "", ""] if box is None
                                            else [f"{v:.1f}" for v in box]))

    def telemetry(self, t, row):
        """One telemetry row (a dict from link.parse_line) seen at time t."""
        if self._telemetry is None:
            return
        with self._lock:
            self._telemetry.writerow([f"{t:.4f}"] + [row.get(c, "") for c in self.telemetry_columns])
            self.telemetry_rows += 1

    def update_meta(self, **extra):
        path = self.run / "meta.json"
        meta = json.loads(path.read_text())
        meta.update(extra)
        path.write_text(json.dumps(meta, indent=2, default=str) + "\n")

    def close(self):
        with self._lock:
            for f in self._files:
                f.close()
            self._files = []


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _num(text, kind=float):
    return None if text in ("", None) else kind(text)


class Run:
    """A recorded run, read back."""

    def __init__(self, run):
        self.run = Path(run)
        self.meta = json.loads((self.run / "meta.json").read_text())
        self.frames = [(int(r["frame"]), float(r["t"]), _num(r["inference_ms"]))
                       for r in _rows(self.run / "frames.csv")]
        self.boxes = {}                       # frame -> [(track_id, (x1, y1, x2, y2), conf), ...]
        for r in _rows(self.run / "boxes.csv"):
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            self.boxes.setdefault(int(r["frame"]), []).append(
                (_num(r["track_id"], int), box, _num(r["conf"])))
        self.labels = read_labels(self.run)
        self.lock = read_lock(self.run)
        self.size = tuple(self.meta.get("frame_size", (1280, 720)))

    def times(self):
        return {frame: t for frame, t, _ in self.frames}

    def read_frame(self, frame):
        import cv2
        image = cv2.imread(str(frame_path(self.run, frame)))
        if image is None:
            raise FileNotFoundError(frame_path(self.run, frame))
        return image


def read_lock(run):
    """{frame: (x1, y1, x2, y2) or None} from lock.csv; {} if the run has none."""
    path = Path(run) / "lock.csv"
    if not path.exists():
        return {}
    return {int(r["frame"]): (None if r["x1"] == "" else tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
            for r in _rows(path)}


def read_labels(run):
    """{frame: (x, y) or None (target not in view)} from labels.csv; {} if not labelled yet."""
    path = Path(run) / "labels.csv"
    if not path.exists():
        return {}
    return {int(r["frame"]): (None if r["x"] == "" else (float(r["x"]), float(r["y"])))
            for r in _rows(path)}


def write_labels(run, labels):
    """labels {frame: (x, y) or None}, sorted by frame."""
    with open(Path(run) / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LABEL_COLUMNS)
        for frame in sorted(labels):
            p = labels[frame]
            w.writerow([frame, "", ""] if p is None else [frame, f"{p[0]:.1f}", f"{p[1]:.1f}"])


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
