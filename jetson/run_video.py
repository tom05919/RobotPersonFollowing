"""Draw a recorded run (run_files.py's format) as a video, to see what the
follow app chose in each frame.

    python3 jetson/run_video.py runs/follow_20261211_140102_5321 [--out clip.mp4]

Every box the tracker gave is grey, with its track number; the box the app
chose (lock.csv, from follow_person.py --record) is green; a label
(label_run.py), where there is one, is a red dot. The frame number and time
are top left. Writes <run>/video.mp4 by default. Runs on the Mac or the Jetson.
"""
import argparse
import statistics
import sys
from pathlib import Path

import cv2

from run_files import Run

GREY, GREEN, RED, WHITE = (160, 160, 160), (0, 200, 0), (0, 0, 255), (255, 255, 255)


def _box(image, box, colour, thick):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, thick)


def render(run_dir, out_path=None, fps=None):
    """Write the run's video; returns the number of frames written."""
    run = Run(run_dir)
    out = Path(out_path) if out_path else run.run / "video.mp4"
    if fps is None:
        gaps = [b[1] - a[1] for a, b in zip(run.frames, run.frames[1:]) if b[1] > a[1]]
        fps = 1.0 / statistics.median(gaps) if gaps else 10.0
    writer, written = None, 0
    for frame, t, _ in run.frames:
        try:
            image = run.read_frame(frame)
        except FileNotFoundError:          # dropped while recording
            continue
        if writer is None:
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for track_id, box, _ in run.boxes.get(frame, []):
            _box(image, box, GREY, 1)
            if track_id is not None:
                cv2.putText(image, f"#{track_id}", (int(box[0]) + 3, int(box[1]) + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1)
        chosen = run.lock.get(frame)
        if chosen is not None:
            _box(image, chosen, GREEN, 3)
        label = run.labels.get(frame)
        if label is not None:
            cv2.circle(image, (int(label[0]), int(label[1])), 6, RED, -1)
        cv2.putText(image, f"frame {frame}  t {t:.2f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        writer.write(image)
        written += 1
    if writer is not None:
        writer.release()
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", help="a run folder")
    p.add_argument("--out", default=None, help="video path (default: <run>/video.mp4)")
    a = p.parse_args()
    n = render(a.run, a.out)
    print(f"{n} frames -> {a.out or Path(a.run) / 'video.mp4'}")


if __name__ == "__main__":
    sys.exit(main())
