"""Mark who the target is in a recorded run, every few frames, for reid_compare.py.

Runs on the Mac (it opens a window):
    python3 jetson/label_run.py runs/crossing_01 [--every 10]

Every 10th frame comes up with the tracker's boxes drawn. Click the person
being followed (anywhere on them: their middle is best), or:
    n      not in view (hidden, or out of the picture)
    space  same as the last label (they haven't moved much... or still hidden)
    b      back one step
    s      save;  q  save and quit;  Esc  quit without saving
The first label is the click the follow app would get, so start where the
target is in plain view. Labels go to <run>/labels.csv (frame, x, y; x empty =
not in view) and are saved every 20 labels too. Opening a labelled run carries
on where it stopped.

At 20 fps, every 10th frame is two labels a second: a 30 s clip is 60 clicks.
"""
import argparse
import sys

from run_files import Run, read_labels, write_labels

WINDOW = "label: click the target (n: not in view, space: same, b: back, q: save+quit)"
GREEN, ORANGE, WHITE, BLACK = (0, 200, 0), (0, 140, 255), (255, 255, 255), (0, 0, 0)
SAVE_EVERY = 20


def steps(frames, every):
    """The frames to label: every `every`-th recorded frame, in order."""
    return [f for i, f in enumerate(frames) if i % every == 0]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", help="the run folder")
    p.add_argument("--every", type=int, default=10, help="label every Nth frame")
    p.add_argument("--scale", type=float, default=0.75, help="window size, share of the frame")
    args = p.parse_args()

    import cv2
    run = Run(args.run)
    todo = steps([f for f, _, _ in run.frames], args.every)
    labels = read_labels(args.run)
    i = next((k for k, f in enumerate(todo) if f not in labels), len(todo) - 1)
    click = {}

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["xy"] = (x / args.scale, y / args.scale)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    unsaved = 0
    while True:
        frame = todo[i]
        image = run.read_frame(frame)
        for track_id, (x1, y1, x2, y2), _ in run.boxes.get(frame, []):
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, 2)
            cv2.putText(image, f"#{track_id}", (int(x1) + 4, int(y1) + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2, cv2.LINE_AA)
        mark = labels.get(frame, "unset")
        if mark not in ("unset", None):
            cv2.drawMarker(image, (int(mark[0]), int(mark[1])), ORANGE, cv2.MARKER_CROSS, 40, 5)
        text = (f"frame {frame}  ({i + 1}/{len(todo)})  "
                + ("not labelled" if mark == "unset" else "NOT IN VIEW" if mark is None else "labelled"))
        for colour, thick in ((BLACK, 4), (WHITE, 2)):
            cv2.putText(image, text, (10, image.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        colour, thick, cv2.LINE_AA)
        shown = cv2.resize(image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW, shown)
        click.clear()
        key = -1
        while key == -1 and "xy" not in click:
            key = cv2.waitKey(30)
        key &= 0xFF
        if "xy" in click:
            labels[frame] = click["xy"]
        elif key == ord("n"):
            labels[frame] = None
        elif key == ord(" "):
            before = [f for f in todo[:i] if f in labels]
            if not before:
                continue
            labels[frame] = labels[before[-1]]
        elif key == ord("b"):
            i = max(i - 1, 0)
            continue
        elif key == ord("s"):
            write_labels(args.run, labels)
            unsaved = 0
            continue
        elif key == ord("q"):
            break
        elif key == 27:
            cv2.destroyAllWindows()
            print("Quit without saving the last changes")
            return
        else:
            continue
        unsaved += 1
        if unsaved >= SAVE_EVERY:
            write_labels(args.run, labels)
            unsaved = 0
        if i == len(todo) - 1:
            print("Last frame labelled")
            break
        i += 1
    write_labels(args.run, labels)
    cv2.destroyAllWindows()
    done = sum(1 for f in todo if f in labels)
    print(f"{done}/{len(todo)} frames labelled -> {args.run}/labels.csv")


if __name__ == "__main__":
    sys.exit(main())
