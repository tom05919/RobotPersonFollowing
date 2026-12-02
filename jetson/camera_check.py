"""Measure the camera's horizontal field of view for jetson/geometry.py (HFOV_DEG).

Two ways, both with a tape measure; do both and compare:

  Wall edges (the whole picture, distortion included):
    stand the robot square to a wall, lens D metres from it; `snap` a picture;
    tape a mark where each picture edge meets the wall; W = the marks' distance.
        python3 jetson/camera_check.py hfov-wall --width W --distance D

  Two marks (the middle of the picture, where the follow target usually is):
    two marks S metres apart on the wall, D metres from the lens, roughly
    either side of the centre line; `snap`, then read the two marks' pixel
    columns off the saved picture (the scale along its top helps).
        python3 jetson/camera_check.py hfov-marks --columns X1 X2 --separation S --distance D

The lens is a wide angle one with barrel distortion, so the two can differ by
a few degrees: the wall-edge one is the wider. The follow app's geometry is a
pinhole model; use the two-marks number for it (bearings and distances are
read near the middle) and note both.

Camera height (CAM_HEIGHT_M): floor to the middle of the lens, robot balancing
on its own, tape measure. Pitch: the follow page's "aim seen" (README).

On the Jetson, `snap` saves a 1280x720 picture with a centre cross and a pixel
scale: python3 jetson/camera_check.py snap [path.jpg]
"""
import argparse
import math
import sys
import time

WIDTH, HEIGHT = 1280, 720


def hfov_from_wall(width_m, distance_m):
    """The angle the picture's full width covers: W across at D."""
    return math.degrees(2 * math.atan(width_m / (2 * distance_m)))


def hfov_from_marks(x1_px, x2_px, separation_m, distance_m, frame_w=WIDTH):
    """Pinhole field of view from two marks S apart at D, seen at columns x1, x2.
    With the wall square to the camera, a mark at offset u along the wall
    lands at column cx + f u / D, wherever it is, so f = D (x2 - x1) / S."""
    lo, hi = sorted((x1_px, x2_px))
    if hi - lo < 1:
        raise ValueError("the marks need to be apart in the picture")
    f = distance_m * (hi - lo) / separation_m
    return math.degrees(2 * math.atan(frame_w / (2 * f)))


def snap(path):
    import cv2
    from camera import Camera
    camera = Camera(0, WIDTH, HEIGHT)
    time.sleep(1.0)                              # let exposure settle
    frame, _ = camera.latest()
    if frame is None:
        sys.exit("No picture from the camera")
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 0, 255), 1)
    cv2.line(frame, (0, h // 2), (w, h // 2), (0, 0, 255), 1)
    for x in range(0, w, 40):
        tall = 30 if x % 160 == 0 else 12
        cv2.line(frame, (x, 0), (x, tall), (0, 255, 255), 2)
        if x % 160 == 0:
            cv2.putText(frame, str(x), (x + 3, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(path, frame)
    print(f"Saved {path} ({w}x{h})")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("snap", help="save a picture with a centre cross and pixel scale")
    s.add_argument("path", nargs="?", default=time.strftime("camera_%Y%m%d_%H%M%S.jpg"))
    wall = sub.add_parser("hfov-wall", help="field of view from the picture edges on a wall")
    wall.add_argument("--width", type=float, required=True, help="metres between the edge marks")
    wall.add_argument("--distance", type=float, required=True, help="lens to wall, metres")
    marks = sub.add_parser("hfov-marks", help="field of view from two marks seen in a snap")
    marks.add_argument("--columns", type=float, nargs=2, required=True, metavar=("X1", "X2"))
    marks.add_argument("--separation", type=float, required=True, help="metres between the marks")
    marks.add_argument("--distance", type=float, required=True, help="lens to wall, metres")
    marks.add_argument("--frame-width", type=int, default=WIDTH)
    args = p.parse_args()
    if args.command == "snap":
        snap(args.path)
    elif args.command == "hfov-wall":
        print(f"HFOV {hfov_from_wall(args.width, args.distance):.1f} deg (whole picture)")
    else:
        v = hfov_from_marks(*args.columns, args.separation, args.distance, args.frame_width)
        print(f"HFOV {v:.1f} deg (pinhole, from the marks): use for geometry.HFOV_DEG / --hfov")


if __name__ == "__main__":
    sys.exit(main())
