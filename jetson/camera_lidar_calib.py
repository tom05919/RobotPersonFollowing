"""Camera-to-LiDAR calibration: where the camera sits and points, seen from the LiDAR.

The person filter (person.py) matches the camera's direction to a person with
a leg cluster in the scan, so both must be in the same frame. The camera is on
the mast and the LD19 is on its bracket: a few centimetres and maybe a couple
of degrees apart. This fits that, and the camera's field of view (still a
placeholder in geometry.py), from a few readings of one thing both can see.

The plan (stage 1) says a pole at a few spots. A pole is hard for YOLO, so
the tool uses a person standing still instead: YOLO gives the box centre's
column, the LD19 gives their legs. Stand at 6-10 spots, 0.8-3 m away, spread
from the left edge of the picture to the right.

    python3 jetson/camera_lidar_calib.py                 # live: Enter takes a reading, q fits and saves
    python3 jetson/camera_lidar_calib.py --fov 100       # keep the field of view, fit only the pose

It saves ~/carlab/calib/camera_lidar.json, which follow_person.py loads.

The model: the camera sits at (x, y) in the robot frame (forward, left of the
axle centre, as the LiDAR's points are once its mounting angle and offset are
applied) and its optical axis points yaw rad left of straight ahead. A person
at robot-frame point p is seen at image column

    u = W/2 - f * tan(atan2(p_y - y, p_x - x) - yaw)

with f the focal length in pixels (pinhole, as geometry.py). fit() finds
(x, y, yaw, f) by Gauss-Newton, with a weak pull toward the tape-measured
position, because a handful of readings can't pin x and y down by
themselves.
"""
import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE.parent / "calib" / "camera_lidar.json"     # ~/carlab/calib on the Jetson


@dataclass
class CameraLidarCalib:
    cam_x: float = 0.0          # m, camera ahead of the axle centre (robot frame)
    cam_y: float = 0.0          # m, ... left of it
    cam_yaw: float = 0.0        # rad, camera's optical axis left of straight ahead
    hfov_deg: float = 100.0     # horizontal field of view
    width_px: int = 1280
    rms_deg: float = None       # fit residual, for the record
    samples: int = 0

    @property
    def focal_px(self):
        return (self.width_px / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    def camera_bearing(self, cx_px, width_px=None):
        """Image column -> direction from the camera, rad, left of its optical axis."""
        w = width_px or self.width_px
        f = self.focal_px * w / self.width_px
        return math.atan((w / 2 - cx_px) / f)

    def robot_bearing(self, cam_bearing, range_guess=1.5):
        """A direction from the camera (rad, left of its axis) -> the direction
        from the axle centre (rad, robot frame), for something about
        range_guess m away (the box-height distance, or 1.5 m without one).
        The camera sits a few cm from the axle, so the guess matters little."""
        a = self.cam_yaw + cam_bearing
        r = max(range_guess or 1.5, 0.2)
        px = self.cam_x + r * math.cos(a)
        py = self.cam_y + r * math.sin(a)
        return math.atan2(py, px)

    def save(self, path=DEFAULT_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        """The saved calibration, or None if there isn't one."""
        path = Path(path)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def predicted_column(params, points, width_px):
    """Image column of each robot-frame point for params (x, y, yaw, f)."""
    x, y, yaw, f = params
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    a = np.arctan2(p[:, 1] - y, p[:, 0] - x) - yaw
    a = (a + math.pi) % (2 * math.pi) - math.pi
    return width_px / 2 - f * np.tan(a)


def _residuals(params, columns, points, width_px, prior, prior_sigma):
    """Angle residuals (rad) of each reading, then the prior's."""
    x, y, yaw, f = params
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    seen = np.arctan((width_px / 2 - np.asarray(columns, dtype=float)) / f)
    want = np.arctan2(p[:, 1] - y, p[:, 0] - x) - yaw
    r = (want - seen + math.pi) % (2 * math.pi) - math.pi
    pr = [(x - prior[0]) / prior_sigma * 0.02, (y - prior[1]) / prior_sigma * 0.02]
    return np.concatenate((r, pr))


def fit(columns, points, width_px=1280, hfov_deg=None, start=None,
        prior=(0.0, 0.0), prior_sigma=0.05, iterations=50):
    """Fit the camera's pose (and field of view unless hfov_deg is given).

    columns: image column of the box centre for each reading.
    points: robot-frame (x, y) of the same thing from the LiDAR (legs or pole).
    prior: tape-measured camera (x, y); prior_sigma (m) how sure that is.
    Returns a CameraLidarCalib with rms_deg set.
    """
    columns = np.asarray(columns, dtype=float)
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    n_free = 3 if hfov_deg is not None else 4
    if len(columns) < n_free:
        raise ValueError(f"need at least {n_free} readings, got {len(columns)}")
    f0 = (width_px / 2) / math.tan(math.radians(hfov_deg or 100.0) / 2)
    params = np.array(start if start is not None else (prior[0], prior[1], 0.0, f0), dtype=float)
    if hfov_deg is not None:
        params[3] = f0
    free = [0, 1, 2] + ([3] if hfov_deg is None else [])
    steps = np.array([1e-4, 1e-4, 1e-5, 1e-2])
    lam = 1e-3
    for _ in range(iterations):
        r0 = _residuals(params, columns, points, width_px, prior, prior_sigma)
        J = np.zeros((len(r0), len(free)))
        for k, i in enumerate(free):
            d = np.zeros(4)
            d[i] = steps[i]
            J[:, k] = (_residuals(params + d, columns, points, width_px, prior, prior_sigma) - r0) / steps[i]
        A = J.T @ J
        g = J.T @ r0
        delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
        trial = params.copy()
        trial[free] += delta
        if trial[3] <= 1:
            lam *= 10
            continue
        r1 = _residuals(trial, columns, points, width_px, prior, prior_sigma)
        if r1 @ r1 < r0 @ r0:
            params, lam = trial, max(lam / 3, 1e-9)
            if np.max(np.abs(delta)) < 1e-9:
                break
        else:
            lam *= 10
    r = _residuals(params, columns, points, width_px, prior, prior_sigma)[:len(columns)]
    hfov = math.degrees(2 * math.atan((width_px / 2) / params[3]))
    return CameraLidarCalib(cam_x=float(params[0]), cam_y=float(params[1]),
                            cam_yaw=float((params[2] + math.pi) % (2 * math.pi) - math.pi),
                            hfov_deg=float(hfov), width_px=int(width_px),
                            rms_deg=float(math.degrees(math.sqrt(np.mean(r ** 2)))),
                            samples=int(len(columns)))


def person_in_scan(scan, bearing_hint, max_off=math.radians(25)):
    """The leg candidate (legs.LegCandidate) nearest a rough robot-frame bearing, or None."""
    from legs import detect_people
    best = None
    for c in detect_people(scan):
        off = abs((c.bearing - bearing_hint + math.pi) % (2 * math.pi) - math.pi)
        if off <= max_off and (best is None or off < best[0]):
            best = (off, c)
    return None if best is None else best[1]


# ---------------------------------------------------------------- live tool

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_PATH))
    parser.add_argument("--fov", type=float, default=None,
                        help="keep this horizontal field of view (deg) instead of fitting it")
    parser.add_argument("--cam-x", type=float, default=0.0, help="tape-measured camera ahead of the axle, m")
    parser.add_argument("--cam-y", type=float, default=0.0, help="... left of it, m")
    parser.add_argument("--lidar-mount", type=float, default=-90.0,
                        help="where the LD19's arrow points, deg left of straight ahead "
                             "(-90, the arrow points right: seen on the robot, 2026-12-06)")
    parser.add_argument("--model", default=str(HERE.parent / "models" / "yolo26n.pt"))
    a = parser.parse_args(argv)

    from ultralytics import YOLO
    from camera import Camera
    from ld19 import LD19
    import geometry

    model = YOLO(a.model)
    camera = Camera(0, 1280, 720)
    columns, points = [], []
    print("Stand still where the camera and LiDAR both see you, alone in the picture.\n"
          "Enter takes a reading, q then Enter fits and saves. 6-10 spots, left to right, 0.8-3 m.")
    with LD19(mount_angle=math.radians(a.lidar_mount)) as lidar:
        while True:
            if input("> ").strip().lower() == "q":
                break
            frame, _ = camera.latest()
            scan = lidar.latest
            if frame is None or scan is None:
                print("no picture or no scan yet")
                continue
            boxes = model(frame, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
            if len(boxes) != 1:
                print(f"{len(boxes)} people in the picture: need exactly 1")
                continue
            x1, _, x2, _ = boxes[0]
            u = (x1 + x2) / 2
            hint = math.radians(geometry.bearing_deg(u, frame.shape[1], a.fov or geometry.HFOV_DEG))
            c = person_in_scan(scan, hint)
            if c is None:
                print("no legs in the scan near that direction")
                continue
            columns.append(u)
            points.append((c.x, c.y))
            print(f"reading {len(columns)}: column {u:.0f}, legs at {c.x:.2f}, {c.y:.2f} m")
    calib = fit(columns, points, width_px=1280, hfov_deg=a.fov, prior=(a.cam_x, a.cam_y))
    calib.save(a.out)
    print(f"camera at ({calib.cam_x:+.3f}, {calib.cam_y:+.3f}) m, yaw {math.degrees(calib.cam_yaw):+.2f} deg, "
          f"field of view {calib.hfov_deg:.1f} deg; residual {calib.rms_deg:.2f} deg over "
          f"{calib.samples} readings. Saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
