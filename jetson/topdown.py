"""Top-down view of what the robot knows: scan, map, person, goal (W11).

The follow page shows the camera; this adds the bird's-eye picture the plan
asks for instead of RViz: the LiDAR scan, the occupancy grid, the person
estimate with its uncertainty and trail, other people, the A* route and the
chosen goal, all in the odometry frame (metres, radians, left-positive).

It reads the shared types in world.py (Pose2D, Scan, PersonEstimate, Grid,
Goal) by their field names only, so it imports nothing from them, and any
input may be None or missing. Nothing here touches the camera, the serial
port or threads beyond one lock, so it runs the same in the sim, in tests and
on the Jetson.

Wiring it into the follow app (W12 owns follow_person.py):

    feed = topdown.Feed(record_to=LOGS / "topdown.jsonl")      # record optional
    ... once per cycle:
    feed.publish(topdown.snapshot(pose=pose, scan=scan, grid=grid,
                                  person=estimate, goal=goal, route=waypoints,
                                  people=others, status="following"))
    ... first thing in Handler.do_GET:
    served = topdown.serve(url.path, url.query, feed)
    if served:
        self._send(*served)

follow_page.html then shows the panel by itself (it stays hidden while
/topdown.js or /world don't answer). /topdown is the same view on a page of
its own. To look at a recorded run, or a made-up one before the sim has
LiDAR, use topdown_replay.py.

/world answers one JSON snapshot:
    t        seconds
    robot    {x, y, heading, v, omega, pitch} or null
    scan     [x0, y0, x1, y1, ...] scan end points in the odometry frame, or null
    grid     {rev, origin: [x, y], res, w, h, cells: base64} or null; cells are
             w*h bytes, row by row from origin (row = y, column = x),
             0 unknown, 1 free, 2 occupied. Left out when ?grid=<rev> is
             already the newest, so the 40,000 cells go only when they change.
    person   {x, y, vx, vy, seen, hidden_by, ellipse: [a, b, angle] (2 sigma),
              trail: [x0, y0, ...]} or null
    people   [[x, y], ...] other tracked people (moving obstacles)
    route    [x0, y0, x1, y1, ...] A* waypoints, or null
    goal     {kind, x, y, face} or null
    status   free text shown under the view
"""
import base64
import json
import math
import tempfile
import threading
import time
import zlib
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np

HERE = Path(__file__).resolve().parent
JS = HERE / "topdown.js"
PAGE = HERE / "topdown_page.html"

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
OCCUPIED_LOG_ODDS = 0.85    # without occupied()/free() on the grid: above this is occupied
FREE_LOG_ODDS = -0.85       # ... and below this is free (world.Grid's own thresholds)
SIGMAS = 2.0                # the person's ellipse: 2 sigma, about 86 % of where they may be
DIGITS = 3                  # mm is plenty for a picture


def _r(v):
    return round(float(v), DIGITS)


def _flat(points):
    """[(x, y), ...] or an (n, 2) array -> [x0, y0, x1, y1, ...], rounded."""
    a = np.asarray(points, dtype=float).reshape(-1, 2)
    a = a[np.all(np.isfinite(a), axis=1)]
    return [_r(v) for v in a.ravel()]


def _get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def robot_view(pose):
    if pose is None:
        return None
    return {k: (None if _get(pose, k) is None else _r(_get(pose, k)))
            for k in ("x", "y", "heading", "v", "omega", "pitch")}


def scan_points(scan, pose):
    """Scan end points in the odometry frame, as a flat list.

    Scan angles are robot-relative (left-positive, after the LD19's sign
    flip). Every point is placed with the one pose given; deskewing each point
    by its own timestamp is the driver's job (W1), not the picture's.
    Points with no return (0, inf or NaN range) are left out.
    """
    if scan is None or pose is None:
        return None
    angles = np.asarray(_get(scan, "angles", ()), dtype=float)
    ranges = np.asarray(_get(scan, "ranges", ()), dtype=float)
    keep = np.isfinite(ranges) & np.isfinite(angles) & (ranges > 0)
    a = angles[keep] + float(_get(pose, "heading"))
    r = ranges[keep]
    pts = np.column_stack((_get(pose, "x") + r * np.cos(a), _get(pose, "y") + r * np.sin(a)))
    return _flat(pts)


def grid_cells(grid):
    """The grid as an (h, w) uint8 array of UNKNOWN / FREE / OCCUPIED.

    Uses the grid's own occupied() and free() when it has them, so the
    picture agrees with what the planner sees; otherwise thresholds log_odds.
    """
    occ = _get(grid, "occupied")
    free = _get(grid, "free")
    if callable(occ) and callable(free):
        occupied, free = np.asarray(occ(), bool), np.asarray(free(), bool)
    else:
        lo = np.asarray(_get(grid, "log_odds"), dtype=float)
        occupied, free = lo > OCCUPIED_LOG_ODDS, lo < FREE_LOG_ODDS
    cells = np.zeros(occupied.shape, np.uint8)
    cells[free] = FREE
    cells[occupied] = OCCUPIED
    return cells


def grid_view(grid):
    if grid is None:
        return None
    cells = grid_cells(grid)
    if cells.ndim != 2:
        raise ValueError(f"grid must be 2-D, got shape {cells.shape}")
    raw = np.ascontiguousarray(cells).tobytes()
    origin = _get(grid, "origin")
    return {
        "rev": format(zlib.crc32(raw) ^ (cells.shape[1] << 16) ^ cells.shape[0], "08x"),
        "origin": [_r(origin[0]), _r(origin[1])],
        "res": float(_get(grid, "res")),
        "w": int(cells.shape[1]),
        "h": int(cells.shape[0]),
        "cells": base64.b64encode(raw).decode("ascii"),
    }


def ellipse(cov, sigmas=SIGMAS):
    """The position part of a covariance as [semi-major, semi-minor, angle].

    Axes are `sigmas` standard deviations; the angle (rad, left-positive from
    x) is the major axis' direction.
    """
    c = np.asarray(cov, dtype=float)[:2, :2]
    c = (c + c.T) / 2
    vals, vecs = np.linalg.eigh(c)                      # ascending
    vals = np.clip(vals, 0.0, None)
    major = vecs[:, 1]
    angle = math.atan2(major[1], major[0])
    if angle <= -math.pi / 2:                           # an axis, not a direction: keep it in (-90, 90]
        angle += math.pi
    elif angle > math.pi / 2:
        angle -= math.pi
    return [_r(sigmas * math.sqrt(vals[1])), _r(sigmas * math.sqrt(vals[0])), _r(angle)]


def _trail_xy(item):
    """A trail or route point: (x, y), (t, x, y), or anything with .x and .y."""
    if isinstance(item, (tuple, list, np.ndarray)):
        seq = list(item)
        return (seq[1], seq[2]) if len(seq) == 3 else (seq[0], seq[1])
    return _get(item, "x"), _get(item, "y")


def person_view(person):
    if person is None:
        return None
    mean = np.asarray(_get(person, "mean"), dtype=float).ravel()
    cov = _get(person, "cov")
    trail = _get(person, "trail") or ()
    return {
        "x": _r(mean[0]), "y": _r(mean[1]),
        "vx": _r(mean[2]) if mean.size > 2 else 0.0,
        "vy": _r(mean[3]) if mean.size > 3 else 0.0,
        "seen": bool(_get(person, "seen", False)),
        "hidden_by": _get(person, "hidden_by"),
        "ellipse": None if cov is None else ellipse(cov),
        "trail": _flat([_trail_xy(p) for p in trail]) if len(trail) else [],
    }


def goal_view(goal):
    if goal is None:
        return None
    face = _get(goal, "face")
    return {"kind": str(_get(goal, "kind")), "x": _r(_get(goal, "x")), "y": _r(_get(goal, "y")),
            "face": None if face is None else _r(face)}


def _people(people):
    out = []
    for p in people or ():
        if _get(p, "mean") is not None:
            m = np.asarray(_get(p, "mean"), dtype=float).ravel()
            out.append([_r(m[0]), _r(m[1])])
        else:
            x, y = _trail_xy(p)
            out.append([_r(x), _r(y)])
    return out


def snapshot(t=None, pose=None, scan=None, grid=None, person=None, goal=None,
             route=None, people=None, status=None):
    """Everything the view draws, as a JSON-ready dict (see the module doc)."""
    if t is None:
        t = _get(pose, "t", _get(scan, "t0", 0.0))
    return {
        "t": _r(t or 0.0),
        "robot": robot_view(pose),
        "scan": scan_points(scan, pose),
        "grid": grid_view(grid),
        "person": person_view(person),
        "people": _people(people),
        "route": None if route is None else _flat([_trail_xy(p) for p in route]),
        "goal": goal_view(goal),
        "status": status,
    }


def without_grid_if(snap, rev):
    """The snapshot with its grid left out when the viewer already has `rev`."""
    g = snap.get("grid")
    if g is None or rev is None or g["rev"] != rev:
        return snap
    out = dict(snap)
    out["grid"] = {"rev": g["rev"], "same": True}
    return out


class Feed:
    """The newest snapshot, for the web server's threads, and an optional log.

    `record_to`: a JSON-lines file, one snapshot a line; the grid is written
    only when it changes. topdown_replay.py plays such a file back.
    """

    def __init__(self, record_to=None):
        self._lock = threading.Lock()
        self._snap = None
        self._log = None
        self._logged_rev = None
        if record_to is not None:
            Path(record_to).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(record_to, "a", encoding="utf-8")

    def publish(self, snap):
        with self._lock:
            self._snap = snap
        if self._log is not None:
            out = without_grid_if(snap, self._logged_rev)
            if snap.get("grid") is not None:
                self._logged_rev = snap["grid"]["rev"]
            self._log.write(json.dumps(out, separators=(",", ":")) + "\n")
            self._log.flush()

    def latest(self):
        with self._lock:
            return self._snap

    def save_map(self, directory):
        """Save the latest complete grid as a one-frame replay."""
        snap = self.latest()
        if snap is None or snap["grid"] is None:
            return None
        data = json.dumps(snap, separators=(",", ":")) + "\n"
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        prefix = time.strftime("map_%Y%m%d_%H%M%S_")
        output = tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=prefix,
                                             suffix=".tmp", encoding="utf-8", delete=False)
        temp = Path(output.name)
        try:
            with output:
                output.write(data)
            return temp.replace(temp.with_suffix(".jsonl"))
        finally:
            temp.unlink(missing_ok=True)

    def close(self):
        if self._log is not None:
            self._log.close()
            self._log = None


def read_log(path):
    """Snapshots from a Feed log, each with its grid filled back in."""
    grid = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            snap = json.loads(line)
            g = snap.get("grid")
            if g is not None and g.get("same"):
                snap["grid"] = grid
            elif g is not None:
                grid = g
            yield snap


def serve(path, query, feed, *, can_save_map=False):
    """Answer the view's URLs: (code, body, content type) or None if not ours.

    /world (?grid=<rev>), /topdown.js and /topdown (the view on its own page).
    """
    if path == "/world":
        snap = feed.latest()
        if snap is None:
            return 503, b'{"error": "no world yet"}', "application/json"
        rev = parse_qs(query or "").get("grid", [None])[0]
        out = dict(without_grid_if(snap, rev), can_save_map=can_save_map and snap["grid"] is not None)
        body = json.dumps(out, separators=(",", ":")).encode()
        return 200, body, "application/json"
    if path == "/topdown.js":
        return 200, JS.read_bytes(), "text/javascript; charset=utf-8"
    if path == "/topdown":
        return 200, PAGE.read_bytes(), "text/html; charset=utf-8"
    return None
