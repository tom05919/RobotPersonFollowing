"""Play a top-down log in the browser, or a made-up run before the sim has LiDAR.

    python3 jetson/topdown_replay.py RUN.jsonl [--speed 2] [--port 8001]
    python3 jetson/topdown_replay.py --demo
    python3 jetson/topdown_replay.py --demo --write demo.jsonl     # just save it

then open http://localhost:8001. The run loops.

RUN.jsonl is what topdown.Feed(record_to=...) writes: one /world snapshot a
line (see topdown.py). The sim (W2) and the evaluation runs (W13) can write
the same file with Feed, so any run can be looked at here.

--demo makes up a run with no physics: an L-shaped hallway with a chair and a
bystander, a person walking round the corner at 0.5 m/s, and a robot trailing
them at 0.25 m/s along their path. A simulated 450-ray scan builds a log-odds
grid as it goes. The person is hidden by the corner for a few seconds, so the
estimate turns amber, keeps predicting, and its ellipse grows. It only checks
that the view draws every part; it says nothing about how the robot would
really behave.
"""
import argparse
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topdown                                                        # noqa: E402
from world import Goal, Grid, PersonEstimate, Pose2D, Scan, wrap_angle  # noqa: E402

# ------------------------------------------------------------- the made-up run

WALLS = np.array([                      # (x0, y0, x1, y1), m
    (-1.0, -1.0, 5.2, -1.0),            # hallway, right side
    (-1.0, 1.0, 4.0, 1.0),              # hallway, left side, up to the corner
    (-1.0, -1.0, -1.0, 1.0),            # hallway's end behind the start
    (5.2, -1.0, 5.2, 7.0),              # side corridor, far wall
    (4.0, 1.0, 4.0, 7.0),               # side corridor, near wall (the blind corner)
    (0.8, -0.95, 1.2, -0.95),           # a chair against the right wall
    (1.2, -0.95, 1.2, -0.55),
    (1.2, -0.55, 0.8, -0.55),
    (0.8, -0.55, 0.8, -0.95),
])
PATH = np.array([(1.2, 0.0), (4.5, 0.0), (4.5, 6.0)])    # the person's walk
BYSTANDER = (3.0, -0.6)
PERSON_SPEED, ROBOT_SPEED = 0.5, 0.25   # m/s
ROBOT_START = -0.8                      # m along the path: starts behind them
FOLLOW_GAP = 0.5                        # m
RAYS, RATE, MAX_RANGE = 450, 10.0, 12.0
LEG_R, LEG_SPACING = 0.06, 0.2          # m
TRAIL_S = 8.0


def along(path, s):
    """Point and unit direction s metres along a polyline (extended at both ends)."""
    seg = np.diff(path, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    if s <= 0:
        d = seg[0] / lengths[0]
        return path[0] + s * d, d
    for p0, v, length in zip(path[:-1], seg, lengths):
        if s <= length:
            return p0 + v * (s / length), v / length
        s -= length
    d = seg[-1] / lengths[-1]
    return path[-1] + s * d, d


def path_length(path):
    seg = np.diff(path, axis=0)
    return float(np.hypot(seg[:, 0], seg[:, 1]).sum())


def blocked(a, b, walls=WALLS):
    """Does the straight line a-b cross any wall?"""
    p, r = np.asarray(a, float), np.asarray(b, float) - np.asarray(a, float)
    q, s = walls[:, :2], walls[:, 2:] - walls[:, :2]
    den = r[0] * s[:, 1] - r[1] * s[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / den
        u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / den
    return bool(np.any((np.abs(den) > 1e-12) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)))


def cast(origin, angles, walls, circles):
    """Range along each ray (odom angles) to the nearest wall or circle; NaN past MAX_RANGE."""
    d = np.column_stack((np.cos(angles), np.sin(angles)))            # (N, 2)
    best = np.full(len(angles), np.inf)
    q, s = walls[:, :2], walls[:, 2:] - walls[:, :2]                 # (M, 2)
    den = d[:, None, 0] * s[None, :, 1] - d[:, None, 1] * s[None, :, 0]
    qp = q - origin
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[None, :, 0] * s[None, :, 1] - qp[None, :, 1] * s[None, :, 0]) / den
        u = (qp[None, :, 0] * d[:, None, 1] - qp[None, :, 1] * d[:, None, 0]) / den
    hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    best = np.minimum(best, np.where(hit, t, np.inf).min(axis=1))
    for (cx, cy), rad in circles:
        oc = origin - np.array([cx, cy])
        b = d @ oc
        disc = b * b - (oc @ oc - rad * rad)
        with np.errstate(invalid="ignore"):
            tc = -b - np.sqrt(disc)
        best = np.where((disc >= 0) & (tc > 0) & (tc < best), tc, best)
    best[best > MAX_RANGE] = np.nan
    return best


def legs(centre, heading):
    side = np.array([-math.sin(heading), math.cos(heading)]) * LEG_SPACING / 2
    c = np.asarray(centre, float)
    return [(tuple(c + side), LEG_R), (tuple(c - side), LEG_R)]


def mark(grid, origin, odom_angles, ranges, people_xy):
    """Log-odds update: each beam's cells free, its end occupied (not on people)."""
    ok = np.isfinite(ranges)
    a, r = odom_angles[ok], ranges[ok]
    step = grid.res / 2
    n = np.arange(0, MAX_RANGE, step)
    dirs = np.column_stack((np.cos(a), np.sin(a)))                     # (N, 2)
    inside = n[None, :] < (r[:, None] - grid.res)                      # (N, K)
    pts = origin + n[None, :, None] * dirs[:, None, :]                 # (N, K, 2)
    rc = np.unique(grid.to_cell(pts[inside]), axis=0)
    rc = rc[grid.in_bounds(rc)]
    grid.log_odds[rc[:, 0], rc[:, 1]] -= 0.4
    ends = origin + r[:, None] * dirs
    near = np.zeros(len(ends), bool)
    for p in people_xy:                  # people stay out of the static map
        near |= np.hypot(*(ends - np.asarray(p)).T) < 0.35
    rc = np.unique(grid.to_cell(ends[~near]), axis=0)
    rc = rc[grid.in_bounds(rc)]
    grid.log_odds[rc[:, 0], rc[:, 1]] += 0.9
    np.clip(grid.log_odds, -4.0, 4.0, out=grid.log_odds)


def demo_run(seconds=26.0):
    """The made-up run as a list of snapshots, 10 a second."""
    grid = Grid.empty(center=(2.5, 2.5), size_m=10.0)
    ray_angles = np.linspace(-math.pi, math.pi, RAYS, endpoint=False)
    end_s = path_length(PATH)
    trail, last_seen, hidden_since = [], None, None
    snaps = []
    for i in range(int(seconds * RATE)):
        t = i / RATE
        ps = min(PERSON_SPEED * t, end_s)
        person, pdir = along(PATH, ps)
        pvel = pdir * (PERSON_SPEED if ps < end_s else 0.0)
        rs = min(ROBOT_START + ROBOT_SPEED * t, ps - FOLLOW_GAP - 0.3)
        robot, rdir = along(PATH, rs)
        heading = math.atan2(person[1] - robot[1], person[0] - robot[0])
        pose = Pose2D(t=t, x=float(robot[0]), y=float(robot[1]), heading=heading,
                      v=ROBOT_SPEED, omega=0.0)

        circles = legs(person, math.atan2(pdir[1], pdir[0])) + legs(BYSTANDER, 0.0)
        ranges = cast(robot, ray_angles + heading, WALLS, circles)
        rel = wrap_angle(ray_angles)
        scan = Scan(t0=t, angles=rel, ranges=ranges, strength=np.where(np.isfinite(ranges), 200, 0),
                    stamps=t + np.arange(RAYS) / (RAYS * RATE))
        mark(grid, robot, ray_angles + heading, ranges, [person, BYSTANDER])

        seen = not blocked(robot, person)
        if seen:
            last_seen = (t, person.copy(), pvel.copy())
            hidden_since = None
            trail.append((t, float(person[0]), float(person[1])))
            mean = np.r_[person, pvel]
            cov = np.diag([0.05 ** 2, 0.05 ** 2, 0.1 ** 2, 0.1 ** 2])
        else:
            hidden_since = t if hidden_since is None else hidden_since
            t0, p0, v0 = last_seen
            dt = t - t0
            mean = np.r_[p0 + v0 * dt, v0]
            along_s, across_s = 0.05 + 0.3 * dt, 0.05 + 0.12 * dt
            ang = math.atan2(v0[1], v0[0])
            rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            cov = np.diag([0.0, 0.0, 0.1 ** 2, 0.1 ** 2])
            cov[:2, :2] = rot @ np.diag([along_s ** 2, across_s ** 2]) @ rot.T
        trail = [p for p in trail if p[0] >= t - TRAIL_S]
        est = PersonEstimate(t=t, mean=mean, cov=cov, seen=seen,
                             hidden_by="none" if seen else "structure", trail=list(trail))

        target = mean[:2]
        if seen:
            u = (target - robot) / max(np.linalg.norm(target - robot), 1e-6)
            g = target - FOLLOW_GAP * u
            goal = Goal("follow", float(g[0]), float(g[1]), face=math.atan2(u[1], u[0]))
        elif t - hidden_since < 2.5:
            goal = Goal("predicted", float(target[0]), float(target[1]))
        else:
            goal = Goal("trail", trail[-1][1], trail[-1][2])
        route = [tuple(robot)]
        if blocked(robot, goal.xy):
            route.append((4.5, 0.0))            # round the corner
        route.append(goal.xy)

        snaps.append(topdown.snapshot(
            pose=pose, scan=scan, grid=grid, person=est, goal=goal, route=route,
            people=[BYSTANDER], status="made-up demo run, not the sim"))
    return snaps


# ------------------------------------------------------------------ playback

def play(snaps, feed, speed=1.0, stop=None):
    """Publish the snapshots at their own pace, over and over."""
    stop = stop or threading.Event()
    while not stop.is_set():
        start, t_first = time.monotonic(), snaps[0]["t"]
        for snap in snaps:
            wait = (snap["t"] - t_first) / speed - (time.monotonic() - start)
            if wait > 0 and stop.wait(wait):
                return
            feed.publish(snap)
        stop.wait(1.0)                          # hold the last picture a moment


def make_handler(feed):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            path = "/topdown" if url.path == "/" else url.path
            try:
                served = topdown.serve(path, url.query, feed)
                if served is None:
                    self.send_error(404)
                    return
                code, body, kind = served
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", nargs="?", help="a JSON-lines file from topdown.Feed")
    parser.add_argument("--demo", action="store_true", help="a made-up run instead of a log")
    parser.add_argument("--write", help="save the run as JSON lines and exit")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.demo == bool(args.log):
        parser.error("give a log file or --demo")
    snaps = demo_run() if args.demo else list(topdown.read_log(args.log))
    if not snaps:
        parser.error("the log has no snapshots")
    if args.write:
        feed = topdown.Feed(record_to=args.write)
        for s in snaps:
            feed.publish(s)
        feed.close()
        print(f"wrote {len(snaps)} snapshots to {args.write}")
        return
    feed = topdown.Feed()
    threading.Thread(target=play, args=(snaps, feed, args.speed), daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(feed))
    print(f"Open http://{args.host}:{args.port} ({len(snaps)} snapshots, "
          f"{snaps[-1]['t'] - snaps[0]['t']:.1f} s, looping; Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
