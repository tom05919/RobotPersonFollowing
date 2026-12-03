"""Jetson-side safety rules (plan section 8, workstream W8).

The last step before a Command goes to the robot:
- Stale data stops it: no telemetry, LiDAR scan or camera frame for too long
  means the robot is driving on old information (Watchdog).
- LiDAR stop zone: the forward (or, backing up, the rear) speed is capped by
  the free distance in a corridor as wide as the robot plus a margin. Zero at
  STOP_GAP, full speed from SLOW_GAP (lidar_speed_caps).
- The firmware's ultrasonic stop is mirrored here, so the Jetson knows when
  the robot is refusing its forward speed (telemetry column ultra_state).
- Search time limit: after SEARCH_LIMIT_S of searching without seeing the
  person, stop until they're seen again (SearchTimer).

Turning in place is never limited except by stale data: the robot is round
enough to turn where it stands, and turning is how it looks around.

The firmware still stops by itself 0.3 s after the last $V command and caps
forward speed from the ultrasonic (firmware/APP/ultra_guard.c), so these rules
are on top of those, not instead of them.

Like follow.py: no camera, serial port or threads in here. Times are
time.monotonic() seconds (or the sim's clock); the caller passes `now`.
"""
import math

import numpy as np

from world import Command, MAX_SPEED_MPS

# Telemetry ultra_state values (firmware/APP/ultra_guard.h, link.ULTRA_STATES).
ULTRA_STOPPED = 3


class Watchdog:
    """Says which inputs have gone quiet for longer than their limit.

    limits: {source name: seconds}. A source that has never been fed counts
    from when the watchdog was made, so one that never starts is caught too.
    """
    DEFAULT_LIMITS = {
        "telemetry": 0.10,   # 200 lines/s; 20 missed lines
        "scan": 0.35,        # 10 Hz LD19; 3 missed scans
        "camera": 0.50,      # 30 fps camera, about 15 fps after YOLO
    }

    def __init__(self, now, limits=None):
        self.limits = dict(self.DEFAULT_LIMITS if limits is None else limits)
        self.last = {name: now for name in self.limits}

    def feed(self, source, now):
        if source not in self.limits:
            raise KeyError(f"unknown watchdog source {source!r}; known: {sorted(self.limits)}")
        self.last[source] = now

    def stale(self, now):
        """Names of the sources older than their limit, sorted."""
        return sorted(name for name, limit in self.limits.items()
                      if now - self.last[name] > limit)


def lidar_speed_caps(points, keep_out=(), half_width=0.11, margin=0.05,
                     front=0.10, rear=0.10, stop_gap=0.20, slow_gap=0.60,
                     max_speed=MAX_SPEED_MPS, keep_out_radius=0.30):
    """Speed caps from the obstacles in the robot's path.

    points: (N, 2) robot-frame x, y of LiDAR returns (Scan.points(), plus the
        LiDAR's offset from the axle if the driver hasn't added it).
    keep_out: robot-frame (x, y) of people to leave out of the slow-down, such
        as the person being followed, so the robot can still close to the
        follow distance. Points within keep_out_radius of them still count
        for the stop.
    front, rear: m from the axle to the robot's front and back.
    Returns (forward_cap, reverse_cap, forward_gap, rear_gap): caps in m/s
    (both >= 0) and the free distance ahead of the front and behind the back
    (inf when the corridor is clear).
    """
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1)]
    in_lane = np.abs(p[:, 1]) <= half_width + margin
    ahead = in_lane & (p[:, 0] > 0)
    behind = in_lane & (p[:, 0] < 0)

    person = np.zeros(len(p), dtype=bool)
    for kx, ky in keep_out:
        person |= np.hypot(p[:, 0] - kx, p[:, 1] - ky) <= keep_out_radius

    def cap(gaps_all, gaps_slow):
        gap = gaps_all.min() if len(gaps_all) else math.inf
        if gap <= stop_gap:
            return 0.0, gap
        slow = gaps_slow.min() if len(gaps_slow) else math.inf
        frac = (slow - stop_gap) / (slow_gap - stop_gap)
        return max_speed * min(1.0, max(0.0, frac)), gap

    fwd, fgap = cap(p[ahead, 0] - front, p[ahead & ~person, 0] - front)
    rev, rgap = cap(-p[behind, 0] - rear, -p[behind & ~person, 0] - rear)
    return fwd, rev, fgap, rgap


class SearchTimer:
    """Stops a search that has run too long. update() says whether to give up.

    Once it has given up it stays given up until the person is seen again, so
    the robot doesn't start searching again by itself.
    """
    SEARCH_LIMIT_S = 30.0

    def __init__(self, limit_s=None):
        self.limit_s = self.SEARCH_LIMIT_S if limit_s is None else limit_s
        self.started = None
        self.expired = False

    def update(self, searching, now):
        """searching: True while the person is hidden or lost and the robot is
        looking (any goal but "follow"). Returns True when it should stop."""
        if not searching:
            self.started = None
            self.expired = False
        else:
            if self.started is None:
                self.started = now
            if now - self.started >= self.limit_s:
                self.expired = True
        return self.expired

    def elapsed(self, now):
        return 0.0 if self.started is None else now - self.started


class SafetyGate:
    """All of the above in one place: feed it inputs, pass every Command through limit().

    use_scan: whether the LiDAR is in use (its stop zone and its watchdog).
    use_camera: whether camera frames are expected (off for LiDAR-only tests).
    """

    def __init__(self, now, use_scan=True, use_camera=True, limits=None, search_limit_s=None):
        limits = dict(Watchdog.DEFAULT_LIMITS if limits is None else limits)
        if not use_scan:
            limits.pop("scan", None)
        if not use_camera:
            limits.pop("camera", None)
        self.watchdog = Watchdog(now, limits)
        self.search = SearchTimer(search_limit_s)
        self.use_scan = use_scan
        self.points = np.zeros((0, 2))
        self.ultra_state = 0

    def on_telemetry(self, row, now):
        """A parsed telemetry row (link.parse_line)."""
        self.watchdog.feed("telemetry", now)
        self.ultra_state = row.get("ultra_state", 0)

    def on_scan(self, points, now):
        """Robot-frame (N, 2) points of a new scan, e.g. Scan.points()."""
        self.points = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.use_scan:
            self.watchdog.feed("scan", now)

    def on_frame(self, now):
        """A camera frame was processed (whether or not anyone was in it)."""
        self.watchdog.feed("camera", now)

    def limit(self, cmd, now, searching=False, keep_out=()):
        """The Command to send, and the reasons it was changed (empty if it wasn't).

        searching: the goal is anything but "follow" (see SearchTimer).
        keep_out: robot-frame (x, y) of the followed person (lidar_speed_caps).
        """
        stale = self.watchdog.stale(now)
        if stale:
            return Command.stop(), [f"stale {name}" for name in stale]
        if self.search.update(searching, now):
            return Command.stop(), ["search time limit"]

        speed, turn = cmd.speed_mps, cmd.turn_dps
        reasons = []
        if self.use_scan:
            fwd, rev, _, _ = lidar_speed_caps(self.points, keep_out)
            if speed > fwd:
                speed = fwd
                reasons.append("lidar ahead")
            elif speed < -rev:
                speed = -rev
                reasons.append("lidar behind")
        if speed > 0 and self.ultra_state == ULTRA_STOPPED:
            speed = 0.0
            reasons.append("ultrasonic")
        return Command(speed, turn), reasons
