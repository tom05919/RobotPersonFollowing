"""The whole following-and-search stack in one object (workstream W12).

Each cycle: clean the scan (W1), find legs (W4), update the person filter
(W4), the map (W5), pick a goal (W7), plan a route (W5), blend the RMPs (W6),
and pass the result through the safety gate (W8). A visible person on a
clear path uses bearing and range control instead of A* and RMPs.

    camera + LiDAR -> PersonTracker -> GoalSelector -> direct or A* + RMPs -> SafetyGate -> Command

The same object runs on the robot (jetson/follow_person.py feeds it the
camera's TargetLock box and the LD19's scans) and in the sim
(sim/run_scenes.py, through make_controller()). No camera, serial port or
threads in here, like follow.py.

The plan's evaluation conditions (docs/superpowers/specs/2026-12-02-beacon-
free-following-and-search-plan.md, "Evaluation") are switches on it:

    1  direct following: today's FollowController on the camera's box
    2  predictive following: the Kalman filter keeps predicting (follow,
       predicted, then the last trail point); no map, no avoiding; stops when
       the prediction runs out
    3  2 + obstacle-aware navigation: map, A*, RMP obstacle terms, LiDAR stop zone
    4  3 + simple search (go to where they were last seen, look +-90 deg)
    5  4 + frontier search (RPF-Search)

make_controller(condition) gives the sim's controller interface,
step(t, pose, scan, detections, dt) -> Command, plus estimate() and beacon()
for the evaluation harness (W13).
"""
import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

import astar
import grid as gridlib
from follow import FollowController, Target
from goals import GoalSelector
from legs import detect_people
from person import PersonTracker, Sighting
from rmp import DistanceField, Mover, RMPNavigator, limit_speed
from safety import SafetyGate
from scan import ScanCleaner
from search import FrontierSearch
from world import MAX_SPEED_MPS, Command, Goal, wrap_angle

CONDITIONS = (1, 2, 3, 4, 5)
DETOUR_KEEP_S = 1.0         # s after a detour that a missing box is the route's doing, not a loss
OUT_OF_VIEW = math.radians(40)  # their estimate this far off the heading: out of the 100 deg picture
LEGS_WAIT_S = 0.12          # a scan's legs wait this long for a camera frame to fuse with
POSE_HISTORY_S = 0.5        # pose samples kept for deskewing and tilt-filtering a scan
WALL_CHECK_CELLS = 3        # a leg candidate within this many cells (15 cm) of a wall cell is the wall
WALL_LOG_ODDS_AFTER = 1.5   # ... checked again after the scan is mapped: at least two hits
WALL_LOG_ODDS = 0.85        # ... a cell the map holds as occupied (world.Grid.OCCUPIED_ABOVE)
NEAR_PERSON_M = 0.8         # m: leg pieces this near the person's estimate are kept out of the map
FUSE_GATE_MAX_SIGMA = 0.30  # m: only a filter this sure vetoes leg pieces at the camera's bearing ...
FUSE_GATE_M = 0.35          # ... more than this (plus 3 sigma) from its prediction
FUSE_GATE_BEARING = math.radians(15.0)
HOLD_CLEARANCE = 0.20       # m: the hold point keeps this far from walls (body radius 0.12 + margin)
HOLD_SETTLE = 0.10          # m: within this of the hold point, turn on the spot; farther, drive there
HOLD_TURN_GAIN = 2.0        # rad/s per rad off the look direction, holding at a search spot
FOLLOW_TURN_DPS = 60.0      # trial cap: 12 deg during the measured 0.20 s picture-to-command delay
DIRECT_CLEARANCE = 0.25     # m from the centre line, including the chassis and a margin
DETOUR_MARGIN = 0.10        # m extra to leave avoidance, so one noisy cell can't flip modes
LOSS_MARGIN = 0.10          # m beyond the gap, 0.20 s of picture delay at 0.5 m/s
ARRIVE_RADIUS = 0.5         # m: a trail point or search spot counts as reached this close. Goals
                            # by a wall sit about 0.3 m off it once A* keeps the robot clear


@dataclass
class StackConfig:
    """One robot's settings. MEASURE the starred ones on the robot."""
    condition: int = 5
    lidar_height: float = 0.30          # * m, scan plane above the floor
    level_pitch: float = 0.0            # * rad: Pose2D.pitch at which the scan plane is level.
                                        #   On the robot, the firmware angle with the LiDAR level;
                                        #   in the sim, minus the rest pitch (pose pitch is relative)
    lidar_offset: tuple = (0.0, 0.0)    # * m, LiDAR (forward, left) of the axle centre
    lidar_mask: list = field(default_factory=list)   # * (start, end) blind wedges, rad (scan.learn_mask)
    body_radius: float = 0.10           # m: returns this close are the robot itself
    tilt_margin: float = math.radians(0.5)
    plan_period: float = 0.3            # s between A* plans (the plan: 2-5 a second)
    replan_goal_move: float = 0.3       # m: plan again at once when the goal moves this far
    use_gate: bool = True               # LiDAR stop zone and search time limit (W8)
    gate_limits: Optional[dict] = None  # watchdog limits; {} turns the watchdog off (sim)
    search_limit_s: float = GoalSelector.SEARCH_LIMIT_S


class W5FrontierSearch(FrontierSearch):
    """W7's RPF-Search scoring, with W5's grid search for where the person
    could have walked (astar.travel_distance: same metric, around walls grown
    by a person's half-width, through unknown cells)."""

    CLEARANCE = 0.15
    # The walk search, all at once, stopped the loop 0.37 s once a second
    # while searching (robot, 2026-12-13 15:00; 0.1 s on the Mac). It now runs
    # this many heap entries a frame: about 4 ms on the Mac, so about 15 ms on
    # the Jetson (it ran 3.5 times slower there), and a 200 x 200 map in
    # about 12 frames. Until the first walk of a loss is done, nothing is
    # picked and the selector holds where it looked round.
    WALK_POPS = 3000
    CLEARANCE_CAP = 0.5     # m: score() compares clearances up to SAFE_CLEARANCE (0.4)

    def reset(self):
        super().reset()
        self._walk_job = None       # (lost, t started, astar.TravelSearch) under way
        self._walk = None           # ... and the newest finished one

    def choose(self, grid, est, robot, t, lost):
        self._advance_walk(grid, lost, t)
        return super().choose(grid, est, robot, t, lost)

    def _advance_walk(self, grid, lost, t):
        """One slice of the walk from where they were lost. A new one starts
        when the last is REPLAN_S old, on the map as it is then."""
        if self._walk is not None and self._walk[0] != lost:
            self._walk = None                       # another loss
        if self._walk_job is not None and self._walk_job[0] != lost:
            self._walk_job = None
        if self._walk_job is None:
            if self._walk is not None and t - self._walk[1] < self.REPLAN_S:
                return
            clear, _ = self.clearances(grid, None, None)
            start = _clear_of_walls(grid, self._walk_start(grid, clear, lost), self.CLEARANCE)
            self._walk_job = (lost, t, astar.TravelSearch(grid, start, clearance=self.CLEARANCE,
                                                          through_unknown=True))
        if self._walk_job[2].step(self.WALK_POPS):
            self._walk, self._walk_job = self._walk_job, None

    def walk_distance(self, grid, occupied, start, t):
        """The newest finished walk for this loss on grid's cells, or None.
        (start and t were taken when that walk began.)"""
        if self._walk is None:
            return None
        return _on_grid(self._walk[2], grid)

    def clearances(self, grid, occupied, unknown):
        """Capped: exact up to CLEARANCE_CAP, a few ms instead of 30 (Mac)."""
        return (gridlib.distance_field(grid, max_dist=self.CLEARANCE_CAP),
                gridlib.distance_field(grid, max_dist=self.CLEARANCE_CAP, unknown_is_obstacle=True))


def _on_grid(search, grid):
    """A finished astar.TravelSearch's distances on grid's cells: the grid
    rolls by whole cells after the walk is made. inf on cells rolled in."""
    d = search.distances
    dr = int(round((grid.origin[1] - search.origin[1]) / grid.res))
    dc = int(round((grid.origin[0] - search.origin[0]) / grid.res))
    if dr == 0 and dc == 0 and d.shape == grid.shape:
        return d
    rows, cols = grid.shape
    out = np.full((rows, cols), np.inf)
    r0, r1 = max(0, -dr), min(rows, d.shape[0] - dr)
    c0, c1 = max(0, -dc), min(cols, d.shape[1] - dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = d[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def _clear_of_walls(grid, xy, clearance, reach=0.6):
    """xy, or the nearest cell centre within reach that is more than clearance
    from any wall. Where they were last seen can be on a door jamb (their
    estimate brushes it); a walk started there can't leave the grown wall and
    reaches nothing, so every frontier would look unreachable."""
    dist = gridlib.distance_field(grid, max_dist=clearance + 2 * grid.res)
    r, c = (int(v) for v in grid.to_cell(xy))
    rows, cols = grid.shape
    if not (0 <= r < rows and 0 <= c < cols) or dist[r, c] > clearance:
        return xy
    k = int(math.ceil(reach / grid.res))
    r0, r1, c0, c1 = max(r - k, 0), min(r + k + 1, rows), max(c - k, 0), min(c + k + 1, cols)
    ok = dist[r0:r1, c0:c1] > clearance
    if not ok.any():
        return xy
    rr, cc = np.nonzero(ok)
    i = int(np.argmin((rr + r0 - r) ** 2 + (cc + c0 - c) ** 2))
    return tuple(float(v) for v in grid.to_xy((rr[i] + r0, cc[i] + c0)))


class Stack:
    """Feed it once per cycle with update(); read what it decided from its attributes
    (estimate, goal, route, grid, scan, reasons, status) for the page and the logs."""

    def __init__(self, config=None):
        self.cfg = config or StackConfig()
        if self.cfg.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}, got {self.cfg.condition}")
        c = self.cfg
        self.cleaner = ScanCleaner(height=c.lidar_height, mask=list(c.lidar_mask),
                                   body_radius=c.body_radius, tilt_margin=c.tilt_margin,
                                   level_pitch=c.level_pitch)
        self.uses_map = c.condition >= 3
        self.selector = GoalSelector(searcher=W5FrontierSearch() if c.condition >= 5 else None)
        self.selector.SEARCH_LIMIT_S = c.search_limit_s
        self.selector.ARRIVE_RADIUS = ARRIVE_RADIUS
        self.nav = RMPNavigator()
        # Visible detours only. Let the route turn away from the person
        # more easily and damp corrections between delayed frames.
        self.detour_params = replace(self.nav.p, obs_weight=2.0, detour_face_weight=0.125,
                                     damp_weight=0.15)
        self.direct = FollowController()
        self.detour_speed = self.nav.p.max_speed    # the navigator's own, whatever speed_limit is
        self.speed_limit = FollowController.MAX_SPEED
        self.gate = None
        self.reset()

    def set_speed_limit(self, mps):
        """The fastest the stack asks for from now on, m/s (the follow page's
        speed control). Following someone in sight with the way clear goes up
        to the firmware's limit; detours, trail and search goals never above
        the navigator's own speed, which its weights were tuned at."""
        self.speed_limit = min(mps, MAX_SPEED_MPS)
        self.direct.MAX_SPEED = min(mps, FollowController.MAX_SPEED)    # condition 1
        for params in (self.nav.p, self.detour_params):
            params.max_speed = min(mps, self.detour_speed)

    # ------------------------------------------------------------ state

    def reset(self, t=None):
        """Forget the person and the map (a new click). Keeps the settings."""
        self.tracker = PersonTracker()
        self.selector.reset()
        self.clear_map()
        self.nav.reset()
        self.direct.reset()
        self.scan = None                # the newest cleaned scan
        self.scan_pose = None           # the pose at its last point
        self.estimate = None            # PersonEstimate
        self._has_box = False
        self.others = []                # odom (x, y) of other people
        self.reasons = []               # why the safety gate changed the last command
        self.status = "idle"
        self.command = Command.stop()
        self._poses = []
        self._pending_legs = None       # (t, [(odom xy, leg piece)], the same on wall cells) from the newest scan
        self._scan_legs = []            # every leg piece of the newest scan, (odom xy, piece)
        if self.cfg.use_gate and self.cfg.condition >= 3:
            now = 0.0 if t is None else t
            self.gate = SafetyGate(now, use_scan=True, use_camera=False,
                                   limits=self.cfg.gate_limits,
                                   search_limit_s=self.cfg.search_limit_s + 5.0)
        else:
            self.gate = None

    def clear_map(self):
        """Start a fresh grid on the next scan and discard plans made on the old grid."""
        self.mapper = None
        self.grid = None
        self.field = None
        self.goal = None
        self.route = None               # A* waypoints [(x, y)], odom
        self._plan_t = -math.inf
        self._plan_goal = None
        self._detouring = False
        self._detour_at = -math.inf     # last time the follow goal needed a route round something
        self._held_spot = None          # the trail point or search spot the robot is holding at
        self._hold_at = None            # ... and where it holds
        if self.selector.searcher is not None:
            self.selector.searcher.reset()

    def _remember_pose(self, pose):
        if self._poses and pose.t <= self._poses[-1].t:
            return
        self._poses.append(pose)
        while self._poses and pose.t - self._poses[0].t > POSE_HISTORY_S:
            self._poses.pop(0)

    # ------------------------------------------------------------- inputs

    def on_scan(self, scan, pose_at=None):
        """A new LiDAR turn (world.Scan, robot frame). pose_at(t) -> Pose2D gives
        the pose at any recent time (odometry.pose_at on the robot); without it
        the poses seen by update() are interpolated."""
        if pose_at is not None:
            n = 8
            ts = np.linspace(scan.stamps[0], scan.stamps[-1], n) if len(scan) else []
            poses = [p for p in (pose_at(float(t)) for t in ts) if p is not None]
        else:
            poses = [p for p in self._poses if scan.stamps[0] - 0.05 <= p.t <= scan.stamps[-1] + 0.05] \
                if len(scan) else []
        clean = self.cleaner.clean(scan, poses or None)
        end_t = float(scan.stamps[-1]) if len(scan) else scan.t0
        pose = pose_at(end_t) if pose_at is not None else None
        if pose is None:
            pose = min(poses, key=lambda p: abs(p.t - end_t)) if poses else (
                self._poses[-1] if self._poses else None)
        if pose is None:
            return
        self.scan, self.scan_pose = clean, pose
        # Leg candidates, kept in odom so they survive the robot moving before
        # the next camera frame.
        legs = detect_people(_shifted(clean, self.cfg.lidar_offset))
        odom = [(tuple(pose.to_odom((c.x, c.y))), c) for c in legs]
        self._scan_legs = list(odom)
        # Pieces on cells the map already holds as walls are walls: dropped,
        # and mapped as usual. The rest may be people, so they stay out of
        # the map below. (The camera's reading may still match a dropped one:
        # see PersonTracker.update's wall_legs.)
        walled = [(xy, c) for xy, c in odom if self._on_wall(xy)]
        odom = [(xy, c) for xy, c in odom if not self._on_wall(xy)]
        all_legs = [xy for xy, _ in odom]
        if self.gate is not None:
            self.gate.on_scan(_points(clean, self.cfg.lidar_offset), end_t)
        if self.uses_map:
            if self.mapper is None:
                self.mapper = gridlib.Mapper(center=(pose.x, pose.y),
                                             sensor_offset=self.cfg.lidar_offset)
            # People stay out of the static map: the others, the person, and any
            # leg piece near the person (or every one, before there's an
            # estimate), so a person standing still never becomes a wall that
            # _on_wall() would then throw their legs away for.
            people = list(self.others)
            if self.estimate is not None:
                ex, ey = self.estimate.xy
                people.append((ex, ey))
                people += [xy for xy in all_legs if math.hypot(xy[0] - ex, xy[1] - ey) < NEAR_PERSON_M]
            else:
                people += all_legs
            self.grid = self.mapper.update(clean, pose, people=people)
            self.field = DistanceField(gridlib.distance_field(self.grid, max_dist=1.0),
                                       self.grid.origin, self.grid.res, far=1.0)
            # Checked again on the updated map: a door jamb first seen edge-on
            # in this very scan now has its wall cells next to it (two hits
            # or more, so a person seen once never counts).
            walled += [(xy, c) for xy, c in odom if self._on_wall(xy, WALL_LOG_ODDS_AFTER)]
            odom = [(xy, c) for xy, c in odom if not self._on_wall(xy, WALL_LOG_ODDS_AFTER)]
        # Only a pair of legs on a wall may be a person mapped while unseen; a
        # single piece there is a door jamb or a wall edge.
        walled = [(xy, c) for xy, c in walled if c.legs == 2]
        self._pending_legs = (end_t, odom, walled)

    def legs_now(self, pose):
        """Every leg piece of the newest scan, wall or not, in the robot frame at pose."""
        return [_to_robot(pose, xy, c) for xy, c in self._scan_legs]

    def _on_wall(self, xy, log_odds=None):
        """A leg-sized piece on a cell the map already holds as a wall (a door
        jamb, a wall seen edge-on and broken into short pieces) isn't a person.
        People's own returns are kept out of the map, so they never count."""
        g = self.grid
        if g is None:
            return False
        r, c = (int(v) for v in g.to_cell(xy))
        k = WALL_CHECK_CELLS
        rows, cols = g.shape
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        patch = g.log_odds[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1]
        return bool((patch > (WALL_LOG_ODDS if log_odds is None else log_odds)).any())

    def beacon(self, t, pose, bearing, sigma):
        """A simulated beacon's reading: the direction to the person (rad, robot
        frame) through walls, 1-sigma sigma (rad). A bearing-only EKF update,
        like ETH's angle-of-arrival sensor."""
        tr = self.tracker
        if not tr.started:
            return
        tr.predict(t)
        dx, dy = tr.x[0] - pose.x, tr.x[1] - pose.y
        d2 = dx * dx + dy * dy
        if d2 < 0.01:
            return
        H = np.array([[-dy / d2, dx / d2, 0.0, 0.0]])
        S = float((H @ tr.P @ H.T)[0, 0]) + sigma ** 2
        innov = wrap_angle(pose.heading + bearing - math.atan2(dy, dx))
        if innov * innov / S > 9.21:
            return
        K = (tr.P @ H.T) / S
        tr.x = tr.x + K[:, 0] * innov
        tr.P = (np.eye(4) - K @ H) @ tr.P
        tr.P = (tr.P + tr.P.T) / 2

    # ------------------------------------------------------------ one cycle

    def update(self, t, pose, dt, frame=False, target=None, others=()):
        """One control cycle. Returns the Command to send.

        t: now (same clock as the scans). pose: world.Pose2D now. dt: s since
        the last cycle. frame: a camera frame was processed this cycle; then
        target is the followed person's Sighting (or None if not seen) and
        others the Sightings of everyone else. Scans come in through on_scan().
        """
        self._remember_pose(pose)
        if self.cfg.condition == 1:
            return self._direct(frame, target, dt)

        if frame:
            self._has_box = target is not None

        # Check the last fix before predicting. At the edge of the picture
        # one more velocity step can already carry it outside the gap.
        if (frame and target is None and self.selector.mode == "follow"
                and self.estimate is not None
                and math.dist(self.estimate.xy, (pose.x, pose.y)) <= self.selector.FOLLOW_DISTANCE + LOSS_MARGIN):
            self.selector.lose_nearby(self.estimate, pose, t)

        legs, wall_legs = None, ()
        pending = self._pending_legs
        if pending is not None and (frame or t - pending[0] > LEGS_WAIT_S):
            # Remember motion before a loss, including pairs beside walls.
            # Search bearings are separate from fusion and obstacle avoidance.
            if self.cfg.condition >= 4 and 0 <= t - pending[0] <= 0.2:
                pairs = [xy for xy, c in pending[1] + pending[2] if c.legs == 2]
                self.selector.observe_pairs(pending[0], pairs)
            legs = [_to_robot(pose, xy, c) for xy, c in pending[1]]
            wall_legs = [_to_robot(pose, xy, c) for xy, c in pending[2]]
            self._pending_legs = None
        if frame or legs is not None:
            if not frame:
                target, others = None, ()
            if target is not None and legs:
                legs = self._gate_target_legs(t, pose, target, legs)
            if target is not None and wall_legs:
                wall_legs = self._gate_target_legs(t, pose, target, wall_legs)
            est = self.tracker.update(t, pose, target=target, others=others, legs=legs,
                                      wall_legs=wall_legs, hold=self.selector.look_here)
            self.others = list(self.tracker.others)
        else:
            est = self.tracker.update(t, pose) if self.tracker.started else None
            if est is not None:
                self.tracker.others = self.others
        self.estimate = est

        visual = frame and target is not None and self.tracker.seen_at == t
        if frame and self.cfg.condition >= 4:
            # The camera answers a look at LiDAR legs: is anyone there?
            self.selector.observe_frame(t, pose, others, target)
        goal = self.selector.update(est, pose, t, self.grid, visual=visual)
        if goal is not None and goal.kind == "viewpoint" and self.cfg.condition < 4:
            goal = Goal("stop", pose.x, pose.y)          # no search in conditions 2-3
        self.goal = goal

        cmd = self._navigate(pose, dt)

        self.reasons = []
        if self.gate is not None:
            keep_out = []
            if est is not None:
                keep_out.append(tuple(pose.to_robot(est.xy)))
            searching = goal is not None and goal.kind not in ("follow", "stop")
            cmd, self.reasons = self.gate.limit(cmd, t, searching=searching, keep_out=keep_out)
            self.nav.speed = cmd.speed_mps       # the limiter starts from what was really sent
        self.command = cmd
        self.status = self._status(est, goal)
        return cmd

    def _holding(self, pose):
        g = self.goal
        if g is None or g.kind == "stop":
            return False
        # The filter can still report seen on legs alone. Brake through
        # a missed box while the selector distinguishes a blink from a loss.
        # Lost up close, hold for as long as the selector looks from here:
        # after its full turn the goal may be a search viewpoint to drive to.
        here = g.xy == (pose.x, pose.y)
        return (self.selector.look_here and here) or (
            g.kind == "follow" and (here or (not self._has_box and not self._turned_off_them(pose))))

    def _turned_off_them(self, pose):
        """On a detour (or just off one) whose route turned the camera off them:
        their box is missing because of where the robot looks, not a blink.
        Holding then turned the robot back to them and round a can it never
        got (rendered sim and robot, 2026-12-14)."""
        est = self.estimate
        if est is None or pose.t - self._detour_at > DETOUR_KEEP_S:
            return False
        x, y = pose.to_robot(est.xy)
        return abs(math.atan2(y, x)) > OUT_OF_VIEW

    def _clear_path(self, pose):
        """Check the approach to the requested gap. Other people are kept
        out of the static map, so check their positions separately."""
        if not self.uses_map:
            return True
        if self.grid is None:
            return False
        x, y = self.estimate.xy
        dx, dy = x - pose.x, y - pose.y
        distance = math.hypot(dx, dy)
        ux, uy = dx / distance, dy / distance
        length = distance - self.selector.FOLLOW_DISTANCE
        clearance = DIRECT_CLEARANCE + (DETOUR_MARGIN if self._detouring else 0.0)
        for ox, oy in self.others:
            rx, ry = ox - pose.x, oy - pose.y
            along = max(0.0, min(length, rx * ux + ry * uy))
            if math.hypot(rx - ux * along, ry - uy * along) <= clearance + Mover.radius:
                return False

        # Start at the control point so a wall behind the axle doesn't
        # keep us in avoidance as we leave it. Check at grid resolution.
        start = self.nav.p.L
        if length > math.hypot(*self.grid.shape) * self.grid.res:
            return False
        steps = max(1, math.ceil((length - start) / self.grid.res))
        offsets = np.linspace(start, max(start, length), steps + 1)
        cells = self.grid.to_cell(np.column_stack((pose.x + offsets * ux, pose.y + offsets * uy)))
        if not self.grid.in_bounds(cells).all():
            return False
        r, c = cells.T
        return bool((self.field.dist[r, c] > clearance).all() and (self.grid.log_odds[r, c] < 0).all())

    def _detour_weights(self, dt):
        # The 50 Hz loop did better with the original blend. At 10 Hz
        # and below the robot holds each correction longer. Interpolate
        # between the tested rates to avoid an abrupt switch.
        # Facing them is left to the end of the route: round something in the
        # way the route can lead well off their bearing, and keeping them in
        # the picture held the robot against a can between it and them
        # (rendered sim and robot, 2026-12-14; Tom chose to let a detour
        # turn the camera off them).
        fast, slow = replace(self.nav.p, detour_face_weight=0.0), replace(self.detour_params, detour_face_weight=0.0)
        if dt <= 0.02:
            return fast
        if dt >= 0.10:
            return slow
        a = (dt - 0.02) / (0.10 - 0.02)

        def blend(x, y):
            return x + a * (y - x)

        return replace(fast, obs_weight=blend(fast.obs_weight, slow.obs_weight),
                       ped_weight=blend(fast.ped_weight, slow.ped_weight),
                       detour_face_weight=0.0,
                       damp_weight=blend(fast.damp_weight, slow.damp_weight))

    def _navigate(self, pose, dt):
        """Command before the safety gate, also used by the recording replay."""
        goal, est = self.goal, self.estimate
        holding = self._holding(pose)
        visible = goal is not None and goal.kind == "follow" and est.seen and not holding
        self._detouring = visible and not self._clear_path(pose)
        if self._detouring:
            self._detour_at = pose.t
        direct = visible and not self._detouring
        if (self.uses_map and self.grid is not None and goal is not None
                and goal.kind != "stop" and not holding and not direct):
            self._route(pose.t, pose, goal)
        else:
            self.route = None
            self._plan_goal = None
        if direct:
            # Use the fused position, never the direction of travel. Start
            # from the speed actually allowed by the last safety check.
            self._held_spot, self._hold_at = None, None
            x, y = pose.to_robot(est.xy)
            target = Target(math.degrees(math.atan2(y, x)), math.hypot(x, y))
            self.direct.FOLLOW_DISTANCE = self.selector.FOLLOW_DISTANCE
            self.direct.MAX_TURN = FOLLOW_TURN_DPS
            self.direct.MAX_SPEED = self.speed_limit
            self.direct.speed = self.nav.speed
            speed, turn = self.direct.update(target, dt)
            self.nav.speed, self.nav.omega = speed, math.radians(turn)
            self.nav.last = {"direct": True}
            return Command(speed, turn)
        self.direct.reset()
        if holding:
            self._held_spot, self._hold_at = None, None
            return self._turn_in_place(pose, goal.face, dt)
        movers = [Mover(x, y) for x, y in self.others] if self.uses_map else []
        nav_goal = goal
        spot = None if goal is None else (goal.kind, round(goal.x, 2), round(goal.y, 2))
        if spot != self._held_spot:
            self._held_spot, self._hold_at = None, None
        if (goal is not None and goal.kind in ("trail", "viewpoint")
                and (self._hold_at is not None
                     or math.hypot(goal.x - pose.x, goal.y - pose.y) <= ARRIVE_RADIUS)):
            if self._hold_at is None:      # latched until the goal moves, so the wall's push
                here = (pose.x, pose.y)    # can't undo it; on clear floor, so turning can't hit it
                if self.grid is not None:
                    here = _clear_of_walls(self.grid, here, HOLD_CLEARANCE, reach=0.4)
                self._held_spot, self._hold_at = spot, here
            # Arrived at a trail point or search spot: hold here and only turn
            # to look. Such a spot often sits on a door jamb, and driving the
            # last few cm into it makes the goal pull and the wall push fight,
            # so the robot rocks and never finishes its look round.
            nav_goal = Goal(goal.kind, self._hold_at[0], self._hold_at[1], goal.face)
        if self._hold_at is not None and math.dist(self._hold_at, (pose.x, pose.y)) <= HOLD_SETTLE:
            return self._turn_in_place(pose, goal.face, dt)
        previous = self.nav.speed
        cmd = self.nav.update(pose, nav_goal, dt, route=self.route, field=self.field, people=movers,
                              params=self._detour_weights(dt) if self._detouring else None,
                              person=est if goal is not None and goal.kind != "stop" else None)
        if goal is not None and goal.kind == "follow":
            # Even on a detour, limit approach by the actual gap and bearing.
            x, y = pose.to_robot(est.xy)
            bearing = abs(math.degrees(math.atan2(y, x)))
            gap = math.hypot(x, y) - self.selector.FOLLOW_DISTANCE
            cap = min(self.nav.p.max_speed, FollowController.SPEED_GAIN * max(0.0, gap))
            if bearing >= FollowController.BEARING_STOP and not self._detouring:
                cap = 0.0                  # a detour's route may lead well away from their bearing
            if cmd.speed_mps > cap:
                self.nav.speed = limit_speed(previous, cap, dt, self.nav.p.accel, self.nav.p.brake)
            turn = max(-FOLLOW_TURN_DPS, min(FOLLOW_TURN_DPS, cmd.turn_dps))
            self.nav.omega = math.radians(turn)
            cmd = Command(self.nav.speed, turn)
        return cmd

    def _gate_target_legs(self, t, pose, target, legs):
        """Drop leg pieces the camera's bearing could fuse with that are far
        from where a confident filter says the person is. The camera's word
        restarts the filter at whatever it fuses with, so a door jamb next to
        their bearing would otherwise yank the estimate onto the wall; without
        such a piece the box range is used and the filter's own gate judges it."""
        tr = self.tracker
        if not tr.started:
            return legs
        sigma = math.sqrt(max(np.linalg.eigvalsh(tr.P[:2, :2]).max(), 0.0))
        if sigma > FUSE_GATE_MAX_SIGMA:
            return legs
        dt = max(0.0, t - tr.t)
        pred = np.array([tr.x[0] + tr.x[2] * dt, tr.x[1] + tr.x[3] * dt])
        reach = FUSE_GATE_M + 3.0 * sigma
        box = tr.scaled(target).box_range
        keep = []
        for c in legs:
            near_bearing = abs(wrap_angle(c.bearing - target.bearing)) <= FUSE_GATE_BEARING
            far = float(np.hypot(*(np.asarray(pose.to_odom((c.x, c.y))) - pred))) > reach
            # Don't veto a close pair confirmed by the camera. Otherwise
            # the old, farther range can persist for a full LEGS_HOLD_S.
            close_pair = (c.legs == 2 and box is not None and max(box, c.range) <= self.selector.FOLLOW_DISTANCE
                          and abs(c.range - box) <= FUSE_GATE_M)
            if close_pair or not (near_bearing and far):
                keep.append(c)
        return keep

    def _turn_in_place(self, pose, face, dt):
        """Holding at a search spot: stop (within the braking limit) and turn
        to look. Turning on the spot needs no obstacle terms."""
        P = self.nav.p
        self.nav.speed = limit_speed(self.nav.speed, 0.0, dt, P.accel, P.brake)
        omega = 0.0
        if face is not None:
            omega = HOLD_TURN_GAIN * wrap_angle(face - pose.heading)
            cap = math.radians(FOLLOW_TURN_DPS if self.selector.look_here or self.selector.mode == "follow"
                               else P.max_turn_dps)
            omega = max(-cap, min(cap, omega))
        self.nav.omega = omega
        self.nav.last = {"holding": True}
        return Command.from_si(self.nav.speed, omega)

    def _plan_distances(self):
        """Add leg-sized obstacles to this plan only. They stay out of the
        static map, but A* needs to see the same bystanders as the RMP."""
        if not self._detouring or not self.others:
            return self.field.dist
        dist = self.field.dist.copy()
        rows, cols = dist.shape
        k = math.ceil((Mover.radius + self.field.far) / self.grid.res)
        for r, c in self.grid.to_cell(self.others):
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            patch = np.s_[max(0, r - k):min(rows, r + k + 1), max(0, c - k):min(cols, c + k + 1)]
            rr, cc = np.ogrid[patch]
            gap = np.hypot(rr - r, cc - c) * self.grid.res - Mover.radius
            np.minimum(dist[patch], gap, out=dist[patch])
        return dist

    def _route(self, t, pose, goal):
        moved = (self._plan_goal is None
                 or math.hypot(goal.x - self._plan_goal[0], goal.y - self._plan_goal[1])
                 > self.cfg.replan_goal_move)
        if moved or t - self._plan_t >= self.cfg.plan_period:
            # The scan already built this field for the RMPs (1 m cap,
            # beyond A*'s 0.57 m cost band).
            costs = astar.CostMap(self.grid, dist=self._plan_distances())
            plan = astar.plan(self.grid, (pose.x, pose.y), goal.xy, costmap=costs)
            self.route = plan.waypoints if plan is not None else None
            self._plan_t, self._plan_goal = t, goal.xy
        return self.route

    def _direct(self, frame, target, dt):
        """Condition 1: today's FollowController on the camera alone."""
        if frame:
            self._direct_target = None
            if target is not None and target.box_range is not None:
                self._direct_target = Target(math.degrees(target.bearing), target.box_range)
        speed, turn = self.direct.update(getattr(self, "_direct_target", None), dt)
        self.command = Command(speed, turn)
        self.status = "following" if getattr(self, "_direct_target", None) else "not seen"
        return self.command

    def _status(self, est, goal):
        if est is None:
            return "waiting for the person"
        kind = goal.kind if goal is not None else "none"
        text = {"follow": "following", "predicted": f"hidden ({est.hidden_by}): going where they should be",
                "trail": "hidden: going to the end of their trail",
                "viewpoint": "lost: searching", "stop": "lost: stopped"}.get(kind, kind)
        if self.selector.mode == "stop":
            text = "search time limit: stopped, click them again"
        if self.reasons:
            text += " [" + ", ".join(self.reasons) + "]"
        return text


# ------------------------------------------------------------------ helpers

def _shifted(scan, offset):
    """The scan seen from the axle: only matters for the leg finder's ranges.
    With a zero offset (the default) the scan itself."""
    if not offset or (offset[0] == 0 and offset[1] == 0):
        return scan
    pts = np.column_stack((scan.ranges * np.cos(scan.angles) + offset[0],
                           scan.ranges * np.sin(scan.angles) + offset[1]))
    from world import Scan
    return Scan(t0=scan.t0, angles=np.arctan2(pts[:, 1], pts[:, 0]),
                ranges=np.hypot(pts[:, 0], pts[:, 1]), strength=scan.strength, stamps=scan.stamps)


def _points(scan, offset):
    p = scan.points()
    if offset and (offset[0] or offset[1]):
        p = p + np.asarray(offset, dtype=float)
    return p


@dataclass
class _Cand:
    """A leg candidate moved into the robot frame at a later pose (legs.LegCandidate's shape)."""
    x: float
    y: float
    legs: int
    width: float

    @property
    def range(self):
        return math.hypot(self.x, self.y)

    @property
    def bearing(self):
        return math.atan2(self.y, self.x)


def _to_robot(pose, xy, c):
    x, y = pose.to_robot(xy)
    return _Cand(float(x), float(y), c.legs, c.width)


# ------------------------------------------------------------- the sim's side

class SimController:
    """The stack behind the sim's controller interface (sim/run_scenes.py):
    step(t, pose, scan, detections, dt) -> Command.

    The sim hands perfect detections with tracker numbers and a likeness
    score instead of camera boxes, so TargetLock's part is played by a small
    rule: keep the number locked on; once it's gone, take only a detection
    that clearly looks like them (likeness >= RELOCK_LIKENESS), as the plan's
    "a clear identity match before following again".
    """
    RELOCK_LIKENESS = 0.7

    def __init__(self, condition=5, config=None, rest_pitch=None):
        cfg = config or sim_config(condition, rest_pitch)
        cfg.condition = condition
        self.stack = Stack(cfg)
        self.track = None
        self.last_pose = None

    def _pick(self, detections):
        mine = [d for d in detections if self.track is not None and d.track_id == self.track]
        if not mine:
            alike = [d for d in detections if d.likeness >= self.RELOCK_LIKENESS]
            mine = sorted(alike, key=lambda d: -d.likeness)[:1]
        if not mine:
            return None, [_sighting(d) for d in detections]
        me = mine[0]
        self.track = me.track_id
        return _sighting(me), [_sighting(d) for d in detections if d is not me]

    def step(self, t, pose, scan, detections, dt):
        self.last_pose = pose
        if scan is not None:
            self.stack._remember_pose(pose)
            self.stack.on_scan(scan)
        frame = detections is not None
        target, others = self._pick(detections) if frame else (None, ())
        return self.stack.update(t, pose, dt, frame=frame, target=target, others=others)

    def estimate(self):
        est = self.stack.estimate
        return None if est is None else est.xy

    def beacon(self, reading):
        """reading: t, bearing (rad, robot frame) and sigma (rad)."""
        if self.last_pose is not None:
            self.stack.beacon(reading.t, self.last_pose, reading.bearing, reading.sigma)


def _sighting(d):
    return Sighting(bearing=d.bearing, box_range=d.range, track_id=d.track_id, likeness=d.likeness)


# The sim's LiDAR (sim/sim_lidar.py MOUNT): 0.23 m above the axle, which is a
# wheel radius (33.5 mm) off the floor. Its blind wedge: 8 deg either side of
# straight back.
SIM_LIDAR_HEIGHT = 0.23 + 0.0335
SIM_REST_PITCH_DEG = -2.8          # the sim robot stands leaning back this much
SIM_MASK = [(math.radians(172.0), math.radians(-172.0))]


def sim_config(condition=5, rest_pitch_deg=None):
    """StackConfig for the sim robot. Its Pose2D pitch is relative to how it
    stands, and it stands leaning back about 2.8 deg, so the scan plane is
    level at a relative pitch of +2.8 deg. Without that, the floor seen
    behind it at rest and while braking stays in the map."""
    rest = SIM_REST_PITCH_DEG if rest_pitch_deg is None else rest_pitch_deg
    return StackConfig(condition=condition, lidar_height=SIM_LIDAR_HEIGHT,
                       level_pitch=math.radians(-rest), lidar_mask=list(SIM_MASK),
                       gate_limits={"scan": 1.0})


def make_controller(condition=5, **kw):
    """The sim controller for an evaluation condition (1-5); see the module doc."""
    return SimController(condition, **kw)
