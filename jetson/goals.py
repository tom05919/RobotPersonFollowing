"""Goal selector: where the person probably is -> where the robot should go.

Method section 6 of docs/superpowers/specs/2026-12-02-beacon-free-following-
and-search-plan.md. The selector chooses a destination for the controller:

    follow     the person is seen: a set point FOLLOW_DISTANCE short of them
    predicted  hidden: the Kalman filter's prediction (a passing pedestrian,
               or a structure while the prediction is still tight)
    trail      hidden by a structure, prediction run out: the last point on
               their trail, facing the way they were going
    viewpoint  lost: simple search (stage 3: go to where they were last seen
               and look ahead and +-90 deg), then, with a map, RPF-Search's
               frontier viewpoints (search.py, stage 5)
    stop       the search time limit ran out; the page should say so

Hysteresis: leaving `follow` needs the person unseen for LOST_GRACE_S, coming
back to `follow` from any search mode needs camera sightings over REACQUIRE_S, and
each mode is held at least MIN_HOLD_S before the next downgrade.

No camera, map code or threads in here: inputs are the shared types from
jetson/world.py (W0): PersonEstimate, Pose2D, Grid in; Goal out.
"""
import math

from person import SEEN_S
from world import Goal, wrap_angle as _wrap


FOLLOW, PREDICTED, TRAIL, VIEWPOINT, STOP = (
    "follow", "predicted", "trail", "viewpoint", "stop")


def _hidden_by(est):
    h = getattr(est, "hidden_by", None)
    return h if h in ("pedestrian", "structure") else "structure"


class GoalSelector:
    FOLLOW_DISTANCE = 1.2      # m, the gap kept. Was 0.5 (as FollowController): closer than about
                               # 0.8 m only their legs are in the picture, where looks tell people
                               # apart worst (robot, 2026-12-11). follow_person.py --follow-distance
    GOAL_SPEED = 1.5           # m/s: the follow set point moves no faster than this (a brisk walk),
                               # so an estimate that jumps (a wrong range) doesn't throw the robot
    LOST_GRACE_S = 0.3         # unseen this long before leaving follow (a missed frame isn't a loss)
    REACQUIRE_S = 0.4          # seen this long before following again (identity settles)
    MIN_HOLD_S = 0.5           # each search mode is held at least this long
    PREDICT_MAX_S = 3.0        # structure: trust the constant-velocity prediction this long ...
    PREDICT_MAX_STD = 0.6      # ... and only while its position std (m) is under this
    PEDESTRIAN_MAX_S = 4.0     # a passing pedestrian hides them at most this long
    ARRIVE_RADIUS = 0.3        # m: a goal counts as reached inside this
    LOOK_ANGLE = math.radians(90)   # simple search looks this far each side ...
    NEAR_LOOK_ANGLE = math.radians(35)   # keep the last bearing inside the nominal 100 deg camera view
    ROUND_LOOK_ANGLE = math.radians(120)  # lost up close: then on round, at this and half a turn, so
                                          # the 100 deg view has passed over the whole circle
    SIDE_MIN_ANGLE = math.radians(10)     # their last bearing this far off the heading tells which
                                          # edge of the picture they left by (robot, 2026-12-13)
    LOOK_DWELL_S = 1.0              # ... holding each look this long
    LOOK_TIMEOUT_S = 3.0            # ... and skipping a look it can't turn to in this long
    TRAIL_SPAN = 0.4           # m of trail that gives their heading at loss
    TRAIL_JUMP_SPEED = 2.5     # m/s: a trail step faster than this is a bad estimate, not walking
    TURN_DISAGREE = math.radians(45)  # trail vs filter heading: past this, trust the trail
    SEARCH_LIMIT_S = 30.0      # from losing them to giving up

    def __init__(self, searcher=None):
        """searcher: optional object with choose(grid, est, robot, t, lost) ->
        (x, y, face) or None, e.g. search.FrontierSearch. Without one, or
        without a grid, the viewpoint is simple search."""
        self.searcher = searcher
        self.reset()

    def reset(self):
        self.mode = None
        self.mode_since = None
        self.last_visual = None   # last camera confirmation, independent of leg updates
        self.seen_since = None
        self.unseen_since = None
        self.lost_at = None        # (t, x, y, heading of travel) when they were last seen
        self.looks = None          # simple-search look headings still to do
        self.look_since = None     # when the robot came to face the current look
        self.look_start = None     # when the current look was asked for
        self.looks_done = False
        self.look_here = False     # lost within the gap: look all the way round before any search
        self.look_side = 1         # ... turning this way: +1 left, -1 right
        self.last_point = None     # (t, x, y) of the last follow set point

    # ---- helpers -------------------------------------------------------
    def _set(self, mode, t):
        if mode != self.mode:
            self.mode, self.mode_since = mode, t

    def _held(self, t):
        return self.mode_since is None or t - self.mode_since >= self.MIN_HOLD_S

    def _follow_point(self, est, robot, t):
        # Velocity is useful for search, but even a small heading error
        # swings a 1.2 m offset sideways. Always approach on the sight line.
        px, py = est.xy
        dx, dy = px - robot.x, py - robot.y
        d = math.hypot(dx, dy)
        face = math.atan2(dy, dx) if d > 1e-6 else robot.heading
        if d <= self.FOLLOW_DISTANCE:
            self.last_point = (t, robot.x, robot.y)
            return Goal(FOLLOW, robot.x, robot.y, face)
        gx = px - self.FOLLOW_DISTANCE * dx / d
        gy = py - self.FOLLOW_DISTANCE * dy / d
        if self.last_point is not None and t > self.last_point[0]:
            lt, lx, ly = self.last_point
            step, most = math.hypot(gx - lx, gy - ly), self.GOAL_SPEED * (t - lt)
            if step > most:
                gx, gy = lx + (gx - lx) * most / step, ly + (gy - ly) * most / step
        self.last_point = (t, gx, gy)
        return Goal(FOLLOW, gx, gy, face)

    @staticmethod
    def _pos_std(est):
        c = est.cov
        return math.sqrt(max(0.0, (float(c[0][0]) + float(c[1][1])) / 2))

    def _trail_heading(self, trail):
        """Heading of their last TRAIL_SPAN metres of path, or None.

        Adds up the trail's steps, newest first, skipping any step faster than
        TRAIL_JUMP_SPEED: a wrong range (a leg cluster picked on a door jamb)
        makes the estimate, and so the trail, jump sideways."""
        dx = dy = walked = 0.0
        for i in range(len(trail) - 1, 0, -1):
            t1, x1, y1 = _xy(trail[i])
            t0, x0, y0 = _xy(trail[i - 1])
            step = math.hypot(x1 - x0, y1 - y0)
            if step > self.TRAIL_JUMP_SPEED * max(t1 - t0, 1e-3):
                continue
            dx, dy, walked = dx + x1 - x0, dy + y1 - y0, walked + step
            if walked >= self.TRAIL_SPAN:
                break
        if math.hypot(dx, dy) < 1e-3:
            return None
        return math.atan2(dy, dx)

    def _remember_lost(self, est, t):
        """Where they were and which way they were going. The filter's
        velocity lags a turn (it still points down the hallway a second after
        they step through a door), so when the trail's last stretch disagrees
        with it by more than TURN_DISAGREE, the trail wins."""
        px, py, vx, vy = (float(v) for v in est.mean[:4])
        travel = math.atan2(vy, vx) if math.hypot(vx, vy) > 0.05 else None
        by_trail = self._trail_heading(getattr(est, "trail", None) or [])
        if by_trail is not None and (
                travel is None or abs(_wrap(by_trail - travel)) > self.TURN_DISAGREE):
            travel = by_trail
        self.lost_at = (t, px, py, travel)

    def _trail_goal(self, est):
        trail = getattr(est, "trail", None) or []
        _, lx, ly, travel = self.lost_at
        if trail:
            _, lx, ly = _xy(trail[-1])
        return Goal(TRAIL, lx, ly, travel)

    def lose_nearby(self, est, robot, t):
        """Their box left the picture up close. Look where it went, then on
        round a full turn, starting with the side it left by: someone who
        walked past the robot is beside or behind it (robot, 2026-12-13).
        Only a steady sighting lets it follow again. With the full turn done
        and no sighting they have left: the frontier search takes over, as
        after a loss farther off, and the tracker's hold stays on, so it never
        drives after a prediction or unidentified legs."""
        x, y = est.xy
        face = math.atan2(y - robot.y, x - robot.x)
        self.lost_at = (t, robot.x, robot.y, face)
        self.look_side = -1 if _wrap(face - robot.heading) <= -self.SIDE_MIN_ANGLE else 1
        self.look_here = True
        self.looks, self.seen_since, self.last_point = None, None, None
        self._set(VIEWPOINT, t)

    def _simple_search(self, est, robot, t):
        """Stage 3: go to the last-seen point, face their way, look +-90 deg."""
        _, lx, ly, travel = self.lost_at
        if self.look_here:
            lx, ly = robot.x, robot.y
        face = travel if travel is not None else math.atan2(ly - robot.y, lx - robot.x)
        if math.hypot(robot.x - lx, robot.y - ly) > self.ARRIVE_RADIUS and self.looks is None:
            return Goal(VIEWPOINT, lx, ly, face)
        if self.looks is None:
            if self.look_here:
                near, on = self.look_side * self.NEAR_LOOK_ANGLE, self.look_side * self.ROUND_LOOK_ANGLE
                turns = (near, on, math.pi, -on, -near)      # one way round, never doubling back
            else:
                # A fresh leg track can suggest which way to look at the corner.
                if est.seen:
                    x, y = est.xy
                    face = math.atan2(y - robot.y, x - robot.x)
                turns = (self.LOOK_ANGLE, -self.LOOK_ANGLE)
            self.looks = [face] + [_wrap(face + a) for a in turns]
            self.look_since, self.look_start = None, t
        if self.look_since is None and abs(_wrap(robot.heading - self.looks[0])) < math.radians(15):
            self.look_since = t
        looked = self.look_since is not None and t - self.look_since >= self.LOOK_DWELL_S
        if looked or t - self.look_start >= self.LOOK_TIMEOUT_S:
            if len(self.looks) > 1:
                self.looks.pop(0)
                self.look_since, self.look_start = None, t
            else:
                self.looks_done = True
        return Goal(VIEWPOINT, lx, ly, self.looks[0])

    # ---- the step ------------------------------------------------------
    def update(self, est, robot, t, grid=None, *, visual=True):
        """est: PersonEstimate or None (no one clicked). robot: Pose2D.
        visual: this update includes the target's camera box. Legs alone
        can refine a prediction, but cannot confirm who it is."""
        if est is None:
            self.reset()
            return None

        if visual and est.seen:
            self.last_visual = t
        seen = est.seen and self.last_visual is not None and t - self.last_visual <= SEEN_S
        if seen:
            self.unseen_since = None
            if self.seen_since is None:
                self.seen_since = t
        else:
            self.seen_since = None
            if self.unseen_since is None:
                self.unseen_since = t

        # Allow brief dropouts during Follow. Only a fresh camera box
        # can end search, even when LiDAR keeps the estimate current.
        if seen and (self.mode in (None, FOLLOW)
                     or (visual and t - self.seen_since >= self.REACQUIRE_S)):
            if self.mode != FOLLOW:
                self.lost_at, self.looks, self.looks_done = None, None, False
                self.look_here, self.last_point = False, None
            self._set(FOLLOW, t)
            self._remember_lost(est, t)        # kept fresh while seen
            return self._follow_point(est, robot, t)

        if self.mode in (None, FOLLOW):
            if self.mode == FOLLOW and t - self.unseen_since < self.LOST_GRACE_S:
                return self._follow_point(est, robot, t)
            if self.lost_at is None:
                self._remember_lost(est, t)
            # A precise leg track through an occlusion may be a post. Go
            # to the last camera fix instead of driving after those legs.
            self._set(TRAIL if est.seen else PREDICTED, t)

        if self.mode == STOP:
            return Goal(STOP, robot.x, robot.y, None)
        lost_t = self.lost_at[0]
        hidden_for = t - lost_t
        if hidden_for >= self.SEARCH_LIMIT_S:
            self._set(STOP, t)
            return Goal(STOP, robot.x, robot.y, None)
        if self.look_here and seen:
            # A glimpse, not yet REACQUIRE_S of them: stop and face it.
            x, y = est.xy
            return Goal(VIEWPOINT, robot.x, robot.y, math.atan2(y - robot.y, x - robot.x))

        # Work down the ladder: predicted -> trail -> viewpoint. Never back up
        # it while hidden; only being seen again resets it. (Lost up close the
        # mode is already viewpoint: look round from here, then search.)
        want = self.mode
        if self.mode == PREDICTED:
            if _hidden_by(est) == "pedestrian":
                if hidden_for >= self.PEDESTRIAN_MAX_S:
                    want = TRAIL
            elif hidden_for >= self.PREDICT_MAX_S or self._pos_std(est) > self.PREDICT_MAX_STD:
                want = TRAIL
        if self.mode == TRAIL:
            g = self._trail_goal(est)
            if math.hypot(robot.x - g.x, robot.y - g.y) <= self.ARRIVE_RADIUS:
                want = VIEWPOINT
        if want != self.mode and self._held(t):
            self._set(want, t)

        if self.mode == PREDICTED:
            px, py, vx, vy = (float(v) for v in est.mean[:4])
            face = math.atan2(py - robot.y, px - robot.x)
            return Goal(PREDICTED, px, py, face)
        if self.mode == TRAIL:
            return self._trail_goal(est)

        # Look round where they were last seen first (stage 3), then hand
        # over to the frontier search: the door they stepped through is
        # usually right there.
        if self.searcher is not None and grid is not None and self.looks_done:
            pick = self.searcher.choose(grid, est, robot, t, self.lost_at)
            if pick is not None:
                x, y, face = pick
                return Goal(VIEWPOINT, x, y, face)
        return self._simple_search(est, robot, t)


def _xy(p):
    """A trail entry: (t, x, y) tuple, or an object with t/x/y."""
    if hasattr(p, "x"):
        return getattr(p, "t", 0.0), p.x, p.y
    return p[0], p[1], p[2]
