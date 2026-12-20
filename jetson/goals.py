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

from person import LEGS_SIGMA, MAX_SPEED, SEEN_S
from world import Goal, wrap_angle as _wrap


FOLLOW, PREDICTED, TRAIL, VIEWPOINT, STOP = (
    "follow", "predicted", "trail", "viewpoint", "stop")


def _hidden_by(est):
    h = getattr(est, "hidden_by", None)
    return h if h in ("pedestrian", "structure") else "structure"


class _Pair:
    """Short history of a leg-sized pair in odometry, independent of identity."""

    def __init__(self, stamp, xy):
        self.first = self.stamp = stamp
        self.anchor = self.xy = xy
        self.moved_at = None

    def update(self, stamp, xy):
        self.xy, self.stamp = xy, stamp
        if math.dist(self.anchor, xy) >= 2 * LEGS_SIGMA:
            self.anchor, self.moved_at = xy, stamp

    def stationary(self):
        since = self.first if self.moved_at is None else self.moved_at
        return self.stamp - since >= 2.0   # s in the same place, trial value


def _match_pairs(tracks, stamp, pairs):
    """Match nearest neighbours once per scan. Return only this scan's tracks."""
    tracks[:] = [p for p in tracks if stamp - p.stamp <= 0.5]
    edges = []
    for i, p in enumerate(tracks):
        dt = stamp - p.stamp
        for j, xy in enumerate(pairs):
            d = math.dist(p.xy, xy)
            if 0 < dt and d <= 2 * LEGS_SIGMA + MAX_SPEED * dt:
                edges.append((d, i, j))
    matched = {}
    for _, i, j in sorted(edges):
        p = tracks[i]
        if j not in matched and p.stamp < stamp:
            p.update(stamp, pairs[j])
            matched[j] = p
    for j, xy in enumerate(pairs):
        if j not in matched:
            matched[j] = _Pair(stamp, xy)
            tracks.append(matched[j])
    return list(matched.values())


class _PassLook:
    """Aim the camera only. Neither a pair nor a prediction can restart Follow."""

    MAX_GAP = 0.35      # s, maximum age of a bearing
    MAX_AGE = 3.5       # s for the first look, about a half turn at 60 deg/s
    LEAD_S = 0.5        # s of motion for the initial bearing only, trial value
    BOX_S = 0.6         # s from loss: track 1903 survived this long on Dec 14
    EDGE = math.radians(20)    # trial values for the last confirmed box
    SWEEP = math.radians(12)

    def __init__(self, t, xy):
        self.start = self.stamp = t
        self.origin = self.xy = xy
        self.moving = False
        self.side = 0
        self.box_id = self.box_t = self.box_face = None
        self.walker = None
        self.opposite = 0
        self.opposite_stamp = None
        self.checked = []
        self.pair = None        # the pair an extra look is aimed at
        self.view = []          # (t, someone there) for each frame with the legs in the picture

    def exit_side(self, history, t):
        # Require motion in odometry. A turn of the robot alone can push a
        # stationary person's box right out of the picture.
        if len(history) < 3:
            return
        when, tid, face, angle = history[-1]
        side = 1 if angle > 0 else -1
        if (t - when <= 0.2 and abs(angle) >= self.EDGE
                and side * _wrap(face - history[0][2]) >= self.SWEEP):
            self.side = side
            self.box_id, self.box_t, self.box_face = tid, when, face

    def observe_box(self, t, robot, others, lost):
        # A clipped box can outlive the appearance lock. Only extend an
        # unbroken track on the same side, and never give it to the filter.
        if self.box_id is None or t - lost > self.BOX_S or t - self.box_t > 0.2:
            return
        for o in others:
            if o.track_id == self.box_id and self.side * o.bearing >= self.EDGE:
                face = _wrap(robot.heading + o.bearing)
                if abs(_wrap(face - self.box_face)) <= math.radians(30):
                    self.box_t, self.box_face = t, face
                    return
        self.box_id = None

    def observe(self, stamp, pairs):
        dt = stamp - self.stamp
        if self.checked or not 0 < dt <= 0.8 or stamp - self.start > self.MAX_AGE:
            return
        # Allow a short blind wedge. A walker may turn in any direction.
        reach = (0.20 if self.moving else 0.35) + MAX_SPEED * dt
        near = [p for p in pairs if not p.stationary() and math.dist(p.xy, self.xy) <= reach]
        if len(near) != 1 or near[0].moved_at is None:
            self.opposite = 0
            return
        if self.walker is not near[0] or dt > 0.2:
            self.opposite = 0
        self.walker = near[0]
        self.xy, self.stamp = near[0].xy, stamp
        self.moving = True

    def face(self, robot, t):
        if self.checked or not self.moving or t - self.start > self.MAX_AGE:
            return None
        if not 0 <= t - self.stamp <= self.MAX_GAP:
            return None
        dx, dy = self.xy[0] - robot.x, self.xy[1] - robot.y
        if math.hypot(dx, dy) < 0.30:  # frame returns at 0.15-0.28 m on the robot
            return None
        return math.atan2(dy, dx)

    def direction(self, robot, t):
        hint = self.face(robot, t)
        if not self.side:
            return hint
        if hint is not None and self.side * _wrap(hint - robot.heading) < 0:
            # Three distinct scans of the same moving pair can overturn the exit.
            if self.stamp != self.opposite_stamp:
                self.opposite_stamp = self.stamp
                self.opposite += 1
            if self.opposite >= 3:
                self.side = 0
                return hint
            # Pause briefly while the same pair crosses the centre.
            return robot.heading
        else:
            self.opposite = 0
        if self.box_t == t:
            return self.box_face
        if hint is not None:
            return hint
        # Keep turning through an empty view instead of slowing to centre
        # the last scan after it has gone stale.
        return _wrap(robot.heading + self.side * GoalSelector.SPIN_LEAD)

    def aim(self):
        """Where the legs being looked at are: the pair of an extra look, or
        the walker the first look follows. None while no look is at legs."""
        if self.pair is not None:
            return self.pair.xy
        return self.xy if self.moving and not self.checked else None

    def next_face(self, tracks, robot, t, face):
        if self.side:
            return None   # keep sweeping past unrelated pairs on a clear exit
        # Check at most two other directions before the uninterrupted sweep.
        self.checked.append(face)
        if len(self.checked) > 2:
            return None
        options = []
        for p in tracks:
            if not 0 <= t - p.stamp <= self.MAX_GAP or p.first == p.stamp:
                continue
            dx, dy = p.xy[0] - robot.x, p.xy[1] - robot.y
            angle = math.atan2(dy, dx)
            if math.hypot(dx, dy) < 0.30 or any(
                    abs(_wrap(angle - a)) < math.radians(40) for a in self.checked):
                continue
            distance = math.dist(p.xy, self.origin)
            if distance > 0.35 + MAX_SPEED * (p.stamp - self.start):
                continue
            # Prefer recent movers, including someone who just stopped.
            # Leave persistently static returns to the normal sweep.
            if not p.stationary():
                options.append((p.moved_at is None, distance, angle, p))
        if not options:
            return None
        _, _, angle, self.pair = min(options, key=lambda o: o[:2])
        self.view = []
        return angle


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
    SIDE_MIN_ANGLE = math.radians(10)     # their last bearing this far off the heading tells which
                                          # edge of the picture they left by (robot, 2026-12-13)
    LOOK_DWELL_S = 1.0              # ... holding each look this long
    SPIN_LEAD = math.radians(90)    # lost up close: after the first look, turn round in one go. The
                                    # look leads the heading by this, so the stack turns at its 60 deg/s
                                    # cap (HOLD_TURN_GAIN 2 x 1.57 rad) and stops for whoever it sees
    LOOK_TIMEOUT_S = 3.0            # ... and skipping a look it can't turn to in this long
    # A look at LiDAR legs ends when the camera has answered for them. Their
    # bearing counts once it is NEAR_LOOK_ANGLE inside the picture (15 deg
    # in from the nominal edge: boxes there are cut off, and the picture
    # lags the turn by up to 12 deg at 6 Hz).
    EMPTY_FRAMES = 4                # nobody there in this many frames in a row ...
    EMPTY_S = 0.3                   # ... over this long: YOLO misses a box now and then
    OTHER_FRAMES = 6                # someone there in this many frames, and the lock didn't take them ...
    OTHER_S = 0.5                   # ... over at least this long. The lock learns only from frames
                                    # with their box: in six it takes a new number scoring 0.63
                                    # (TargetLock EVIDENCE 0.6, ACCEPT 0.6), at once if 0.75
    PERSON_HALF_WIDTH = 0.3         # m: a box this far either side of the legs is at them ...
    BEARING_SLACK = math.radians(8)  # ... plus this for the unmeasured camera-to-LiDAR offset
    TRAIL_SPAN = 0.4           # m of trail that gives their heading at loss
    TRAIL_JUMP_SPEED = 2.5     # m/s: a trail step faster than this is a bad estimate, not walking
    TURN_DISAGREE = math.radians(45)  # trail vs filter heading: past this, trust the trail
    SEARCH_LIMIT_S = 90.0      # from losing them to giving up (30 s stopped too soon on the robot, 2026-12-14)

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
        self.spin = None           # (last heading, turned so far) while turning round
        self.pass_look = None
        self.boxes = []            # recent confirmed bearings in odometry
        self.pairs = []
        self.pair_stamp = -math.inf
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

    def observe_pairs(self, stamp, pairs):
        if stamp <= self.pair_stamp:
            return
        self.pair_stamp = stamp
        current = _match_pairs(self.pairs, stamp, pairs)
        if self.pass_look is not None:
            self.pass_look.observe(stamp, current)

    def observe_frame(self, t, robot, others, target=None):
        """A camera frame: others are the boxes (Sightings, robot frame) the
        lock did not take as them; target is theirs, or None."""
        if target is not None:
            tid = target.track_id
            self.boxes = [b for b in self.boxes if b[1] == tid and t - b[0] <= 0.4]
            if tid is not None:
                self.boxes.append((t, tid, _wrap(robot.heading + target.bearing), target.bearing))
        pl = self.pass_look
        if pl is not None and target is None:
            pl.observe_box(t, robot, others, self.lost_at[0])
        if pl is None or self.looks is None:
            return
        if target is not None:
            pl.view = []        # found: update() turns to them, the legs need no answer
            return
        xy = pl.aim()
        if xy is None:
            return
        dx, dy = xy[0] - robot.x, xy[1] - robot.y
        bearing = _wrap(math.atan2(dy, dx) - robot.heading)
        if abs(bearing) > self.NEAR_LOOK_ANGLE:
            pl.view = []        # the camera must see them continuously
            return
        width = math.atan2(self.PERSON_HALF_WIDTH, max(math.hypot(dx, dy), 0.3)) + self.BEARING_SLACK
        pl.view.append((t, any(abs(_wrap(o.bearing - bearing)) <= width for o in others)))

    def _legs_answered(self, t):
        """The camera has looked at the legs: nobody there, or someone the
        lock didn't take as them."""
        view = self.pass_look.view
        empty = 0
        for when, someone in reversed(view):
            if someone:
                break
            empty, since = empty + 1, when
        if empty >= self.EMPTY_FRAMES and t - since >= self.EMPTY_S:
            return True
        someone = [when for when, there in view if there]
        return len(someone) >= self.OTHER_FRAMES and t - someone[0] >= self.OTHER_S

    def lose_nearby(self, est, robot, t):
        """Their box left the picture up close. Look ahead along their last
        motion, then check fresh pairs before the full turn.
        Only a steady sighting lets it follow again. With the full turn done
        and no sighting they have left: the frontier search takes over, as
        after a loss farther off, and the tracker's hold stays on, so it never
        drives after a prediction or unidentified legs."""
        x, y = est.xy
        face = math.atan2(y - robot.y, x - robot.x)
        # Read the filter before the close-loss hold zeros its velocity.
        # Never use this point as a drive goal or a gate on later scans.
        vx, vy = est.mean[2:4]
        speed = math.hypot(vx, vy)
        fresh = self.last_visual is None or t - self.last_visual <= SEEN_S
        if (fresh and self._pos_std(est) <= self.PREDICT_MAX_STD
                and 2 * LEGS_SIGMA <= speed * _PassLook.LEAD_S and speed <= MAX_SPEED):
            dx = x + vx * _PassLook.LEAD_S - robot.x
            dy = y + vy * _PassLook.LEAD_S - robot.y
            if math.hypot(dx, dy) > 1e-3:
                face = math.atan2(dy, dx)
        self.pass_look = _PassLook(self.last_visual if self.last_visual is not None else t, est.xy)
        self.pass_look.exit_side(self.boxes, t)
        side = self.pass_look.side
        if side and side * _wrap(face - robot.heading) < self.NEAR_LOOK_ANGLE:
            face = _wrap(robot.heading + side * self.NEAR_LOOK_ANGLE)
        self.lost_at = (t, robot.x, robot.y, face)
        self.look_side = -1 if _wrap(face - robot.heading) <= -self.SIDE_MIN_ANGLE else 1
        self.look_here = True
        self.looks, self.seen_since, self.last_point, self.spin = None, None, None, None
        self._set(VIEWPOINT, t)

    def _spin(self, robot, x, y):
        """Turn round once from where the first look ended, toward look_side."""
        last, turned = self.spin
        turned += self.look_side * _wrap(robot.heading - last)
        self.spin = (robot.heading, turned)
        if turned >= 2 * math.pi:
            self.looks_done = True
            return Goal(VIEWPOINT, x, y, robot.heading)
        return Goal(VIEWPOINT, x, y, _wrap(robot.heading + self.look_side * self.SPIN_LEAD))

    def _simple_search(self, est, robot, t):
        """Stage 3: go to the last-seen point, face their way, look +-90 deg."""
        _, lx, ly, travel = self.lost_at
        if self.look_here:
            lx, ly = robot.x, robot.y
        face = travel if travel is not None else math.atan2(ly - robot.y, lx - robot.x)
        # Issue the predicted look first. Subsequent scans can redirect it
        # without continuously resetting the dwell and timeout clocks.
        if self.pass_look is not None and self.looks is not None:
            pl = self.pass_look
            side = pl.side
            hint = pl.direction(robot, t)
            if hint is not None:
                if side and not pl.side:
                    self.look_side = -side
                self._redirect(hint)
                if abs(_wrap(robot.heading - hint)) >= math.radians(15):
                    self.look_since = None
        if math.hypot(robot.x - lx, robot.y - ly) > self.ARRIVE_RADIUS and self.looks is None:
            return Goal(VIEWPOINT, lx, ly, face)
        if self.looks is None:
            if self.look_here:
                turns = ()          # then one continuous turn round (_spin)
            else:
                # A fresh leg track can suggest which way to look at the corner.
                if est.seen:
                    x, y = est.xy
                    face = math.atan2(y - robot.y, x - robot.x)
                turns = (self.LOOK_ANGLE, -self.LOOK_ANGLE)
            self.looks = [face] + [_wrap(face + a) for a in turns]
            self.look_since, self.look_start = None, t
        if self.spin is not None:
            return self._spin(robot, lx, ly)
        if self.look_since is None and abs(_wrap(robot.heading - self.looks[0])) < math.radians(15):
            self.look_since = t
        looked = self.look_since is not None and t - self.look_since >= self.LOOK_DWELL_S
        if self.pass_look is not None and self._legs_answered(t):
            looked = True
        if looked or t - self.look_start >= self.LOOK_TIMEOUT_S:
            if self.pass_look is not None:
                other = self.pass_look.next_face(self.pairs, robot, t, self.looks[0])
                if other is not None:
                    self._redirect(other)
                    self.look_since, self.look_start = None, t
                    return Goal(VIEWPOINT, lx, ly, other)
                self.pass_look = None
            if len(self.looks) > 1:
                self.looks.pop(0)
                self.look_since, self.look_start = None, t
            elif self.look_here:
                self.spin = (robot.heading, 0.0)
                return self._spin(robot, lx, ly)
            else:
                self.looks_done = True
        return Goal(VIEWPOINT, lx, ly, self.looks[0])

    def _redirect(self, face):
        # Rotate the remaining sweep with the first look to preserve coverage.
        turn = _wrap(face - self.looks[0])
        self.looks = [_wrap(a + turn) for a in self.looks]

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
                self.pass_look = None
                self.lost_at, self.looks, self.looks_done, self.spin = None, None, False, None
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
            # A glimpse takes priority, but keep the pair until confirmed
            # in case the box slips out of the picture again.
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
