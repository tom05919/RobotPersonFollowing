"""RMP navigation: where to go -> speed and turn rate (workstream W6).

A 2D reimplementation of the Waverider-style Riemannian Motion Policies that
ETH's leader follower runs (arXiv 2410.00572, 2405.13617). Every policy asks
for an acceleration of one *control point* 15-20 cm ahead of the axle, with
a metric (a weighting matrix) saying in which directions it cares. They are
pulled back to that point and blended, RMPflow's resolve step:

    a = (sum_i J_i' M_i J_i)^+  sum_i J_i' M_i a_i

The blended acceleration is integrated into a velocity of the point. A point
ahead of the axle can move in any direction even though the robot can't move
sideways: its velocity is v along the heading plus omega * L across it, so
speed and turn rate come straight back out. Speed then goes through the same
speed-up and braking limits as `follow.py`'s FollowController.

Policies (plan, Method 7):
  1. goal: pull toward a point ~0.5 m along the A* route (or the goal);
  2. static obstacles: push away, from the grid's distance field, applied at
     the control point and at the axle (the body);
  3. moving people: push away, by relative velocity, the followed person
     included with a short reach so the 0.5 m set point stays reachable;
  4. face: turn toward the person (or the goal's `face` heading).

Like `follow.py`, there's no camera, serial port or thread in here, so it
runs the same in unit tests, the sim and on the Jetson.

Inputs and output are `world.py` types (Pose2D, Goal, PersonEstimate, Grid,
Command). See RMPNavigator.update.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from follow import FollowController
from world import MAX_SPEED_MPS, Command, wrap_angle


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


_wrap = wrap_angle


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


# --- inputs ---------------------------------------------------------------

@dataclass
class Mover:
    """A moving obstacle (a person) in the odometry frame."""
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.15    # m, a pair of legs
    target: bool = False    # the person being followed


class DistanceField:
    """Distance (m) to the nearest occupied cell, with bilinear lookup.

    `dist[i, j]` is the distance at the centre of cell row i (y), column j (x);
    `origin` is the (x, y) of the grid's lower-left corner, `res` the cell
    size in metres. Outside the grid it reports `far` with no gradient.
    """
    def __init__(self, dist, origin, res, far=10.0):
        self.dist = np.asarray(dist, dtype=float)
        self.dist = np.where(np.isfinite(self.dist), self.dist, far)   # no obstacle -> far
        self.x0, self.y0 = float(origin[0]), float(origin[1])
        self.res = float(res)
        self.far = far

    @classmethod
    def from_grid(cls, grid, unknown_is_obstacle=False):
        """From a world.Grid (origin = corner of cell (0, 0), [row=y, col=x]).

        Unknown cells aren't obstacles by default: the plan has A* keep the
        route on seen-free cells, and a wall of unknown all round the map's
        edge would push the robot about for nothing.
        """
        return cls(grid.distance_field(unknown_is_obstacle), grid.origin, grid.res)

    def _at(self, x, y):
        fx = (x - self.x0) / self.res - 0.5
        fy = (y - self.y0) / self.res - 0.5
        rows, cols = self.dist.shape
        if not (0 <= fx <= cols - 1 and 0 <= fy <= rows - 1):
            return None
        j = min(int(fx), cols - 2) if cols > 1 else 0
        i = min(int(fy), rows - 2) if rows > 1 else 0
        tx, ty = fx - j, fy - i
        d = self.dist
        j1, i1 = min(j + 1, cols - 1), min(i + 1, rows - 1)
        return ((1 - tx) * (1 - ty) * d[i, j] + tx * (1 - ty) * d[i, j1]
                + (1 - tx) * ty * d[i1, j] + tx * ty * d[i1, j1])

    def query(self, x, y):
        """(distance, d/dx, d/dy) at (x, y)."""
        d = self._at(x, y)
        if d is None:
            return self.far, 0.0, 0.0
        h = self.res * 0.5
        dxp, dxm = self._at(x + h, y), self._at(x - h, y)
        dyp, dym = self._at(x, y + h), self._at(x, y - h)
        gx = 0.0 if dxp is None or dxm is None else (dxp - dxm) / (2 * h)
        gy = 0.0 if dyp is None or dym is None else (dyp - dym) / (2 * h)
        return float(d), gx, gy


def carrot(route, p, lookahead):
    """The point `lookahead` metres along `route` past the point nearest `p`.

    Returns (carrot_xy, remaining) where remaining is the route length left
    from the nearest point to the end (for slowing down at the goal).
    """
    pts = np.asarray(route, dtype=float).reshape(-1, 2)
    p = np.asarray(p, dtype=float)
    if len(pts) == 1:
        return pts[0], float(np.linalg.norm(pts[0] - p))
    best = (math.inf, 0, 0.0)
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 == 0 else _clamp(float((p - a) @ ab) / L2, 0.0, 1.0)
        dist = float(np.linalg.norm(a + t * ab - p))
        if dist < best[0]:
            best = (dist, k, t)
    _, k, t = best
    seg_len = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    remaining = (1 - t) * seg_len[k] + sum(seg_len[k + 1:])
    left = lookahead
    pos, i = pts[k] + t * (pts[k + 1] - pts[k]), k
    while i < len(pts) - 1:
        to_end = float(np.linalg.norm(pts[i + 1] - pos))
        if to_end >= left:
            return pos + (pts[i + 1] - pos) * (left / to_end), remaining
        left -= to_end
        pos, i = pts[i + 1], i + 1
    return pts[-1], remaining


# --- the navigator --------------------------------------------------------

@dataclass
class RMPParams:
    L: float = 0.18             # m, control point ahead of the axle
    # goal
    lookahead: float = 0.5      # m along the A* route
    goal_gain: float = 3.0      # 1/s, how fast the point's velocity tracks the wanted one
    slow_radius: float = 0.96   # m, wanted speed ramps down inside this (0.6 when max_speed
                                #   was 0.5: the same speed at each distance from the goal)
    goal_weight: float = 1.0
    # body
    point_radius: float = 0.05  # m, keep the virtual point itself off walls
    body_radius: float = 0.12   # m, around the axle (wheels and half-width)
    # static obstacles (RMPflow collision policy)
    obs_reach: float = 0.6      # m of clearance where the push starts
    obs_push: float = 4.0       # m/s^2 at zero clearance
    obs_push_len: float = 0.12  # m, decay of the push
    obs_damp: float = 3.0
    obs_damp_len: float = 0.15
    obs_weight: float = 4.0
    # moving people
    ped_reach: float = 1.28     # 0.8 and 0.2 below when max_speed was 0.5: the same time to
    ped_push: float = 3.0       #   react. Without it a pedestrian crossing 1.6 m ahead was
    ped_push_len: float = 0.32  #   passed 7 cm clear at 0.8 m/s (test_rmp), 23 cm with it
    ped_damp: float = 2.0
    ped_damp_len: float = 0.2
    ped_weight: float = 3.0
    ped_steer_speed: float = 0.15  # m/s: steering round someone (at the control point) fades in up
                                   # to this forward speed. Turning on the spot moves no part of the
                                   # robot out of their way; it only turns the camera off the person
    target_reach: float = 0.12  # the followed person: only a last-moment push
    # face
    face_gain: float = 2.0      # 1/s, wanted turn rate per radian off
    face_track: float = 4.0     # 1/s, how fast lateral velocity tracks that
    arrive_radius: float = 0.25 # m, axle to goal: inside, facing takes over steering
    arrive_blend: float = 0.05  # m over which it hands over (short, or the two can stall)
    face_weight: float = 3.0
    face_far_weight: float = 0.02  # farther out: a nudge only, so it never stalls the goal
    detour_face_weight: float = 0.5  # keep the person in view while leaving room to steer around obstacles
    # leftovers
    damp_weight: float = 0.02   # keeps the blend well-posed when little is active
    damp_gain: float = 1.0
    reverse_range: float = 0.6  # m: farther goals behind are turned to, not reversed to
    turn_gain: float = 2.0      # rad/s per rad when turning to a goal behind
    # limits: the firmware's top speed, the rest from follow.py
    max_speed: float = MAX_SPEED_MPS
    max_reverse: float = FollowController.MAX_REVERSE
    max_turn_dps: float = FollowController.MAX_TURN
    accel: float = FollowController.ACCEL
    brake: float = FollowController.BRAKE


def limit_speed(v, wanted, dt, accel, brake):
    """FollowController's speed-up and braking limiter (follow.py), standalone."""
    if v != 0 and (v * wanted < 0 or abs(wanted) < abs(v)):
        floor = wanted if v * wanted > 0 else 0.0
        return v - math.copysign(min(abs(v - floor), brake * dt), v)
    step = accel * dt
    return v + _clamp(wanted - v, -step, step)


@dataclass
class _Blend:
    M: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    F: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def add(self, metric, accel, J=None):
        """Pull back a task-space RMP (metric, accel) through Jacobian J."""
        if J is None:
            self.M += metric
            self.F += metric @ accel
        else:
            JtM = J.T @ metric
            self.M += JtM @ J
            self.F += JtM @ accel

    def add_1d(self, m, a, j):
        """A scalar RMP on coordinate x with dx = j . dp."""
        if m <= 0:
            return
        self.M += m * np.outer(j, j)
        self.F += m * a * j

    def solve(self):
        return np.linalg.pinv(self.M) @ self.F


def collision_rmp(x, xd, reach, push, push_len, damp, damp_len, weight):
    """RMPflow's 1D collision-avoidance policy on clearance x.

    Returns (metric, acceleration). The push grows as clearance shrinks; the
    damping only acts while closing in (xd < 0); the metric fades to zero at
    `reach` and grows without bound near contact.
    """
    if x >= reach:
        return 0.0, 0.0
    xc = max(x, 1e-3)
    closing = 1.0 - _sigmoid(xd / 0.05)     # ~1 when approaching, ~0 when leaving
    a = push * math.exp(-xc / push_len) - closing * damp / (xc / damp_len + 0.1) * xd
    w = (1.0 - x / reach) ** 2 / (xc / reach)
    m = weight * w * (0.1 + 0.9 * closing)
    return m, a


class RMPNavigator:
    """Blends the four policies each cycle into a Command (m/s, deg/s)."""

    def __init__(self, params=None):
        self.p = params or RMPParams()
        self.reset()

    def reset(self):
        self.speed = 0.0          # m/s, after the limiter
        self.omega = 0.0          # rad/s
        self.last = {}            # what each term asked for, for the top-down view

    # geometry
    def _frames(self, heading):
        u = np.array([math.cos(heading), math.sin(heading)])    # along
        n = np.array([-u[1], u[0]])                               # left
        return u, n

    def update(self, pose, goal, dt, route=None, field=None, people=(), person=None, params=None):
        """One navigation cycle.

        pose:   current robot pose (x, y, heading) in the odometry frame.
        goal:   Goal (kind, x, y, face) or None. kind 'stop' or None brakes.
        route:  A* waypoints [(x, y), ...] ending at the goal, or None to go
                straight at it.
        field:  DistanceField (or anything with query(x, y) -> (d, gx, gy)),
                or None for no static obstacles.
        people: Movers to keep away from (not including the person below).
        person: PersonEstimate (mean x, y, vx, vy) of the followed person, or
                None. Faced and kept a short distance from.
        params: optional override for this cycle, keeping the last speed and turn.
        Returns a world.Command (m/s, deg/s), within the firmware's limits.
        """
        P = params or self.p
        h = pose.heading
        u, n = self._frames(h)
        axle = np.array([pose.x, pose.y])
        pt = axle + P.L * u
        pd = self.speed * u + self.omega * P.L * n     # the point's velocity
        terms = {}

        if goal is None or goal.kind == 'stop':
            self.speed = limit_speed(self.speed, 0.0, dt, P.accel, P.brake)
            self.omega = 0.0
            self.last = {'stopped': True}
            return Command(self.speed, 0.0)

        movers = list(people)
        face_dir = goal.face
        if person is not None:
            px, py, pvx, pvy = (float(v) for v in person.mean[:4])
            movers.append(Mover(px, py, pvx, pvy, target=True))
            if face_dir is None:
                face_dir = math.atan2(py - pose.y, px - pose.x)

        blend = _Blend()

        # 1. goal: the control point goes where the axle should end up plus L
        #    toward the facing direction, so the robot stops *at* the goal.
        g = np.array([goal.x, goal.y], dtype=float)
        if face_dir is not None:
            g_pt = g + P.L * np.array([math.cos(face_dir), math.sin(face_dir)])
        else:
            g_pt = g
        if route is not None and len(route) > 0:
            path = [tuple(w) for w in route]
            path[-1] = tuple(g_pt)
            c, remaining = carrot(path, pt, P.lookahead)
        else:
            c, remaining = g_pt, float(np.linalg.norm(g_pt - pt))
        e = c - pt
        e_norm = float(np.linalg.norm(e))
        axle_dist = float(np.linalg.norm(g - axle))
        v_want = P.max_speed * min(1.0, remaining / P.slow_radius)
        vel_des = e / e_norm * v_want if e_norm > 1e-6 else np.zeros(2)
        a_goal = P.goal_gain * (vel_des - pd)
        # Arrived, with somewhere to face: steering belongs to the face term.
        # A robot that can't move sideways can't hold a point and turn to an
        # arbitrary heading at once, and blending the two smoothly lets them
        # stall each other, so hand over within arrive_radius.
        facing = face_dir is not None
        far = _clamp((axle_dist - P.arrive_radius) / P.arrive_blend, 0.0, 1.0)
        lat = max(0.05, far) if facing else 1.0
        M_goal = P.goal_weight * (np.outer(u, u) + lat * np.outer(n, n))
        blend.add(M_goal, a_goal)
        terms['goal'] = (c.tolist(), a_goal.tolist())

        # 2. static obstacles, at the control point and at the axle.
        if field is not None:
            for name, at, radius, J in (
                ('obs_point', pt, P.point_radius, None),
                ('obs_body', axle, P.body_radius, np.outer(u, u)),   # axle moves only along u
            ):
                d, gx, gy = field.query(float(at[0]), float(at[1]))
                grad = np.array([gx, gy])
                gnorm = float(np.linalg.norm(grad))
                if gnorm < 1e-6:
                    continue
                grad /= gnorm
                j = grad if J is None else J.T @ grad
                x = d - radius
                xd = float(j @ pd)
                m, a = collision_rmp(x, xd, P.obs_reach, P.obs_push, P.obs_push_len,
                                     P.obs_damp, P.obs_damp_len, P.obs_weight)
                # A wall behind the axle must not launch or steer us while
                # leaving it. Keep it in the map and in the reverse stop zone.
                # grad points from the nearest wall to the query point.
                if self.speed >= 0 and float((g - axle) @ u) > 0 and float((at - axle - d * grad) @ u) < 0:
                    m = 0.0
                blend.add_1d(m, a, j)
                terms[name] = (x, m, a)

        # 3. moving people, by relative velocity.
        steer = _clamp(self.speed / P.ped_steer_speed, 0.0, 1.0)
        for k, mv in enumerate(movers):
            q = np.array([mv.x, mv.y])
            w = np.array([mv.vx, mv.vy])
            reach = P.target_reach if mv.target else P.ped_reach
            for name, at, radius, J in (
                ('ped_point', pt, P.point_radius, None),
                ('ped_body', axle, P.body_radius, np.outer(u, u)),
            ):
                r = at - q
                rn = float(np.linalg.norm(r))
                if rn < 1e-6:
                    continue
                nrm = r / rn
                j = nrm if J is None else J.T @ nrm
                x = rn - mv.radius - radius
                xd = float(j @ pd - nrm @ w)
                m, a = collision_rmp(x, xd, reach, P.ped_push, P.ped_push_len,
                                     P.ped_damp, P.ped_damp_len, P.ped_weight)
                if name == 'ped_point':
                    m *= steer
                blend.add_1d(m, a, j)
                terms[f'{name}{k}'] = (x, m, a)

        # 4. face: the control point's sideways speed is omega * L.
        if facing:
            err = _wrap(face_dir - h)
            omega_des = P.face_gain * err
            a_face = P.face_track * (omega_des * P.L - float(n @ pd))
            wf = P.face_weight * (1.0 - far) + P.face_far_weight
            if goal.kind == "follow" and person is not None and person.seen:
                wf = max(wf, P.detour_face_weight)
            blend.add_1d(wf, a_face, n)
            terms['face'] = (err, wf, a_face)

        # keep it well-posed
        blend.add(P.damp_weight * np.eye(2), -P.damp_gain * pd)

        acc = blend.solve()
        new_pd = pd + acc * dt
        wanted_v = float(u @ new_pd)
        omega = float(n @ new_pd) / P.L

        # A goal far behind: turn to it rather than reverse the whole way.
        to_goal = g_pt - axle
        bearing = _wrap(math.atan2(to_goal[1], to_goal[0]) - h)
        if abs(bearing) > math.pi / 2 and remaining > P.reverse_range:
            wanted_v = max(wanted_v, 0.0)
            if abs(omega) < P.turn_gain * abs(bearing) * 0.5:
                omega = P.turn_gain * bearing

        wanted_v = _clamp(wanted_v, -P.max_reverse, P.max_speed)
        max_w = math.radians(P.max_turn_dps)
        self.omega = _clamp(omega, -max_w, max_w)
        self.speed = limit_speed(self.speed, wanted_v, dt, P.accel, P.brake)
        terms['accel'] = acc.tolist()
        self.last = terms
        return Command.from_si(self.speed, self.omega)
