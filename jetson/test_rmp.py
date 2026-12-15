"""Tests for RMP navigation (jetson/rmp.py).

    python3 -m unittest jetson/test_rmp.py

The scenario tests drive a kinematic unicycle (speed and turn rate applied
as commanded) through hand-built distance fields. The balancing chassis's
own dynamics are the sim's job (W2); these check the policies' geometry.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rmp import (DistanceField, Mover, RMPNavigator, carrot,   # noqa: E402
                 limit_speed)
from world import Command, Goal, Grid, PersonEstimate, Pose2D    # noqa: E402

DT = 1 / 20                    # navigation rate
BODY = 0.12                    # body radius around the axle (RMPParams.body_radius)


class CircleField:
    """Exact distance field for a few circles (x, y, r)."""
    def __init__(self, circles):
        self.circles = circles

    def dist(self, x, y):
        return min(math.hypot(x - cx, y - cy) - r for cx, cy, r in self.circles)

    def query(self, x, y):
        best = None
        for cx, cy, r in self.circles:
            dx, dy = x - cx, y - cy
            n = math.hypot(dx, dy)
            d = n - r
            if best is None or d < best[0]:
                best = (d, dx / n, dy / n) if n > 0 else (d, 1.0, 0.0)
        return best


def drive(nav, goal, pose=None, seconds=15.0, route=None, field=None,
          people_fn=None, person_fn=None, on_step=None):
    """Run nav on a unicycle; returns (final pose, list of (pose, cmd))."""
    pose = pose or Pose2D(0.0)
    log = []
    t = 0.0
    for _ in range(round(seconds / DT)):
        people = people_fn(t) if people_fn else ()
        person = person_fn(t) if person_fn else None
        cmd = nav.update(pose, goal, DT, route=route, field=field,
                         people=people, person=person)
        w = math.radians(cmd.turn_dps)
        h = pose.heading + w * DT
        pose = Pose2D(t + DT, pose.x + cmd.speed_mps * math.cos(h) * DT,
                      pose.y + cmd.speed_mps * math.sin(h) * DT, h,
                      cmd.speed_mps, w)
        t += DT
        log.append((pose, cmd))
        if on_step:
            on_step(t, pose, cmd)
    return pose, log


def person_at(x, y, vx=0.0, vy=0.0):
    return PersonEstimate(0.0, [x, y, vx, vy], np.eye(4) * 0.01)


class TestPieces(unittest.TestCase):
    def test_limiter_matches_follow_controller(self):
        from follow import FollowController
        fc = FollowController()
        v = 0.0
        for wanted in [0.5] * 20 + [0.0] * 20 + [-0.2] * 10:
            v = limit_speed(v, wanted, DT, fc.ACCEL, fc.BRAKE)
        self.assertAlmostEqual(v, -0.2, places=6)

    def test_limiter_rates(self):
        v = limit_speed(0.0, 0.5, 0.1, 0.6, 1.5)
        self.assertAlmostEqual(v, 0.06)
        v = limit_speed(0.5, 0.0, 0.1, 0.6, 1.5)
        self.assertAlmostEqual(v, 0.35)

    def test_carrot_walks_along_route(self):
        c, rem = carrot([(0, 0), (1, 0), (1, 1)], (0.2, 0.05), 0.5)
        np.testing.assert_allclose(c, (0.7, 0.0), atol=1e-9)
        self.assertAlmostEqual(rem, 1.8)
        c, _ = carrot([(0, 0), (1, 0), (1, 1)], (0.9, 0.0), 0.5)
        np.testing.assert_allclose(c, (1.0, 0.4), atol=1e-9)
        c, rem = carrot([(0, 0), (1, 0)], (1.5, 0.0), 0.5)
        np.testing.assert_allclose(c, (1.0, 0.0))
        self.assertAlmostEqual(rem, 0.0)

    def test_distance_field_from_grid(self):
        g = Grid.empty((0.0, 0.0), size_m=4.0, res=0.05)
        rc = g.to_cell((1.0, 0.0))
        g.log_odds[rc[0], rc[1]] = 5.0
        f = DistanceField.from_grid(g)
        d, gx, gy = f.query(0.0, 0.0)
        self.assertAlmostEqual(d, 1.0, delta=0.05)
        self.assertLess(gx, -0.9)                   # moving toward the wall shrinks d
        self.assertAlmostEqual(gy, 0.0, delta=0.1)

    def test_distance_field_empty_grid_is_far(self):
        f = DistanceField.from_grid(Grid.empty((0.0, 0.0), size_m=2.0))
        d, gx, gy = f.query(0.0, 0.0)
        self.assertGreater(d, 5.0)
        self.assertEqual((gx, gy), (0.0, 0.0))

    def test_returns_command(self):
        cmd = RMPNavigator().update(Pose2D(0.0), Goal('follow', 2.0, 0.0), DT)
        self.assertIsInstance(cmd, Command)


class TestFreeSpace(unittest.TestCase):
    def check_limits(self, log):
        prev = 0.0
        for _, cmd in log:
            self.assertLessEqual(cmd.speed_mps, 0.5 + 1e-9)
            self.assertGreaterEqual(cmd.speed_mps, -0.2 - 1e-9)
            self.assertLessEqual(abs(cmd.turn_dps), 120.0 + 1e-9)
            dv = cmd.speed_mps - prev
            self.assertLessEqual(abs(dv), 1.5 * DT + 1e-9)    # never beyond BRAKE
            if abs(cmd.speed_mps) > abs(prev) and cmd.speed_mps * prev >= 0:
                self.assertLessEqual(abs(dv), 0.6 * DT + 1e-9)  # nor ACCEL
            prev = cmd.speed_mps

    def test_goal_ahead(self):
        pose, log = drive(RMPNavigator(), Goal('follow', 3.0, 0.0, face=0.0))
        self.assertAlmostEqual(pose.x, 3.0, delta=0.08)
        self.assertAlmostEqual(pose.y, 0.0, delta=0.05)
        self.assertLess(abs(log[-1][1].speed_mps), 0.02)
        self.assertLess(max(p.x for p, _ in log), 3.12)       # little overshoot
        self.check_limits(log)

    def test_goal_to_the_side(self):
        pose, log = drive(RMPNavigator(), Goal('predicted', 1.5, 1.5))
        self.assertLess(math.hypot(pose.x - 1.5, pose.y - 1.5), 0.2)
        self.check_limits(log)

    def test_goal_behind_turns_rather_than_reversing(self):
        pose, log = drive(RMPNavigator(), Goal('trail', -2.5, 0.2), seconds=20)
        self.assertLess(math.hypot(pose.x + 2.5, pose.y - 0.2), 0.25)
        self.assertGreater(min(c.speed_mps for _, c in log), -0.05)
        self.check_limits(log)

    def test_a_goal_behind_a_wall_is_reached_along_the_route(self):
        """Robot, 2026-12-14: 0.17 m from a wall, facing along it, with the next
        search spot behind it across the wall and the route the other way
        round the wall's end. Turning straight at the spot sent it into the
        wall, then it swung between the spot and the route for 12 s."""
        wall = [(0.22, -3.0 + 0.05 * k, 0.05) for k in range(121)]      # face at x 0.17, y -3 to 3
        field = CircleField(wall)
        route = [(0.0, 0.0), (-0.55, 0.3), (-0.8, 1.2), (-0.8, 3.5), (0.6, 3.7), (2.4, 1.2)]
        start = Pose2D(0.0, 0.0, 0.0, math.radians(-95))
        pose, log = drive(RMPNavigator(), Goal('viewpoint', 2.4, 1.2), pose=start, seconds=8.0,
                          route=route, field=field)
        self.assertGreater(min(field.dist(p.x, p.y) for p, _ in log) - BODY, -0.01)
        self.assertGreater(pose.y, 2.5)          # well on along the route (the old rule: 1.3 m by 8 s)

    def test_goes_round_a_can_between_it_and_the_person(self):
        """Robot, 2026-12-14: a trash can 0.4 m ahead, on the line to the person
        2.2 m away. Keeping them in the camera held it there, turning back and
        forth; the route round the can needs it to turn well away from them."""
        field = CircleField([(0.55, 0.0, 0.15)])
        route = [(0.0, 0.0), (0.15, -0.5), (0.8, -0.6), (1.0, 0.0)]
        pose, log = drive(RMPNavigator(), Goal('follow', 1.0, 0.0), seconds=6.0, route=route,
                          field=field, person_fn=lambda t: person_at(2.2, 0.0))
        self.assertGreater(min(field.dist(p.x, p.y) for p, _ in log) - BODY, 0.0)
        self.assertGreater(pose.x, 0.75)                 # past the can

    def test_stop_brakes_within_limits(self):
        nav = RMPNavigator()
        drive(nav, Goal('follow', 5.0, 0.0), seconds=2.0)
        v0 = nav.speed
        self.assertGreater(v0, 0.3)
        _, log = drive(nav, Goal('stop', 0.0, 0.0), seconds=1.0)
        self.assertEqual(log[-1][1].speed_mps, 0.0)
        self.assertAlmostEqual(log[0][1].speed_mps, v0 - 1.5 * DT)   # braking at BRAKE

    def test_none_goal_stops(self):
        cmd = RMPNavigator().update(Pose2D(0.0), None, DT)
        self.assertEqual((cmd.speed_mps, cmd.turn_dps), (0.0, 0.0))


class TestObstacles(unittest.TestCase):
    def clearance(self, log, field):
        """Closest the body (axle disk) or control point ever got."""
        out = math.inf
        for pose, _ in log:
            out = min(out, field.dist(pose.x, pose.y) - BODY)
            px = pose.x + 0.18 * math.cos(pose.heading)
            py = pose.y + 0.18 * math.sin(pose.heading)
            out = min(out, field.dist(px, py) - 0.05)
        return out

    def test_chair_in_the_way_with_route(self):
        # A* would route round the chair; 10 starts with small offsets.
        chair = CircleField([(1.5, 0.0, 0.25)])
        route = [(0.0, 0.0), (1.0, 0.55), (2.0, 0.55), (3.0, 0.0)]
        for k in range(10):
            y0 = (k - 4.5) * 0.02
            pose, log = drive(RMPNavigator(), Goal('follow', 3.0, 0.0),
                              pose=Pose2D(0.0, 0.0, y0), route=route, field=chair)
            with self.subTest(y0=y0):
                self.assertLess(math.hypot(pose.x - 3.0, pose.y), 0.2)
                self.assertGreater(self.clearance(log, chair), 0.10)

    def test_chair_without_route_never_hits(self):
        # Purely reactive (no A*): it may not get past, but must never touch.
        chair = CircleField([(1.5, 0.05, 0.25)])
        _, log = drive(RMPNavigator(), Goal('follow', 3.0, 0.0), field=chair)
        self.assertGreater(self.clearance(log, chair), 0.05)

    def test_pillar_keeps_following_without_stopping(self):
        # Person walks past a pillar at 0.4 m/s; robot follows a goal 0.5 m
        # behind them, routed round the pillar.
        pillar = CircleField([(2.0, 0.0, 0.15)])
        speeds = []

        def person_fn(t):
            return person_at(1.2 + 0.4 * t, 0.45, 0.4, 0.0)

        nav = RMPNavigator()
        pose = Pose2D(0.0, 0.0, 0.45)
        for i in range(round(8.0 / DT)):
            t = i * DT
            per = person_fn(t)
            goal = Goal('follow', per.mean[0] - 0.5, 0.45)
            route = [(pose.x, pose.y), (goal.x, goal.y)]
            cmd = nav.update(pose, goal, DT, route=route, field=pillar, person=per)
            w = math.radians(cmd.turn_dps)
            h = pose.heading + w * DT
            pose = Pose2D(t, pose.x + cmd.speed_mps * math.cos(h) * DT,
                          pose.y + cmd.speed_mps * math.sin(h) * DT, h)
            if 1.0 < t:
                speeds.append(cmd.speed_mps)
            self.assertGreater(pillar.dist(pose.x, pose.y) - BODY, 0.10)
        self.assertGreater(min(speeds), 0.15)               # never stopped
        self.assertGreater(pose.x, 3.0)


class TestPeople(unittest.TestCase):
    def test_crossing_pedestrian_kept_away(self):
        # Pedestrian crosses the robot's path at 0.5 m/s.
        def people_fn(t):
            return [Mover(1.6, -1.5 + 0.5 * t, 0.0, 0.5)]

        closest = [math.inf]

        def on_step(t, pose, cmd):
            m = people_fn(t)[0]
            closest[0] = min(closest[0], math.hypot(pose.x - m.x, pose.y - m.y)
                             - m.radius - BODY)

        pose, _ = drive(RMPNavigator(), Goal('follow', 4.0, 0.0), seconds=20,
                        people_fn=people_fn, on_step=on_step)
        self.assertGreater(closest[0], 0.1)
        self.assertLess(math.hypot(pose.x - 4.0, pose.y), 0.25)

    def test_a_pedestrian_at_the_point_does_not_spin_a_stopped_robot(self):
        # Seen in the sim (crossing, 2026-12-10): someone walked across 10 cm
        # from the control point while the safety gate held the robot still,
        # and it spun 120 deg/s away from the person it was following. Turning
        # on the spot moves no part of the robot out of their way.
        nav = RMPNavigator()
        cmd = nav.update(Pose2D(0.0), Goal('follow', 1.0, 0.0), DT,
                         people=[Mover(0.2, 0.12, 0.0, -0.6)])
        self.assertLess(abs(cmd.turn_dps), 10.0)

    def test_follow_set_point_reachable_next_to_person(self):
        # Person standing 2 m ahead; goal is the 0.5 m set point.
        per = person_at(2.0, 0.0)
        pose, _ = drive(RMPNavigator(), Goal('follow', 1.5, 0.0),
                        person_fn=lambda t: per)
        self.assertAlmostEqual(pose.x, 1.5, delta=0.1)

    def test_faces_the_person(self):
        # At the goal already; person off to the left. Robot turns to them.
        per = person_at(0.5, 0.5)
        pose, _ = drive(RMPNavigator(), Goal('follow', 0.0, 0.0),
                        person_fn=lambda t: per, seconds=5)
        self.assertAlmostEqual(pose.heading, math.pi / 4, delta=math.radians(8))
        self.assertLess(math.hypot(pose.x, pose.y), 0.15)

    def test_goal_face_heading(self):
        pose, _ = drive(RMPNavigator(), Goal('viewpoint', 1.0, 0.0, face=math.pi / 2),
                        seconds=10)
        self.assertAlmostEqual(pose.heading, math.pi / 2, delta=math.radians(10))
        self.assertLess(math.hypot(pose.x - 1.0, pose.y), 0.3)     # arrive_radius


if __name__ == '__main__':
    unittest.main()
