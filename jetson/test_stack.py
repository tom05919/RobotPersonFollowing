"""stack.py: the integrated stack, cycle by cycle, on hand-made scans.

The sim scenes (sim/test_stack_sim.py) check it end to end.
"""
import math
import unittest
from types import SimpleNamespace

import fake_scan
from person import Sighting
from stack import Stack, StackConfig, make_controller
from world import Pose2D


def config(condition, **kw):
    return StackConfig(condition=condition, gate_limits={"scan": 1.0}, **kw)


def run(stack, seconds, person_xy=(2.0, 0.0), seen=True, scans=True, walls=()):
    """Stand the robot at the origin and feed camera frames at 20 Hz and scans at 10 Hz."""
    cmd = None
    pose = Pose2D(t=0.0)
    for k in range(int(seconds * 20)):
        t = k * 0.05
        pose = Pose2D(t=t)
        stack._remember_pose(pose)
        if scans and k % 2 == 0:
            s = fake_scan.scan(circles=fake_scan.person(*person_xy) if person_xy else (),
                               walls=walls, t0=t - 0.1)
            stack.on_scan(s)
        target = None
        if seen and person_xy:
            target = Sighting(bearing=math.atan2(person_xy[1], person_xy[0]),
                              box_range=math.hypot(*person_xy) * 1.2, track_id=1, likeness=0.9)
        cmd = stack.update(t, pose, 0.05, frame=True, target=target)
    return cmd


class TestStack(unittest.TestCase):
    def test_follows_a_person_ahead(self):
        s = Stack(config(5))
        cmd = run(s, 1.5)
        self.assertEqual(s.goal.kind, "follow")
        self.assertGreater(cmd.speed_mps, 0.1)
        self.assertTrue(s.estimate.seen)

    def test_leg_range_beats_box_range(self):
        # The box says 2.4 m; the legs say 2.0 m (plus the legs' radius).
        s = Stack(config(3))
        run(s, 1.0)
        self.assertAlmostEqual(s.estimate.xy[0], 2.0, delta=0.15)

    def test_a_mapped_post_is_not_taken_for_legs(self):
        # A 10 cm post stays put, so it builds up in the map; the person's
        # legs are kept out of it and still count.
        s = Stack(config(3))
        post = (1.5, 1.0)
        for k in range(20):
            t = k * 0.1
            pose = Pose2D(t=t)
            s._remember_pose(pose)
            s.on_scan(fake_scan.scan(circles=fake_scan.person(2.0, 0.0) + [(*post, 0.05)], t0=t - 0.1))
            s.update(t, pose, 0.1, frame=True,
                     target=Sighting(bearing=0.0, box_range=2.4, track_id=1, likeness=0.9))
        s.on_scan(fake_scan.scan(circles=fake_scan.person(2.0, 0.0) + [(*post, 0.05)], t0=1.9))
        kept = [xy for xy, _ in s._pending_legs[1]]
        self.assertFalse(any(math.dist(xy, post) < 0.2 for xy in kept))
        self.assertTrue(any(math.dist(xy, (2.0, 0.0)) < 0.2 for xy in kept))

    def test_their_legs_mapped_as_wall_while_unseen_still_range_them(self):
        # Seen in the sim (blind corner, 2026-12-10): standing still out of the
        # camera's view and away from the estimate, their legs went into the
        # map as wall; seen again, every leg piece of theirs was dropped as
        # wall, so the estimate hopped between a wall and the box's range.
        s = Stack(config(3))
        there = (2.0, 1.0)

        def step(t, person_xy, seen):
            pose = Pose2D(t=t)
            s._remember_pose(pose)
            s.on_scan(fake_scan.scan(circles=fake_scan.person(*person_xy), t0=t - 0.1))
            target = Sighting(bearing=math.atan2(person_xy[1], person_xy[0]),
                              box_range=math.hypot(*person_xy) * 1.2, track_id=1,
                              likeness=0.9) if seen else None
            s.update(t, pose, 0.1, frame=True, target=target)

        for k in range(10):                     # followed at (2, -1)
            step(k * 0.1, (2.0, -1.0), True)
        for k in range(10, 40):                 # walked off unseen; stands at (2, 1)
            step(k * 0.1, there, False)
        self.assertTrue(s._on_wall(there))                     # mapped as wall
        for k in range(40, 50):                 # the camera has them again
            step(k * 0.1, there, True)
        self.assertEqual(s.tracker.detection.range_source, "legs")
        self.assertLess(math.dist(s.estimate.xy, there), 0.15)

    def test_turns_toward_a_person_on_the_left(self):
        s = Stack(config(3))
        cmd = run(s, 1.0, person_xy=(1.0, 1.0))
        self.assertGreater(cmd.turn_dps, 5)

    def test_lost_without_search_stops_in_condition_3(self):
        s = Stack(config(3))
        run(s, 1.0)
        # Gone from camera and scan: predicted, trail, then stop (no search).
        for k in range(20, 20 + 20 * 12):
            t = k * 0.05
            pose = Pose2D(t=t)
            s._remember_pose(pose)
            s.update(t, pose, 0.05, frame=True, target=None)
        self.assertIn(s.goal.kind, ("stop", "trail", "predicted"))
        self.assertNotEqual(s.goal.kind, "viewpoint")

    def test_condition_1_is_the_follow_controller(self):
        s = Stack(config(1))
        cmd = run(s, 1.0, scans=False)
        self.assertGreater(cmd.speed_mps, 0.1)
        self.assertIsNone(s.estimate)

    def test_safety_gate_stops_for_a_wall_ahead(self):
        # A wall 0.25 m ahead, the person beyond it on the camera only.
        s = Stack(config(3))
        cmd = run(s, 1.5, person_xy=(2.0, 0.0), walls=[(0.35, -1.0, 0.35, 1.0)])
        self.assertLessEqual(cmd.speed_mps, 0.05)

    def test_stale_scans_stop_it(self):
        s = Stack(config(3))
        run(s, 1.0)
        pose = Pose2D(t=3.0)
        cmd = s.update(3.0, pose, 0.05, frame=True,
                       target=Sighting(bearing=0.0, box_range=2.0, track_id=1, likeness=0.9))
        self.assertEqual(cmd.speed_mps, 0.0)
        self.assertIn("stale scan", s.reasons)

    def test_beacon_keeps_the_estimate_tight(self):
        def hidden_sigma(with_beacon):
            s = Stack(config(2))
            run(s, 1.0)
            for k in range(20, 60):
                t = k * 0.05
                pose = Pose2D(t=t)
                s._remember_pose(pose)
                if with_beacon and k % 2 == 0:
                    s.beacon(t, pose, 0.0, math.radians(3))
                s.update(t, pose, 0.05, frame=True, target=None)
            return math.sqrt(s.estimate.cov[1][1])     # across the line of sight: what a bearing tightens
        self.assertLess(hidden_sigma(True), hidden_sigma(False))

    def test_bad_condition(self):
        with self.assertRaises(ValueError):
            Stack(config(7))


class TestSimController(unittest.TestCase):
    def test_locks_on_the_most_alike_and_keeps_its_number(self):
        c = make_controller(3)
        det = lambda tid, like, b: SimpleNamespace(t=0.0, bearing=b, range=2.0, track_id=tid, likeness=like)
        me, others = c._pick([det(5, 0.3, 0.5), det(7, 0.9, 0.0)])
        self.assertEqual(me.track_id, 7)
        # Its number stays locked even when it looks less alike for a moment.
        me, others = c._pick([det(5, 0.3, 0.5), det(7, 0.5, 0.0)])
        self.assertEqual(me.track_id, 7)
        # Gone: someone unlike them is not taken instead.
        me, others = c._pick([det(5, 0.3, 0.5)])
        self.assertIsNone(me)
        self.assertEqual(len(others), 1)

    def test_estimate_and_beacon(self):
        c = make_controller(2)
        self.assertIsNone(c.estimate())
        c.beacon(SimpleNamespace(t=0.0, bearing=0.0, sigma=0.05))   # nothing to update yet: no error



class TestClearOfWalls(unittest.TestCase):
    def test_moves_a_point_on_a_wall_into_the_open(self):
        from stack import _clear_of_walls
        from world import Grid
        g = Grid.empty((0.0, 0.0), size_m=4.0)
        g.log_odds[:] = -2.0                       # all free ...
        r, c = g.to_cell((0.5, 0.0))
        g.log_odds[:, c] = 3.0                     # ... but a wall along x = 0.5
        x, y = _clear_of_walls(g, (0.5, 0.0), 0.15)
        self.assertGreater(abs(x - 0.5), 0.15)
        self.assertLess(math.hypot(x - 0.5, y), 0.3)
        self.assertEqual(_clear_of_walls(g, (-1.0, 0.0), 0.15), (-1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
