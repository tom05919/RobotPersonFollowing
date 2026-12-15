"""stack.py: the integrated stack, cycle by cycle, on hand-made scans.

The sim scenes (sim/test_stack_sim.py) check it end to end.
"""
import copy
import math
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np

import astar
import fake_scan
import grid as gridlib
from follow import FollowController
from person import Sighting
from search import FrontierSearch
import stack
from stack import Stack, StackConfig, W5FrontierSearch, make_controller
from test_search import person
from world import MAX_SPEED_MPS, Grid, Pose2D, wrap_angle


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

    def test_speed_limit_slows_the_navigator(self):
        # The follow page's speed control. 4 m behind, here the navigator drives
        # (sim/test_stack_sim.py and test_follow_person.py cover direct following).
        full_stack = Stack(config(5))
        full = run(full_stack, 3.0, person_xy=(4.0, 0.0))
        s = Stack(config(5))
        s.set_speed_limit(0.3)
        slow = run(s, 3.0, person_xy=(4.0, 0.0))
        print(f"4 m behind: {full.speed_mps:.2f} m/s as it comes, {slow.speed_mps:.2f} m/s limited to 0.3")
        self.assertNotIn("direct", full_stack.nav.last)
        self.assertNotIn("direct", s.nav.last)
        self.assertGreater(full.speed_mps, 0.45)
        self.assertLessEqual(slow.speed_mps, 0.3)
        self.assertGreater(slow.speed_mps, 0.27)

    def test_speed_limit_caps_the_navigator_only_below_its_own_speed(self):
        s = Stack(config(5))
        own = s.nav.p.max_speed
        s.set_speed_limit(0.3)
        self.assertEqual((s.nav.p.max_speed, s.detour_params.max_speed), (0.3, 0.3))
        s.set_speed_limit(0.8)
        self.assertEqual((s.nav.p.max_speed, s.detour_params.max_speed), (own, own))
        self.assertEqual(s.speed_limit, 0.8)
        s.set_speed_limit(9.0)
        self.assertEqual(s.speed_limit, MAX_SPEED_MPS)

    def test_speed_limit_starts_where_it_always_was(self):
        # Until someone moves the page's speed control, nothing is faster than before.
        self.assertEqual(Stack(config(5)).speed_limit, FollowController.MAX_SPEED)
        self.assertEqual(FollowController.MAX_SPEED, 0.5)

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

    def test_clear_path_uses_bearing_and_the_stack_gap(self):
        s = Stack(config(5))
        s.selector.FOLLOW_DISTANCE = 1.8
        cmd = run(s, 1.0, person_xy=(2.0, 0.35))
        self.assertTrue(s.nav.last["direct"])
        self.assertIsNone(s.route)
        self.assertAlmostEqual(cmd.turn_dps, 2 * math.degrees(math.atan2(0.35, 2.0)), delta=0.1)
        self.assertGreater(cmd.speed_mps, 0.0)
        self.assertLess(cmd.speed_mps, 0.25)

    def test_detour_is_temporary_and_does_not_change_the_static_map(self):
        s = Stack(config(5))
        run(s, 1.0)
        pose = Pose2D(1.0)
        before = s.field.dist.copy()
        s.others = [(0.5, 0.10)]
        s._navigate(pose, 0.16)
        self.assertTrue(any(y < -0.2 for x, y in s.route))
        self.assertEqual(s.nav.last["face"][1], s.nav.p.face_far_weight)   # facing them waits for the route's end
        self.assertTrue((s.field.dist == before).all())
        # Stay on the detour at the boundary. Once clear, drop the plan
        # and resume from the gate's speed without a jump.
        s.others = [(0.5, 0.45)]
        s._navigate(pose, 0.16)
        self.assertIsNotNone(s.route)
        s.others = [(0.5, 0.60)]
        s.nav.speed = 0.0
        cmd = s._navigate(pose, 0.16)
        self.assertTrue(s.nav.last["direct"])
        self.assertIsNone(s.route)
        self.assertLessEqual(cmd.speed_mps, s.nav.p.accel * 0.16)

    def test_detour_weights_vary_smoothly_with_control_interval(self):
        s = Stack(config(5))
        self.assertEqual(s._detour_weights(0.02), replace(s.nav.p, detour_face_weight=0.0))
        self.assertEqual(s._detour_weights(0.10), replace(s.detour_params, detour_face_weight=0.0))
        self.assertEqual(s._detour_weights(0.20), replace(s.detour_params, detour_face_weight=0.0))
        mid = s._detour_weights(0.06)
        self.assertAlmostEqual(mid.obs_weight, 3)
        self.assertEqual(mid.detour_face_weight, 0.0)       # a detour may turn the camera off them
        self.assertAlmostEqual(mid.damp_weight, 0.085)
        self.assertEqual(mid.ped_weight, s.nav.p.ped_weight)

    def test_detour_weights_end_when_search_starts(self):
        s = Stack(config(5))
        run(s, 1.0)
        s.others = [(0.5, 0.10)]
        pose = Pose2D(1.0)
        # A distinct pedestrian weight makes it observable which blend ran.
        s.detour_params = replace(s.detour_params, ped_weight=0)
        s._navigate(pose, 0.16)
        self.assertEqual(s.nav.last["ped_body0"][1], 0)
        s.goal = replace(s.goal, kind="predicted")
        s.estimate.seen = False
        s._navigate(pose, 0.16)
        self.assertGreater(s.nav.last["ped_body0"][1], 0)
        self.assertEqual(s.nav.last["face"][1], s.nav.p.face_far_weight)

    def test_missing_box_brakes_even_while_filter_still_reports_seen(self):
        s = Stack(config(5))
        before = run(s, 1.0)
        cmd = s.update(1.0, Pose2D(1.0), 0.16, frame=True)
        self.assertTrue(s.estimate.seen)
        self.assertEqual(s.goal.kind, "follow")
        self.assertLess(cmd.speed_mps, before.speed_mps)
        self.assertTrue(s.nav.last["holding"])
        # Control ticks between frames cannot restore the lock: it brakes on,
        # as hard as it may, to a stop. (From 0.5 m/s that took one more tick;
        # with the speed control turned up it takes more.)
        again = s.update(1.16, Pose2D(1.16), 0.16)
        self.assertAlmostEqual(again.speed_mps, max(0.0, cmd.speed_mps - FollowController.BRAKE * 0.16))
        ticks = math.ceil(again.speed_mps / (FollowController.BRAKE * 0.16))
        for k in range(2, 2 + ticks):
            again = s.update(1.0 + 0.16 * k, Pose2D(1.0 + 0.16 * k), 0.16)
        self.assertEqual(again.speed_mps, 0.0)

    def test_legs_under_a_bench_do_not_hold_follow_or_reacquire(self):
        s = Stack(config(5))
        run(s, 1.0, person_xy=(2.6, 0))
        last = s.estimate.xy

        def step(k, visible=False):
            t = k / 10
            pose = Pose2D(t)
            y = min(0.6, (k - 10) * 0.04)
            s.on_scan(fake_scan.scan(circles=fake_scan.person(2.6, y), t0=t - 0.1),
                      pose_at=lambda _: pose)
            box = Sighting(math.atan2(y, 2.6), math.hypot(2.6, y)) if visible else None
            s.update(t, pose, 0.1, frame=True, target=box)

        for k in range(10, 30):
            step(k)
        self.assertTrue(s.estimate.seen)          # the filter still tracks the legs
        self.assertGreater(s.estimate.xy[1], 0.4)
        self.assertEqual(s.goal.kind, "trail")
        self.assertLess(math.dist(s.goal.xy, last), 0.12)
        self.assertIsNotNone(s.route)
        self.assertGreater(s.command.speed_mps, 0.1)
        step(30, visible=True)
        for k in range(31, 41):
            step(k)
            self.assertNotEqual(s.goal.kind, "follow")
        for k in range(41, 47):
            step(k, visible=True)
        self.assertEqual(s.goal.kind, "follow")

    def test_loss_just_beyond_gap_does_not_accelerate_on_a_prediction(self):
        s = Stack(config(5))
        s.update(0, Pose2D(0), 0.16, frame=True, target=Sighting(0.0, 1.23))
        for k in range(1, 24):
            t = 0.16 * k
            pose = Pose2D(t)
            s.on_scan(fake_scan.scan(t0=t - 0.1), pose_at=lambda _: pose)
            cmd = s.update(t, pose, 0.16, frame=True)
            self.assertTrue(s.selector.look_here)
            self.assertEqual(cmd.speed_mps, 0.0)

    def test_inside_gap_brakes_and_faces_them_even_by_a_wall(self):
        s = Stack(config(5))
        run(s, 1.0, person_xy=(2.0, 0.0))
        self.assertGreater(s.command.speed_mps, 0.3)
        for k in range(10):
            t = 1.0 + k * 0.16
            pose = Pose2D(t)
            scan = fake_scan.scan(circles=fake_scan.person(0.55, -0.2),
                                  walls=[(-0.14, -1.0, -0.14, 1.0)], t0=t - 0.1)
            s.on_scan(scan, pose_at=lambda _: pose)
            cmd = s.update(t, pose, 0.16, frame=True, target=Sighting(-0.35, 0.6))
            self.assertLess(cmd.turn_dps, 0)
            self.assertGreaterEqual(cmd.turn_dps, -60.0)
        self.assertEqual(s.goal.xy, (0.0, 0.0))
        self.assertIsNone(s.route)
        self.assertEqual(cmd.speed_mps, 0.0)

    def test_close_loss_drives_to_a_search_viewpoint_after_the_full_turn(self):
        class Fixed:
            def choose(self, grid, est, robot, t, lost):
                return (2.0, 0.0, 0.0)
        s = Stack(config(5))
        s.selector.searcher = Fixed()
        s.update(0.0, Pose2D(0.0), 0.16, frame=True, target=Sighting(-0.7, 0.8))
        last = s.estimate.xy
        heading, turned = 0.0, 0.0
        for k in range(1, 100):
            t = k * 0.16
            pose = Pose2D(t, heading=heading)
            s.on_scan(fake_scan.scan(circles=fake_scan.person(1.0, -0.4), t0=t - 0.1),
                      pose_at=lambda _: pose)
            cmd = s.update(t, pose, 0.16, frame=True)
            if s.goal.xy != (0.0, 0.0):
                break
            self.assertEqual(cmd.speed_mps, 0.0)
            step = math.radians(cmd.turn_dps) * 0.16      # it turns as commanded
            heading, turned = heading + step, turned + abs(step)
        self.assertGreaterEqual(turned, 2 * math.pi - 0.1)   # all the way round before it drives
        self.assertEqual((s.goal.kind, s.goal.xy), ("viewpoint", (2.0, 0.0)))
        for k in range(k + 1, k + 8):
            t = k * 0.16
            pose = Pose2D(t, heading=heading)
            s.on_scan(fake_scan.scan(circles=fake_scan.person(1.0, -0.4), t0=t - 0.1),
                      pose_at=lambda _: pose)
            cmd = s.update(t, pose, 0.16, frame=True)
        self.assertGreater(cmd.speed_mps, 0.1)
        # Still nothing but the camera may move their estimate.
        self.assertEqual(s.estimate.xy, last)
        self.assertTrue(s.selector.look_here)

    def test_moving_legs_only_steer_the_look_after_a_close_pass(self):
        for side in (1, -1):
            s = Stack(config(5))
            s.update(0, Pose2D(0), 0.1, frame=True, target=Sighting(0.0, 0.5))
            last = s.estimate.xy
            for k, x in enumerate((0.4, 0.2, 0, -0.2, -0.4, -0.6), 1):
                t = k / 10
                pose = Pose2D(t)
                circles = fake_scan.person(x, side * 0.34, heading=math.atan2(side * 0.34, x))
                circles += fake_scan.person(-1.8, -side)
                s.on_scan(fake_scan.scan(circles=circles, t0=t - 0.1), pose_at=lambda _: pose)
                cmd = s.update(t, pose, 0.1, frame=True)
                self.assertEqual(s.estimate.xy, last)
                self.assertEqual((s.goal.kind, s.goal.xy), ("viewpoint", (0.0, 0.0)))
                self.assertEqual(cmd.speed_mps, 0.0)
                self.assertLessEqual(abs(cmd.turn_dps), 60.0)
            self.assertGreater(side * s.goal.face, math.pi / 2)
            self.assertGreater(side * cmd.turn_dps, 0)
            # The target reappears elsewhere. Look there immediately, wait
            # for steady visual evidence before returning to Follow.
            cmd = s.update(0.7, Pose2D(0.7), 0.1, frame=True, target=Sighting(-side * 0.6, 1.8))
            self.assertLess(side * cmd.turn_dps, 0)
            self.assertEqual(cmd.speed_mps, 0.0)
            self.assertEqual(s.goal.kind, "viewpoint")

    def test_frames_answer_a_look_at_legs(self):
        # Lost at the picture's left edge; their legs walk on to (0, 1.2) and
        # stand. The robot turns by its own commands, frames come at 16 Hz.
        # With nobody's box at the legs, the look ends a few frames after
        # they are in the picture, not after the 1 s dwell.
        def legs(t):
            a, b = (0.3, 0.32), (0.0, 1.2)
            f = min(1.0, 1.38 * t / math.dist(a, b))
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))

        s = Stack(config(5))
        s.update(0, Pose2D(0), 0.02, frame=True, target=Sighting(math.atan2(0.32, 0.3), 0.44))
        heading, start, end, next_frame = 0.0, None, None, 0.0
        for k in range(1, 200):
            t = k * 0.02
            pose = Pose2D(t, 0.0, 0.0, heading)
            if k % 5 == 0:
                x, y = pose.to_robot(legs(t))
                s.on_scan(fake_scan.scan(circles=fake_scan.person(x, y), t0=t - 0.1), pose_at=lambda _: pose)
            frame = t >= next_frame
            if frame:
                next_frame += 1 / 16
            cmd = s.update(t, pose, 0.02, frame=frame, others=[])
            heading += math.radians(cmd.turn_dps) * 0.02
            bearing = math.atan2(legs(t)[1], legs(t)[0])
            pl = s.selector.pass_look
            if (start is None and frame and pl is not None and pl.aim() is not None
                    and abs(wrap_angle(bearing - pose.heading)) <= s.selector.NEAR_LOOK_ANGLE):
                start = t
            if start is not None and abs(wrap_angle(s.goal.face - bearing)) > math.radians(20):
                end = t
                break
        self.assertIsNotNone(start)
        self.assertIsNotNone(end)
        self.assertLessEqual(end - start, s.selector.EMPTY_S + 2 / 16 + 0.02)

    def test_a_box_missing_because_a_detour_turned_away_is_not_a_blink(self):
        """Rendered sim and robot, 2026-12-14: going round a can between the
        robot and them turned the camera off them; holding for the missing box
        turned it back, again and again. On a detour (or within DETOUR_KEEP_S
        of one) with them out of the picture, a missing box doesn't hold."""
        s = Stack(config(5))
        run(s, 1.0)                                   # following them 2 m ahead
        t = 1.0
        s._has_box = False
        s._detour_at = t
        self.assertFalse(s._holding(Pose2D(t, heading=math.radians(60))))     # route turned it away
        self.assertTrue(s._holding(Pose2D(t, heading=math.radians(10))))      # in the picture: a blink
        s._detour_at = t - 1.5
        self.assertTrue(s._holding(Pose2D(t, heading=math.radians(60))))      # no detour lately

    def test_pairs_on_occupied_cells_can_aim_the_camera_after_a_close_loss(self):
        s = Stack(config(5))
        s.update(0, Pose2D(0), 0.1, frame=True, target=Sighting(0, 0.6))
        last = s.estimate.xy
        with mock.patch.object(s, "_on_wall", return_value=True):
            for k in range(1, 4):
                t = k / 10
                x, y = 0.6, 0.16 * k
                circles = fake_scan.person(x, y, heading=math.atan2(y, x))
                s.on_scan(fake_scan.scan(circles=circles, t0=t - 0.1), pose_at=Pose2D)
                self.assertFalse(s._pending_legs[1])
                self.assertTrue(s._pending_legs[2])
                cmd = s.update(t, Pose2D(t), 0.1, frame=True)
                self.assertEqual((cmd.speed_mps, s.estimate.xy), (0, last))
        self.assertGreater(s.goal.face, 0.4)

    def test_close_loss_never_drives_after_a_prediction_or_other_legs(self):
        s = Stack(config(5))
        pose = Pose2D(0.0)
        s.update(0.0, pose, 0.16, frame=True, target=Sighting(-0.7, 0.8))
        last = s.estimate.xy
        s.tracker.x[2:] = (2.0, 0.0)    # edge of the picture, as in the 22:22 run
        for k in range(1, 55):
            t = k * 0.16
            pose = Pose2D(t)
            s.on_scan(fake_scan.scan(circles=fake_scan.person(1.0, -0.4), t0=t - 0.1),
                      pose_at=lambda _: pose)
            cmd = s.update(t, pose, 0.16, frame=True)
            self.assertEqual(s.estimate.xy, last)
            self.assertEqual(s.goal.xy, (0.0, 0.0))
            self.assertEqual(cmd.speed_mps, 0.0)
            self.assertLessEqual(abs(cmd.turn_dps), 60.0)
        self.assertEqual(s.goal.kind, "viewpoint")
        # A single glimpse doesn't release the hold. Steady identity does.
        for k in range(6):
            t = 9.0 + k * 0.16
            pose = Pose2D(t)
            s.on_scan(fake_scan.scan(t0=t - 0.1), pose_at=lambda _: pose)
            cmd = s.update(t, pose, 0.16, frame=True, target=Sighting(0.0, 2.0))
            if k < 3:
                self.assertEqual(cmd.speed_mps, 0.0)
        self.assertEqual(s.goal.kind, "follow")
        self.assertGreater(cmd.speed_mps, 0.0)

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


def seen_room():
    """The robot's map size (200 x 200 cells): an 8 m room it has seen, in
    unknown space, with a wall part of the way across and a 1 m door in each
    side."""
    g = Grid.empty((0.0, 0.0), size_m=10.0)
    g.log_odds[20:180, 20:180] = 2.0
    g.log_odds[21:179, 21:179] = -2.0
    for door in (np.s_[179, 40:60], np.s_[60:80, 179], np.s_[120:140, 20], np.s_[20, 100:120]):
        g.log_odds[door] = -2.0
    g.log_odds[100, 20:150] = 2.0
    return g


class TestFrontierSearchSlices(unittest.TestCase):
    """The walk search runs a slice per frame. All at once it stopped the
    loop 0.37 s once a second while searching (robot, 2026-12-13 15:00)."""

    LOST = (0.0, 1.0, 1.0, None)
    EST = person(1.0, 1.0, 0.3, 0.0)
    ROBOT = Pose2D(0.0, x=0.5)

    def pick_when_ready(self, s, g, t=10.0, lost=LOST):
        for _ in range(100):
            pick = s.choose(g, self.EST, self.ROBOT, t, lost)
            if pick is not None:
                return pick, t
            t += 0.066
        self.fail("no pick")

    def whole(self):
        s = W5FrontierSearch()
        s.WALK_POPS = math.inf
        return s

    def test_no_call_runs_more_than_a_slice_of_the_walk(self):
        pops = []

        class Counted(astar.TravelSearch):
            def step(self, n=math.inf):
                before = self.pops
                done = super().step(n)
                pops.append(self.pops - before)
                return done

        s = W5FrontierSearch()
        with mock.patch.object(astar, "TravelSearch", Counted):
            first = s.choose(seen_room(), self.EST, self.ROBOT, 10.0, self.LOST)
            self.pick_when_ready(s, seen_room())
        self.assertIsNone(first)                    # nothing picked before the walk is done
        self.assertGreater(len(pops), 3)
        self.assertLessEqual(max(pops), W5FrontierSearch.WALK_POPS)

    def test_no_call_takes_half_as_long_as_the_whole_search(self):
        g = seen_room()
        start = time.perf_counter()
        self.whole().choose(g, self.EST, self.ROBOT, 10.0, self.LOST)
        whole = time.perf_counter() - start
        s, worst = W5FrontierSearch(), 0.0
        for k in range(40):
            start = time.perf_counter()
            s.choose(g, self.EST, self.ROBOT, 10.0 + 0.066 * k, self.LOST)
            worst = max(worst, time.perf_counter() - start)
        self.assertLess(worst, whole / 2)

    def test_picks_what_the_whole_search_picks(self):
        g = seen_room()
        pick, t = self.pick_when_ready(W5FrontierSearch(), g)
        self.assertEqual(pick, self.whole().choose(g, self.EST, self.ROBOT, t, self.LOST))

    def test_capped_clearances_score_the_same(self):
        g = seen_room()
        s = W5FrontierSearch()
        _, t = self.pick_when_ready(s, g)
        capped = s.score(g, self.EST, self.ROBOT, t, self.LOST)
        with mock.patch.object(s, "clearances", lambda *a: FrontierSearch.clearances(s, *a)):
            exact = s.score(g, self.EST, self.ROBOT, t, self.LOST)
        self.assertGreater(len(capped), 3)
        self.assertEqual([(c["x"], c["y"], c["face"], round(c["W"], 9)) for c in capped],
                         [(c["x"], c["y"], c["face"], round(c["W"], 9)) for c in exact])

    def test_walk_stays_put_when_the_map_rolls(self):
        g = seen_room()
        s = W5FrontierSearch()
        _, t = self.pick_when_ready(s, g)
        before = s.walk_distance(g, g.occupied(), (1.0, 1.0), t)
        rolled = copy.deepcopy(g)
        self.assertTrue(gridlib.recentre(rolled, 2.0, -1.5, slack=0.5))
        after = s.walk_distance(rolled, rolled.occupied(), (1.0, 1.0), t)
        for xy in [(1.0, 1.0), (2.5, -2.0), (-1.0, 3.0)]:
            (r0, c0), (r1, c1) = g.to_cell(xy), rolled.to_cell(xy)
            self.assertTrue(math.isfinite(before[r0, c0]))
            self.assertEqual(after[r1, c1], before[r0, c0])
        self.assertTrue(np.isinf(after[-1, -1]))     # rolled in: no walk there yet

    def test_a_new_loss_waits_for_its_own_walk(self):
        g = seen_room()
        s = W5FrontierSearch()
        _, t = self.pick_when_ready(s, g)
        there = (t - 3.5, -2.0, 2.0, None)           # lost 5 s before: most of the room is in reach
        self.assertIsNone(s.choose(g, self.EST, self.ROBOT, t + 1.5, there))
        _, t = self.pick_when_ready(s, g, t + 1.6, there)
        walk = s.walk_distance(g, g.occupied(), (-2.0, 2.0), t)
        r, c = g.to_cell((-2.0, 2.0))
        self.assertEqual(walk[r, c], 0.0)


if __name__ == "__main__":
    unittest.main()
