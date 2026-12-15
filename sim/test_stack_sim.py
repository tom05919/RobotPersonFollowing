"""The integrated stack (jetson/stack.py) in the sim scenes: the plan's
obstacle and blind-corner checks, and the tilt filter on the braking scene.

    python3 -m unittest sim/test_stack_sim.py      (about 20 s)
"""
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jetson"))
import crowd                                   # noqa: E402
import run_scenes as rs                       # noqa: E402
import tune_rmp                               # noqa: E402
from sim_lidar import HIT_FLOOR, HIT_WALL     # noqa: E402
from sim_world import SCENES, SimWorld        # noqa: E402
from follow import FollowController         # noqa: E402
from goals import GoalSelector               # noqa: E402
from legs import detect_people               # noqa: E402
from stack import ScanCleaner, Sighting, Stack, make_controller, sim_config   # noqa: E402
from world import Pose2D                     # noqa: E402


def gap_to_person(world):
    x, y, _, _ = world.scene.people[0].state(world.t)
    p = world.poses[-1]
    return math.hypot(x - p.x, y - p.y)


class TestStackInScenes(unittest.TestCase):
    def test_empty_aisle_posts_look_like_legs_but_do_not_steer_search(self):
        for side in (-1, 1):
            # Remove all people. Put the last camera fix on a pair of posts.
            world = SimWorld(replace(crowd.clutter_pass(side), people=[]))
            world.advance(1.0)
            stack = Stack(sim_config())
            stack.update(0, Pose2D(0), 0.1, frame=True,
                         target=Sighting(math.atan2(side * 0.71, 0.60), math.hypot(0.60, 0.71)))
            for scan in world.scans:
                pairs = [c for c in detect_people(scan) if c.legs == 2 and c.range < 1.25]
                self.assertGreaterEqual(len(pairs), 2)
                t = float(scan.stamps[-1])
                stack.on_scan(scan, pose_at=Pose2D)
                cmd = stack.update(t, Pose2D(t), 0.1, frame=True)
                self.assertTrue(stack.selector.look_here)
                self.assertFalse(stack.selector.pass_look.moving)
                self.assertEqual(cmd.speed_mps, 0)

    @patch("sim_world.CAMERA_FPS", crowd.FPS)
    def test_delayed_follow_with_people_and_furniture(self):
        for scene in crowd.scenes():
            with self.subTest(scene=scene.name):
                trial = crowd.trial(replace(scene, range_noise=0.05, bearing_noise=math.radians(1)), seed=0)
                self.assertFalse(trial["falls"])
                self.assertEqual(trial["touch_ticks"], 0)
                self.assertLess(trial["end_gap"], 2.5)
                if scene.name != "crowd-block":  # a detour needs turns in both directions
                    self.assertLessEqual(trial["reversals"], 1)

    @patch("sim_world.CAMERA_FPS", crowd.FPS)
    def test_delayed_chair_detour_keeps_the_target(self):
        # Before tuning, this approach lost sight of the target and ended 4.6 m away.
        world, detours = crowd.drive(tune_rmp.case(1), 1, make_controller(5))
        self.assertGreater(detours, 0)
        self.assertFalse(world.fallen())
        self.assertEqual(world.contacts, 0)
        self.assertLess(gap_to_person(world), 2.5)
        # A detour may turn the camera off them (Tom, 2026-12-14): 86% of
        # frames have them in view here, against 90% when it kept facing them.
        self.assertGreater(sum(truth[0][1] for _, _, truth in world.frames), 0.8 * len(world.frames))

    @patch("sim_world.CAMERA_FPS", crowd.FPS)
    def test_close_pass_is_found_again_without_driving(self):
        # Before the full turn it looked 35 deg each side, then stood with its
        # back to them until the search limit (the robot, 2026-12-13).
        for side in (-1, 1):
            with self.subTest(side=side):
                ctrl = make_controller(5)
                step = ctrl.step
                searches = []

                def observe(t, pose, scan, detections, dt):
                    cmd = step(t, pose, scan, detections, dt)
                    if ctrl.stack.selector.look_here:
                        searches.append((math.hypot(pose.x, pose.y), cmd.speed_mps))
                    return cmd

                ctrl.step = observe
                world, _ = crowd.drive(crowd.pass_scene(side), 0, ctrl)
                self.assertFalse(world.fallen())
                self.assertEqual(world.contacts, 0)
                self.assertTrue(ctrl.stack.estimate.seen)
                self.assertLess(gap_to_person(world), GoalSelector.FOLLOW_DISTANCE + 0.5)
                # Check the whole search. Once confirmed, it now resumes
                # following well before the old fixed 8 s cutoff.
                self.assertTrue(searches)
                self.assertLess(max(d for d, _ in searches), 0.3)
                self.assertEqual(max(abs(v) for _, v in searches), 0)

    @patch("sim_world.CAMERA_FPS", crowd.FPS)
    def test_keeps_up_with_a_slow_walk(self):
        # At the 0.5 m/s limit it held 0.48 and they drew away 7 cm every
        # second: 3.8 m ahead after 30 s. The gap it settles at is the follow
        # distance plus their speed over FollowController.SPEED_GAIN.
        # (The page's speed control, turned up from where it starts.)
        ctrl = make_controller(5)
        ctrl.stack.set_speed_limit(0.6)
        world, _ = crowd.drive(crowd.walk_away_scene(), 0, ctrl)
        settled = GoalSelector.FOLLOW_DISTANCE + crowd.WALK_AWAY_SPEED / FollowController.SPEED_GAIN
        gap = gap_to_person(world)
        speed = (world.poses[-1].x - world.poses[-2001].x) / 10.0
        print(f"walk-away at {crowd.WALK_AWAY_SPEED} m/s: gap {gap:.2f} m after {world.t:.0f} s "
              f"(settles at {settled:.2f}), robot's last 10 s at {speed:.2f} m/s")
        self.assertFalse(world.fallen())
        self.assertEqual(world.contacts, 0)
        self.assertLess(gap, settled + 0.3)
        self.assertGreater(speed, crowd.WALK_AWAY_SPEED - 0.03)

    def test_chair_reached_without_touching(self):
        summary, world = rs.run(SCENES["chair"], controller=make_controller(3))
        self.assertEqual(summary["contact_ticks"], 0)
        self.assertFalse(summary["fell"])
        self.assertLess(gap_to_person(world), GoalSelector.FOLLOW_DISTANCE + 0.3)

    def test_blind_corner_keeps_them(self):
        # Today's app (condition 1) loses them at the corner and ends 5 m off.
        summary, world = rs.run(SCENES["blind-corner"], controller=make_controller(5))
        self.assertEqual(summary["contact_ticks"], 0)
        self.assertLess(gap_to_person(world), GoalSelector.FOLLOW_DISTANCE + 0.5)

    @patch("sim_world.CAMERA_FPS", 15)
    def test_u_turn_behind_a_bench(self):
        # Dec 13, 17:23. The scanner could keep updating the track while
        # Follow held the wheels still waiting for a camera box.
        ctrl = make_controller(5)
        ctrl.stack.selector.FOLLOW_DISTANCE = 1.0
        world, _ = crowd.drive(crowd.turn_scene(), 0, ctrl, delay=0.08)
        self.assertFalse(world.fallen())
        self.assertEqual(world.contacts, 0)
        self.assertGreater(max(p.x for p in world.poses), 4.12)  # cleared the end
        self.assertEqual(ctrl.stack.selector.mode, "follow")
        self.assertTrue(ctrl.stack._has_box)
        self.assertLess(gap_to_person(world), 1.5)

    def test_t_junction_keeps_them(self):
        summary, world = rs.run(SCENES["t-junction"], controller=make_controller(5))
        self.assertEqual(summary["contact_ticks"], 0)
        self.assertLess(gap_to_person(world), GoalSelector.FOLLOW_DISTANCE + 0.5)


class TestTiltFilterInTheSim(unittest.TestCase):
    def test_braking_floor_hits_are_removed(self):
        # The sim robot stands leaning back 2.8 deg: its scan plane dips behind
        # it at rest, more when braking, and ahead when speeding up.
        _, world = rs.run(SCENES["braking"])
        cfg = sim_config()
        cleaner = ScanCleaner(height=cfg.lidar_height, tilt_margin=cfg.tilt_margin,
                              level_pitch=cfg.level_pitch)
        floor_before = floor_after = walls = walls_lost = 0
        for scan, (labels, _) in zip(world.scans, world.scan_truth):
            poses = [p for p in world.poses if scan.stamps[0] - 0.05 <= p.t <= scan.stamps[-1] + 0.05]
            clean = cleaner.clean(scan, poses)
            floor = labels == HIT_FLOOR
            wall = (labels == HIT_WALL) & np.isfinite(scan.ranges)
            floor_before += int(np.isfinite(scan.ranges[floor]).sum())
            floor_after += int(np.isfinite(clean.ranges[floor]).sum())
            walls += int(wall.sum())
            walls_lost += int((wall & ~np.isfinite(clean.ranges)).sum())
        self.assertGreater(floor_before, 1000)
        self.assertEqual(floor_after, 0)
        self.assertLess(walls_lost / walls, 0.05)


if __name__ == "__main__":
    unittest.main()
