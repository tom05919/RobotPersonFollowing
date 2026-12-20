"""The experimental search changes where to look, never who to follow."""
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import close_pass
from legs import LegCandidate
from pass_search import PassStack
from stack import Sighting, sim_config
from world import Pose2D


def watching():
    stack = PassStack(sim_config())
    for i in range(6):
        t = i / 10
        stack.update(t, Pose2D(t), 0.1, frame=True, target=Sighting(0, 1))
    return stack


class TestClosePass(unittest.TestCase):
    def test_bad_last_fix_does_not_send_it_after_the_estimate(self):
        s = watching()
        s.update(0.6, Pose2D(0.6), 0.1, frame=True, target=Sighting(0.6, 0.5))
        # Camera shows a close pass on the left, fused position is far on the right.
        s.tracker.x[:2] = s.estimate.mean[:2] = (2.2, -0.3)
        for t in (0.7, 0.8, 0.9):
            cmd = s.update(t, Pose2D(t), 0.1, frame=True)
            self.assertTrue(s.selector.look_here)
            self.assertEqual(cmd.speed_mps, 0)
            self.assertFalse(s.estimate.seen)
        self.assertGreater(s.goal.face, math.pi / 2)
        self.assertGreater(cmd.turn_dps, 0)

    def test_rear_pairs_only_guide_the_turn(self):
        for count in (1, 2):
            with self.subTest(pairs=count):
                s = watching()
                pairs = [((x, y), LegCandidate(x, y, 2, 0.4))
                         for x, y in [(-1, 0.7), (-1, -0.7)][:count]]
                for t in (0.6, 0.7):
                    s._pending_legs = (t, pairs, [])
                    cmd = s.update(t, Pose2D(t), 0.1, frame=True)
                    self.assertEqual(cmd.speed_mps, 0)
                    self.assertEqual(s.selector.mode, "viewpoint")
                    self.assertFalse(s.estimate.seen)
                    self.assertAlmostEqual(s.estimate.xy[0], 1)
                    self.assertEqual(s.cue, "pair" if count == 1 and t == 0.7 else None)

    @patch("sim_world.CAMERA_FPS", 15)
    def test_pass_and_jump_recover_without_driving(self):
        for scene, seed in (("pass-right", 0), ("pass-left", 0), ("jump", 2)):
            with self.subTest(scene=scene):
                # Both PR 30 policies predate the leg search and exit turn.
                # Keep the current policy below unpatched.
                with patch("goals._PassLook.LEAD_S", 0.0), patch("goals.GoalSelector.observe_pairs"), \
                        patch("goals._PassLook.exit_side"):
                    old, new = (close_pass.trial((scene, seed, p, 15, 0.08)) for p in ("ty", "stationary"))
                if scene != "jump":
                    current = close_pass.trial((scene, seed, "ty", 15, 0.08))
                    self.assertLess(current["recovery_s"], old["recovery_s"])
                    self.assertEqual(current["peak_mps"], 0)
                self.assertIsNotNone(new["recovery_s"])
                self.assertLess(new["recovery_s"], old["recovery_s"])
                self.assertEqual(new["peak_mps"], 0)
                self.assertLess(new["travel_m"], 0.1)
                self.assertFalse(new["fell"] or new["contact_ticks"])
                self.assertLess(new["end_gap"], 1.7)
