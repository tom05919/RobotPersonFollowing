"""Tests for the follow controller (jetson/follow.py).

    python3 -m unittest jetson/test_follow.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from follow import FollowController, Target   # noqa: E402

DT = 1 / 15                                    # camera rate


def settle(ctrl, target, seconds=5.0):
    out = (0.0, 0.0)
    for _ in range(round(seconds / DT)):
        out = ctrl.update(target, DT)
    return out


class TestFollow(unittest.TestCase):
    def test_centred_at_distance_is_still(self):
        speed, turn = settle(FollowController(), Target(0.0, 0.5))
        self.assertAlmostEqual(speed, 0.0, places=3)
        self.assertAlmostEqual(turn, 0.0, places=3)

    def test_left_target_turns_left(self):
        _, turn = FollowController().update(Target(20.0, 1.5), DT)
        self.assertGreater(turn, 0)
        _, turn = FollowController().update(Target(-20.0, 1.5), DT)
        self.assertLess(turn, 0)

    def test_turn_limited(self):
        _, turn = FollowController().update(Target(89.0, 1.5), DT)
        self.assertLessEqual(turn, FollowController.MAX_TURN)

    def test_far_target_ramps_to_max(self):
        ctrl = FollowController()
        first, _ = ctrl.update(Target(0.0, 6.0), DT)
        self.assertLessEqual(first, FollowController.ACCEL * DT + 1e-9)
        speed, _ = settle(ctrl, Target(0.0, 6.0))
        self.assertAlmostEqual(speed, FollowController.MAX_SPEED, places=3)

    def test_close_target_reverses_limited(self):
        speed, _ = settle(FollowController(), Target(0.0, 0.3))
        self.assertLess(speed, 0)
        self.assertGreaterEqual(speed, -FollowController.MAX_REVERSE)

    def test_closing_gap_brakes_before_reaching_half_a_metre(self):
        ctrl = FollowController()
        settle(ctrl, Target(0.0, 2.0))
        for step in range(1, 16):
            speed, _ = ctrl.update(Target(0.0, 2.0 - 0.07 * step), 0.1)
            self.assertGreaterEqual(speed, 0)
        steady, _ = settle(FollowController(), Target(0.0, 0.95))
        self.assertLess(speed, steady / 2)

    def test_off_centre_slows_forward(self):
        ahead, _ = settle(FollowController(), Target(0.0, 3.0))
        side, _ = settle(FollowController(), Target(30.0, 3.0))
        edge, _ = settle(FollowController(), Target(50.0, 3.0))
        self.assertLess(side, ahead)
        self.assertAlmostEqual(edge, 0.0, places=3)        # turn first, then drive

    def test_lost_target_ramps_down(self):
        ctrl = FollowController()
        settle(ctrl, Target(0.0, 6.0))
        speed, turn = ctrl.update(None, DT)
        self.assertEqual(turn, 0.0)
        self.assertAlmostEqual(speed, FollowController.MAX_SPEED - FollowController.BRAKE * DT)
        speed, turn = settle(ctrl, None)
        self.assertEqual((speed, turn), (0.0, 0.0))

    def test_rate_limit(self):
        # Speeds up at ACCEL at most, slows down at BRAKE at most, and never goes
        # from forward to backward (or back) in one step.
        ctrl = FollowController()
        last = 0.0
        for d in (6.0, 0.2, 6.0, 0.2) * 20:
            speed, _ = ctrl.update(Target(0.0, d), DT)
            slowing = abs(speed) < abs(last) or speed * last < 0
            limit = (FollowController.BRAKE if slowing else FollowController.ACCEL) * DT
            self.assertLessEqual(abs(speed - last), limit + 1e-9)
            self.assertGreaterEqual(speed * last, -1e-12, "jumped across 0")
            last = speed

    def test_brakes_harder_than_it_speeds_up(self):
        ctrl = FollowController()
        settle(ctrl, Target(0.0, 6.0))
        speed, _ = ctrl.update(Target(0.0, FollowController.FOLLOW_DISTANCE), DT)
        self.assertAlmostEqual(speed, FollowController.MAX_SPEED - FollowController.BRAKE * DT)
        self.assertGreater(FollowController.BRAKE, FollowController.ACCEL)
        first, _ = FollowController().update(Target(0.0, 6.0), DT)
        self.assertAlmostEqual(first, FollowController.ACCEL * DT)

    def test_reset(self):
        ctrl = FollowController()
        settle(ctrl, Target(0.0, 6.0))
        ctrl.reset()
        speed, _ = ctrl.update(Target(0.0, 6.0), DT)
        self.assertLessEqual(speed, FollowController.ACCEL * DT + 1e-9)


if __name__ == "__main__":
    unittest.main()
