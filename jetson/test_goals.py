"""Tests for the goal selector (jetson/goals.py).

    python3 -m unittest jetson/test_goals.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry  # noqa: E402
from goals import GoalSelector  # noqa: E402
from world import PersonEstimate, Pose2D  # noqa: E402

DT = 0.1


def Pose(t=0.0, **kw):
    return Pose2D(t, **kw)


def cov(std):
    s = std * std
    return [[s, 0, 0, 0], [0, s, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 0.1]]


def est(t, x, y, vx=0.0, vy=0.0, seen=True, std=0.05, hidden_by="none", trail=()):
    return PersonEstimate(t, (x, y, vx, vy), cov(std), seen, hidden_by, list(trail))


class TestSteadyFollowPoint(unittest.TestCase):
    """On the robot (2026-12-11) a person standing still had velocity noise of
    0.2-0.4 m/s, and their estimate jumped 0.5-1 m when a range came from the
    camera instead of their legs. The set point flipped between 'on the line to
    the robot' and 'behind them along their velocity', 1.2 m each way, and the
    robot chased it. A standing person's set point must hold still."""

    def test_velocity_noise_does_not_flip_the_set_point(self):
        s = GoalSelector()
        points = []
        for k in range(30):
            a = 2.0 * k                                   # noise in every direction, 0.3 m/s
            points.append(s.update(est(k * DT, 2.0, 0.0, 0.3 * math.cos(a), 0.3 * math.sin(a)),
                                   Pose(k * DT), k * DT))
        for g in points:
            self.assertAlmostEqual(g.x, 2.0 - GoalSelector.FOLLOW_DISTANCE, places=6)
            self.assertAlmostEqual(g.y, 0.0, places=6)

    def test_reversing_velocity_does_not_steer_away_from_the_person(self):
        s = GoalSelector()
        for k, vy in enumerate((0.6, -0.7, 0.3, -0.1, 1.0)):
            g = s.update(est(k * DT, 2.0, 0.0, vy=vy), Pose(k * DT), k * DT)
            self.assertAlmostEqual(g.x, 2.0 - s.FOLLOW_DISTANCE)
            self.assertAlmostEqual(g.y, 0.0)
            self.assertAlmostEqual(g.face, 0.0)

    def test_the_set_point_moves_no_faster_than_a_person_walks(self):
        s = GoalSelector()
        g0 = s.update(est(0.0, 2.0, 0.0), Pose(), 0.0)
        g1 = s.update(est(DT, 2.0, 1.0), Pose(DT), DT)      # the estimate jumped 1 m in 0.1 s
        moved = math.hypot(g1.x - g0.x, g1.y - g0.y)
        self.assertLessEqual(moved, GoalSelector.GOAL_SPEED * DT + 1e-9)


class TestFollow(unittest.TestCase):
    def test_close_person_never_puts_the_goal_behind_us_or_past_them(self):
        for vx in (0.0, -1.0, 1.0):
            s = GoalSelector()
            s.update(est(0, 3.0, 0.0), Pose(), 0.0)
            g = s.update(est(DT, 0.55, -0.2, vx=vx), Pose(DT), DT)
            self.assertEqual(g.xy, (0.0, 0.0))
            self.assertAlmostEqual(g.face, math.atan2(-0.2, 0.55))

    def test_none_means_no_goal(self):
        self.assertIsNone(GoalSelector().update(None, Pose(), 0.0))

    def test_standing_person_set_point_on_line_to_robot(self):
        g = GoalSelector().update(est(0, 2.0, 0.0), Pose(), 0.0)
        self.assertEqual(g.kind, "follow")
        self.assertAlmostEqual(g.x, 2.0 - GoalSelector.FOLLOW_DISTANCE)
        self.assertAlmostEqual(g.y, 0.0)
        self.assertAlmostEqual(g.face, 0.0)

    def test_walking_person_at_an_angle_keeps_the_gap_on_the_sight_line(self):
        s = GoalSelector()
        g = s.update(est(0, 4.0, 3.0, vy=0.5), Pose(x=1.0, y=-1.0), 0.0)
        self.assertAlmostEqual(g.x, 4.0 - 0.6 * s.FOLLOW_DISTANCE)
        self.assertAlmostEqual(g.y, 3.0 - 0.8 * s.FOLLOW_DISTANCE)
        self.assertAlmostEqual(g.face, math.atan2(4.0, 3.0))

    def test_one_missed_frame_keeps_following(self):
        s = GoalSelector()
        s.update(est(0.0, 2, 0), Pose(), 0.0)
        g = s.update(est(0.1, 2, 0, seen=False), Pose(), 0.1)
        self.assertEqual(g.kind, "follow")


class TestHidden(unittest.TestCase):
    def lose(self, s, t0=0.0, **kw):
        s.update(est(t0, 2, 0, vx=0.4), Pose(), t0)
        s.update(est(t0 + 0.1, 2.0, 0, vx=0.4, seen=False, **kw), Pose(), t0 + 0.1)
        return s.update(est(t0 + 0.5, 2.2, 0, vx=0.4, seen=False, **kw), Pose(), t0 + 0.5)

    def test_structure_goes_to_prediction(self):
        g = self.lose(GoalSelector(), hidden_by="structure")
        self.assertEqual(g.kind, "predicted")
        self.assertAlmostEqual(g.x, 2.2)

    def test_pedestrian_keeps_prediction_longer(self):
        s = GoalSelector()
        self.lose(s, hidden_by="pedestrian")
        g = s.update(est(3.6, 3.0, 0, vx=0.4, seen=False, std=0.3, hidden_by="pedestrian"),
                     Pose(), 3.6)
        self.assertEqual(g.kind, "predicted")

    def test_structure_prediction_runs_out_to_trail(self):
        s = GoalSelector()
        trail = [(0.0, 1.5, 0.0), (0.4, 2.0, 0.0)]
        self.lose(s, hidden_by="structure", trail=trail)
        g = s.update(est(1.0, 2.5, 0, vx=0.4, seen=False, std=0.9,
                         hidden_by="structure", trail=trail), Pose(), 1.0)
        self.assertEqual(g.kind, "trail")
        self.assertEqual((g.x, g.y), (2.0, 0.0))
        self.assertAlmostEqual(g.face, 0.0)       # the way they were walking

    def test_hold_stops_flicker(self):
        s = GoalSelector()
        self.lose(s, hidden_by="structure")
        # Uncertain immediately after the switch to predicted: held for MIN_HOLD_S.
        g = s.update(est(0.6, 2.2, 0, vx=0.4, seen=False, std=2.0,
                         hidden_by="structure"), Pose(), 0.6)
        self.assertEqual(g.kind, "predicted")

    def test_reaching_trail_end_starts_search_then_stop(self):
        s = GoalSelector()
        trail = [(0.0, 1.5, 0.0), (0.4, 2.0, 0.0)]
        self.lose(s, hidden_by="structure", trail=trail)
        hidden = dict(seen=False, std=0.9, hidden_by="structure", trail=trail)
        s.update(est(1.0, 2.5, 0, vx=0.4, **hidden), Pose(), 1.0)
        robot = Pose(x=2.0, y=0.0, heading=0.0)
        g = s.update(est(2.0, 2.9, 0, vx=0.4, **hidden), robot, 2.0)
        self.assertEqual(g.kind, "viewpoint")
        g = s.update(est(31.0, 9, 0, vx=0.4, **hidden), robot, 31.0)
        self.assertEqual(g.kind, "stop")


def close_loss(est_xy, seconds, **selector):
    """Lose them up close with the robot at the origin facing +x, then turn
    (instantly) to each look the selector asks for. Returns the selector, the
    goals cycle by cycle, and the looks in order (degrees, repeats dropped)."""
    s = GoalSelector(**selector)
    robot = Pose()
    s.lose_nearby(est(0, *est_xy), robot, 0)
    goals, looks = [], []
    for k in range(round(seconds / DT)):
        t = k * DT
        g = s.update(est(t, *est_xy, seen=False), robot, t, grid=object())
        robot.heading = g.face
        goals.append(g)
        if not looks or looks[-1] != round(math.degrees(g.face)):
            looks.append(round(math.degrees(g.face)))
    return s, goals, looks


class TestCloseLoss(unittest.TestCase):
    """Their box left the picture inside the gap. On the robot (2026-12-13) he
    walked past its right side 0.4 m away: it looked left, then right, each 35
    deg, and stood facing that way for 18 s while he was beside it."""

    def test_prediction_only_aims_the_first_look_and_a_turn_can_override_it(self):
        s = GoalSelector()
        robot = Pose(x=1.0, y=2.0)
        s.lose_nearby(est(0, 1.5, 2, vx=-1, vy=1), robot, 0)
        hidden = est(0, 1.5, 2, seen=False)
        first = s.update(hidden, robot, 0, visual=False)
        self.assertEqual((first.kind, first.xy), ("viewpoint", (1.0, 2.0)))
        self.assertAlmostEqual(first.face, math.pi / 2)
        s.observe_pairs(0.1, [(1.5, 1.9)])
        s.observe_pairs(0.2, [(1.5, 1.75)])
        turn = s.update(hidden, robot, 0.2, visual=False)
        self.assertAlmostEqual(turn.face, math.atan2(-0.25, 0.5))
        self.assertEqual(turn.xy, first.xy)

    def test_look_at_recent_mover_before_unknown_pair_and_sweep_past_posts(self):
        s = GoalSelector()
        robot = Pose()
        post = (-0.5, 0)
        for k in range(26):
            s.observe_pairs(k / 10, [post])
        s.lose_nearby(est(2.5, 0.5, 0), robot, 2.5)
        hidden = est(2.5, 0.5, 0, seen=False)
        s.update(hidden, robot, 2.5, visual=False)
        for k in range(26, 36):
            s.observe_pairs(k / 10, [post, (0, -0.5), (0, 1.2 if k == 26 else 1.0)])
        self.assertAlmostEqual(s.update(hidden, robot, 3.5, visual=False).face, math.pi / 2)
        robot.heading = math.pi / 2
        s.update(hidden, robot, 3.6, visual=False)
        for k in range(36, 48):
            s.observe_pairs(k / 10, [post, (0, -0.5), (0, 1.0)])
        # Both remaining pairs are now stationary. Continue the full sweep.
        self.assertAlmostEqual(s.update(hidden, robot, 4.7, visual=False).face,
                               math.pi / 2 + s.NEAR_LOOK_ANGLE)

    def test_first_looks_keep_the_last_bearing_in_the_camera(self):
        s, goals, looks = close_loss((1.23, 0), 2.0)
        self.assertEqual(len(looks), 2)
        self.assertLess(max(map(abs, looks)), 50)
        self.assertGreater(max(map(abs, looks)), 0)

    def test_only_unique_moving_pairs_can_redirect_a_close_search(self):
        s = GoalSelector()
        robot = Pose()
        s.lose_nearby(est(0, 0.5, 0), robot, 0)
        hidden = est(0, 0.5, 0, seen=False)

        def look(t, *pairs):
            s.observe_pairs(t, pairs)
            return s.update(hidden, robot, t, visual=False).face

        self.assertEqual(look(0.1, (0.4, 0.3)), 0)
        self.assertEqual(look(0.2, (0.4, 0.3)), 0)   # stationary
        self.assertEqual(look(0.3, (0.2, 0.4), (0.5, 0.5)), 0)
        self.assertEqual(look(0.4, (-2, -1)), 0)     # out of reach
        self.assertAlmostEqual(look(0.5, (0, 0.5)), math.pi / 2)
        self.assertAlmostEqual(look(0.6, (-0.2, 0.5), (0.2, 0.5)), math.pi / 2)
        # A one-frame glimpse takes priority without losing the leg track.
        glimpse = s.update(est(0.65, 0, -0.5), robot, 0.65)
        self.assertEqual(glimpse.kind, "viewpoint")
        self.assertAlmostEqual(glimpse.face, -math.pi / 2)
        robot.heading = math.atan2(0.5, -0.2)
        self.assertAlmostEqual(look(0.7, (-0.2, 0.5)), robot.heading)
        look(1.1)
        self.assertGreater(look(2.1, (-0.2, 0.5)), robot.heading)  # resumed sweep
        self.assertEqual(s.update(hidden, robot, 30.1, visual=False).kind, "stop")

    def test_looks_first_to_the_side_their_box_left(self):
        for side in (1, -1):
            bearing = side * math.radians(20)
            s, goals, looks = close_loss((math.cos(bearing), math.sin(bearing)), 2.0)
            self.assertEqual(looks, [side * 20, side * 55], f"side {side}")

    def test_looks_all_the_way_round_without_driving(self):
        s, goals, looks = close_loss((1.0, 0), 12.0)
        for g in goals:
            self.assertEqual((g.kind, g.xy), ("viewpoint", (0.0, 0.0)))
        half_view = geometry.HFOV_DEG / 2
        for bearing in range(-180, 180, 5):
            off = min(abs((bearing - look + 180) % 360 - 180) for look in looks)
            self.assertLessEqual(off, half_view, f"{bearing} deg never in the picture: looks {looks}")
        self.assertTrue(s.looks_done)

    def test_hands_over_to_the_frontier_search_after_the_full_turn(self):
        class Fixed:
            def choose(self, grid, est_, robot, t, lost):
                return (5.0, 1.0, 0.3)
        s, goals, looks = close_loss((1.0, 0), 12.0, searcher=Fixed())
        away = next(i for i, g in enumerate(goals) if g.xy != (0.0, 0.0))
        self.assertEqual(len({round(math.degrees(g.face)) for g in goals[:away]}), 6)
        for g in goals[away:]:
            self.assertEqual((g.kind, g.x, g.y, g.face), ("viewpoint", 5.0, 1.0, 0.3))

    def test_a_glimpse_on_the_way_to_a_viewpoint_stops_to_face_them(self):
        class Fixed:
            def choose(self, grid, est_, robot, t, lost):
                return (5.0, 1.0, 0.3)
        s, goals, looks = close_loss((1.0, 0), 12.0, searcher=Fixed())
        robot = Pose(x=1.0, y=0.2)
        g = s.update(est(12.0, 1.0, 2.2), robot, 12.0, grid=object())
        self.assertEqual((g.kind, g.xy), ("viewpoint", (1.0, 0.2)))
        self.assertAlmostEqual(g.face, math.pi / 2)

    def test_turns_one_way_round(self):
        # No doubling back over what it has already seen: each look is less
        # than half a turn on from the last, the same way every time.
        for side in (1, -1):
            bearing = side * math.radians(20)
            s, goals, looks = close_loss((math.cos(bearing), math.sin(bearing)), 12.0)
            steps = [(b - a + 180) % 360 - 180 for a, b in zip(looks, looks[1:])]
            self.assertTrue(all(side * step > 0 for step in steps), f"side {side}: looks {looks}")


class TestSimpleSearch(unittest.TestCase):

    def test_looks_ahead_then_left_then_right(self):
        s = GoalSelector()
        s.update(est(0.0, 2, 0, vx=0.4), Pose(), 0.0)
        hidden = dict(seen=False, std=0.9, hidden_by="structure")
        s.update(est(0.1, 2.0, 0, vx=0.4, **hidden), Pose(), 0.1)
        s.update(est(0.5, 2.2, 0, vx=0.4, **hidden), Pose(), 0.5)
        s.update(est(1.1, 2.4, 0, vx=0.4, **hidden), Pose(), 1.1)   # -> trail
        robot = Pose(x=2.0, y=0.0, heading=0.0)
        t, faces = 1.7, []
        while t < 8.0:
            g = s.update(est(t, 3, 0, vx=0.4, **hidden), robot, t)
            if g.kind == "viewpoint":
                robot.heading = g.face                 # pretend it turns instantly
                if not faces or abs(faces[-1] - g.face) > 1e-6:
                    faces.append(g.face)
            t += DT
        self.assertEqual([round(math.degrees(f)) for f in faces], [0, 90, -90])


class TestReacquire(unittest.TestCase):
    def test_lidar_can_aim_the_search_but_cannot_end_it(self):
        # In the Dec 13 log, 0.4 s of legs alone cancelled a planned route.
        s = GoalSelector()
        trail = [(0, 2, 0)]
        s.update(est(0, 2, 0, trail=trail), Pose(), 0)
        for t in (0.4, 0.8):
            s.update(est(t, 2, 0, seen=False, trail=trail), Pose(), t, visual=False)
        self.assertEqual(s.mode, "predicted")
        for k in range(9, 35):
            t = k * DT
            g = s.update(est(t, 2, -1, trail=trail), Pose(), t, visual=False)
            self.assertNotEqual(g.kind, "follow")
        self.assertEqual((g.kind, g.xy), ("trail", (2, 0)))
        g = s.update(est(4, 2, -1, trail=trail), Pose(x=2), 4, visual=False)
        self.assertEqual(g.kind, "viewpoint")
        self.assertAlmostEqual(g.face, -math.pi / 2)

    def test_needs_steady_sighting_before_following_again(self):
        s = GoalSelector()
        s.update(est(0.0, 2, 0), Pose(), 0.0)
        s.update(est(0.1, 2, 0, seen=False, hidden_by="structure"), Pose(), 0.1)
        s.update(est(0.5, 2, 0, seen=False, hidden_by="structure"), Pose(), 0.5)
        g = s.update(est(0.6, 2, 0), Pose(), 0.6)
        self.assertEqual(g.kind, "predicted")      # one glimpse isn't enough
        g = s.update(est(1.1, 2, 0), Pose(), 1.1)
        self.assertEqual(g.kind, "follow")

    def test_search_uses_searcher_with_grid(self):
        class Fixed:
            def choose(self, grid, est_, robot, t, lost):
                return (5.0, 1.0, 0.3)
        s = GoalSelector(searcher=Fixed())
        s.update(est(0.0, 2, 0), Pose(), 0.0)
        s.mode, s.mode_since = "viewpoint", 0.0
        s.lost_at = (0.0, 2.0, 0.0, 0.0)
        hidden = dict(seen=False, std=2.0, hidden_by="structure")
        robot = Pose(x=2.0, y=0.0)
        # First it looks round where they were lost, ahead, left, right ...
        t, faces = 1.0, []
        g = s.update(est(t, 2, 0, **hidden), robot, t, grid=object())
        while g.x == 2.0 and t < 20:
            if not faces or faces[-1] != round(math.degrees(g.face)):
                faces.append(round(math.degrees(g.face)))
            robot.heading = g.face
            t += DT
            g = s.update(est(t, 2, 0, **hidden), robot, t, grid=object())
        self.assertEqual(faces, [0, 90, -90])
        # ... then hands over to the frontier search.
        self.assertEqual((g.kind, g.x, g.y, g.face), ("viewpoint", 5.0, 1.0, 0.3))

    def test_look_it_cannot_turn_to_is_skipped(self):
        s = GoalSelector()
        s.update(est(0.0, 2, 0), Pose(), 0.0)
        s.mode, s.mode_since = "viewpoint", 0.0
        s.lost_at = (0.0, 2.0, 0.0, 0.0)
        robot = Pose(x=2.0, y=0.0)                 # never turns
        hidden = dict(seen=False, std=2.0, hidden_by="structure")
        faces = set()
        for k in range(200):
            g = s.update(est(1 + k * DT, 2, 0, **hidden), robot, 1 + k * DT)
            faces.add(round(math.degrees(g.face)))
        self.assertEqual(faces, {0, 90, -90})
        self.assertTrue(s.looks_done)


class TestHeadingAtLoss(unittest.TestCase):
    def test_trail_beats_a_lagging_velocity(self):
        # Walked south (-y), then turned east (+x) through a door: the filter
        # still says mostly south, the trail says east.
        trail = [(0.1 * k, 0.0, -0.1 * k) for k in range(10)]
        trail += [(1.0 + 0.1 * k, 0.1 * (k + 1), -0.9) for k in range(5)]
        s = GoalSelector()
        s.update(est(1.5, 0.5, -0.9, vx=0.2, vy=-0.4, trail=trail), Pose(), 1.5)
        self.assertAlmostEqual(s.lost_at[3], 0.0, places=3)

    def test_trail_jump_is_ignored(self):
        # Walking east, then a bad range throws the estimate 0.7 m north in
        # one step, and it drifts back south: the heading is still eastish.
        trail = [(0.1 * k, 0.1 * k, 0.0) for k in range(5)]
        trail += [(0.5, 0.4, 0.7), (0.6, 0.42, 0.62), (0.7, 0.44, 0.54)]
        s = GoalSelector()
        s.update(est(0.7, 0.44, 0.54, vx=0.14, vy=-0.46, trail=trail), Pose(), 0.7)
        self.assertLess(abs(s.lost_at[3]), math.radians(45))

    def test_velocity_kept_when_trail_agrees(self):
        trail = [(0.1 * k, 0.1 * k, 0.0) for k in range(10)]
        s = GoalSelector()
        s.update(est(1.0, 0.9, 0.0, vx=0.5, vy=0.1, trail=trail), Pose(), 1.0)
        self.assertAlmostEqual(s.lost_at[3], math.atan2(0.1, 0.5))


if __name__ == "__main__":
    unittest.main()
