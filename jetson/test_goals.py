"""Tests for the goal selector (jetson/goals.py).

    python3 -m unittest jetson/test_goals.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    the robot' and 'behind them along their velocity', a gap each way, and the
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


class TestStalledTrail(unittest.TestCase):
    """Lab, 2026-12-13: a wrong range put the trail's end 8 m off, past a
    wall. The trail only ended by arriving, so the robot never searched."""
    TRAIL = [(0.0, 7.5, 0.0), (0.4, 8.0, 0.0)]
    HIDDEN = dict(seen=False, std=0.9, hidden_by="structure", trail=TRAIL)

    def on_the_trail(self, searcher=None):
        s = GoalSelector(searcher)
        s.update(est(0.0, 8.0, 0, vx=0.4, trail=self.TRAIL), Pose(), 0.0)
        s.update(est(0.1, 8.0, 0, vx=0.4, **self.HIDDEN), Pose(), 0.1)
        s.update(est(0.5, 8.2, 0, vx=0.4, **self.HIDDEN), Pose(), 0.5)
        g = s.update(est(1.0, 8.4, 0, vx=0.4, **self.HIDDEN), Pose(), 1.0)
        self.assertEqual(g.kind, "trail")
        return s

    def drive(self, s, until, speed=0.0, start=1.0, x=0.0, y=1.0, heading=math.pi / 2, grid=None):
        """Step at 10 Hz with the robot moving along +x at speed. [(t, goal)]."""
        out = []
        for k in range(1, int(round((until - start) * 10)) + 1):
            t = start + k / 10
            robot = Pose(x=x + speed * (t - start), y=y, heading=heading)
            out.append((t, s.update(est(t, 9.0, 0, vx=0.4, **self.HIDDEN), robot, t, grid=grid)))
        return out

    def test_standing_on_a_trail_gives_way_to_a_look_round_from_here(self):
        s = self.on_the_trail()
        goals = self.drive(s, 1.0 + GoalSelector.TRAIL_STALL_S + 1.0)
        kinds = [(round(t, 1), g.kind) for t, g in goals]
        print(f"\n  stalled trail: {kinds[::5]}")
        gave_up = next(t for t, g in goals if g.kind == "viewpoint")
        self.assertAlmostEqual(gave_up, 1.0 + GoalSelector.TRAIL_STALL_S, delta=0.25)   # 10 Hz steps
        self.assertTrue(all(g.kind == "trail" for t, g in goals if t < gave_up))
        t, g = goals[-1]
        self.assertEqual((g.kind, g.x, g.y), ("viewpoint", 0.0, 1.0))   # from where it stands
        self.assertAlmostEqual(g.face, 0.0)                              # first the way they went

    def test_then_the_frontier_search_takes_over(self):
        class Fixed:
            def choose(self, grid, est, robot, t, lost):
                return 5.0, 1.0, 0.3
        s = self.on_the_trail(Fixed())
        goals = self.drive(s, 1.0 + GoalSelector.TRAIL_STALL_S + 3 * GoalSelector.LOOK_TIMEOUT_S + 1.0,
                           grid=object())
        t, g = next((t, g) for t, g in goals if (g.x, g.y) == (5.0, 1.0))
        print(f"\n  stalled trail: frontier search from t={t:.1f} s")
        self.assertTrue(s.looks_done)
        self.assertEqual((g.kind, g.face), ("viewpoint", 0.3))
        self.assertLess(t, GoalSelector.SEARCH_LIMIT_S / 2)

    def test_a_robot_getting_nearer_stays_on_the_trail(self):
        s = self.on_the_trail()
        goals = self.drive(s, 12.0, speed=0.5)       # 5.5 m in 11 s, still 2.7 m short
        self.assertEqual({g.kind for _, g in goals}, {"trail"})

    def test_going_round_by_a_door_is_not_a_stall(self):
        """The route to the trail's end can lead away from it first (sim,
        through-a-slit: the door was 2.5 m to the side). Moving is progress."""
        s = self.on_the_trail()
        goals = self.drive(s, 12.0, speed=-0.5)      # straight away from the trail's end
        self.assertEqual({g.kind for _, g in goals}, {"trail"})

    def test_creeping_is_a_stall(self):
        s = self.on_the_trail()
        goals = self.drive(s, 1.0 + GoalSelector.TRAIL_STALL_S + 1.0,
                           speed=0.5 * GoalSelector.TRAIL_STALL_M / GoalSelector.TRAIL_STALL_S)
        self.assertEqual(goals[-1][1].kind, "viewpoint")

    def test_seen_again_forgets_the_stall(self):
        s = self.on_the_trail()
        self.drive(s, 1.0 + GoalSelector.TRAIL_STALL_S + 1.0)
        t = 20.0
        for k in range(6):
            g = s.update(est(t + k / 10, 3.0, 1.0, trail=self.TRAIL), Pose(x=0.0, y=1.0), t + k / 10)
        self.assertEqual(g.kind, "follow")
        self.assertIsNone(s.search_from)
        self.assertIsNone(s.trail_stood)


class TestSimpleSearch(unittest.TestCase):
    def test_close_search_keeps_last_bearing_in_the_camera(self):
        s = GoalSelector()
        robot = Pose()
        s.lose_nearby(est(0, 1.23, 0), robot, 0)
        angles = []
        for k in range(50):
            t = k * DT
            g = s.update(est(t, 1.23, 0, seen=False), robot, t)
            self.assertEqual(g.xy, (robot.x, robot.y))
            robot.heading = g.face
            angles.append(math.degrees(g.face))
        self.assertLess(max(map(abs, angles)), 50)
        self.assertLess(min(angles), 0)
        self.assertGreater(max(angles), 0)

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
