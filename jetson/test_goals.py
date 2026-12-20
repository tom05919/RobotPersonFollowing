"""Tests for the goal selector (jetson/goals.py).

    python3 -m unittest jetson/test_goals.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry  # noqa: E402
import random  # noqa: E402
from goals import GoalSelector  # noqa: E402
from person import Sighting  # noqa: E402
from world import PersonEstimate, Pose2D, wrap_angle  # noqa: E402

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
        end = 1.0 + s.SEARCH_LIMIT_S
        g = s.update(est(end, 9, 0, vx=0.4, **hidden), robot, end)
        self.assertEqual(g.kind, "stop")


def close_loss(est_xy, seconds, **selector):
    """Lose them up close with the robot at the origin facing +x, then turn
    to each look the selector asks for as the stack does: at 2 rad/s per rad
    off it (HOLD_TURN_GAIN), at most 60 deg/s (FOLLOW_TURN_DPS), in 20 ms
    steps. Returns the selector, the goals step by step, and the headings
    (rad) after each step."""
    s = GoalSelector(**selector)
    robot = Pose()
    s.lose_nearby(est(0, *est_xy), robot, 0)
    goals, headings = [], []
    for k in range(round(seconds / 0.02)):
        t = k * 0.02
        g = s.update(est(t, *est_xy, seen=False), robot, t, grid=object())
        if g.face is not None and g.xy == (robot.x, robot.y):
            turn = max(-math.radians(60), min(math.radians(60), 2.0 * wrap_angle(g.face - robot.heading)))
            robot.heading = wrap_angle(robot.heading + turn * 0.02)
        goals.append(g)
        headings.append(robot.heading)
    return s, goals, headings


def spin_start(goals, headings):
    """Step where the turn after the first look starts: the goal leads the heading."""
    return next(i for i, (g, h) in enumerate(zip(goals, headings))
                if abs(wrap_angle(g.face - h)) > math.radians(45))


class TestPassDirection(unittest.TestCase):
    def lost(self, angles=(5, 15, 26), headings=(0, 0, 0), ids=(7, 7, 7)):
        s = GoalSelector()
        for i, (angle, heading, tid) in enumerate(zip(angles, headings, ids)):
            p = Pose(heading=math.radians(heading))
            s.observe_frame(0.1 * i, p, [], Sighting(math.radians(angle), track_id=tid))
        s.lose_nearby(est(0.3, 0.5, 0), p, 0.3)
        s.update(est(0.3, 0.5, 0, seen=False), p, 0.3, visual=False)
        return s

    def test_rejected_carrier_only_turns_and_expires(self):
        s = self.lost()
        for i in range(1, 8):
            t = 0.3 + 0.09 * i
            s.observe_frame(t, Pose(), [Sighting(math.radians(39), track_id=7)])
            g = s.update(est(t, 0.5, 0, seen=False), Pose(), t, visual=False)
            self.assertEqual((g.kind, g.xy), ("viewpoint", (0, 0)))
            self.assertAlmostEqual(math.degrees(g.face), 39 if i < 7 else 90)
            self.assertIsNone(s.last_visual)

    def test_broken_track_does_not_pick_up_the_number_again(self):
        for others in ([], [Sighting(0.6, track_id=8)], [Sighting(-0.6, track_id=7)]):
            s = self.lost()
            s.observe_frame(0.31, Pose(), others)
            s.observe_frame(0.4, Pose(), [Sighting(0.6, track_id=7)])
            self.assertIsNone(s.pass_look.box_id)
            self.assertEqual(s.look_side, 1)

    def test_robot_turn_and_changed_id_are_not_passes(self):
        self.assertEqual(self.lost(headings=(0, -10, -21)).pass_look.side, 0)
        self.assertEqual(self.lost(ids=(7, 8, 8)).pass_look.side, 0)
        self.assertEqual(self.lost(angles=(3, 10, 17)).pass_look.side, 0)
        self.assertEqual(self.lost(angles=(-5, -15, -26), headings=(-165, -170, -175)).pass_look.side, -1)

    def test_other_pairs_cannot_reverse_a_pass_when_the_box_disappears(self):
        s = self.lost()
        s.observe_frame(0.4, Pose(), [])
        for t in (3.2, 3.31):
            s.observe_pairs(t, [(0.6, -0.4)])
        g = s.update(est(3.31, 0.5, 0, seen=False), Pose(), 3.31, visual=False)
        self.assertGreater(g.face, 0)
        self.assertIsNotNone(s.spin)

    def test_three_opposite_scans_can_reverse_a_pass_but_three_ticks_cannot(self):
        s = self.lost()
        hidden = est(0.4, 0.5, 0, seen=False)
        s.observe_pairs(0.4, [(0.5, -0.03)])
        s.observe_pairs(0.5, [(0.5, -0.18)])
        for t in (0.5, 0.52, 0.54):
            self.assertGreaterEqual(s.update(hidden, Pose(), t, visual=False).face, 0)
        s.observe_pairs(0.6, [(0.5, -0.30)])
        self.assertGreaterEqual(s.update(hidden, Pose(), 0.6, visual=False).face, 0)
        s.observe_pairs(0.7, [(0.5, -0.42)])
        self.assertLess(s.update(hidden, Pose(), 0.7, visual=False).face, 0)
        self.assertEqual(s.look_side, -1)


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
        # Both remaining pairs are now stationary. The full turn goes on round.
        face = s.update(hidden, robot, 4.7, visual=False).face
        self.assertAlmostEqual(wrap_angle(face - (math.pi / 2 + s.SPIN_LEAD)), 0.0)

    def test_searches_for_a_minute_and_a_half(self):
        # On the robot (2026-12-14) every search stopped at 30 s: too soon.
        s, goals, _ = close_loss((1.0, 0.0), 89.9)
        self.assertNotEqual(goals[-1].kind, "stop")
        robot = Pose()
        self.assertEqual(s.update(est(90.1, 1.0, 0.0, seen=False), robot, 90.1, grid=object()).kind, "stop")

    def test_first_look_holds_their_last_bearing_before_turning_round(self):
        for bearing in (0.0, math.radians(20), math.radians(-40)):
            s, goals, headings = close_loss((math.cos(bearing), math.sin(bearing)), 3.0)
            i = spin_start(goals, headings)
            for g in goals[:i]:
                self.assertAlmostEqual(g.face, bearing)
            held = [k for k in range(i) if abs(wrap_angle(headings[k] - bearing)) < math.radians(15)]
            self.assertGreaterEqual((i - held[0]) * 0.02, GoalSelector.LOOK_DWELL_S - 0.02)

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
        self.assertGreater(wrap_angle(look(2.1, (-0.2, 0.5)) - robot.heading), 0)  # turning on round
        self.assertEqual(s.update(hidden, robot, s.SEARCH_LIMIT_S + 0.1, visual=False).kind, "stop")

    def test_turns_round_toward_the_side_their_box_left(self):
        for side in (1, -1):
            bearing = side * math.radians(20)
            s, goals, headings = close_loss((math.cos(bearing), math.sin(bearing)), 3.0)
            i = spin_start(goals, headings)
            self.assertGreater(side * wrap_angle(headings[i + 10] - headings[i]), 0, f"side {side}")

    def test_turns_all_the_way_round_without_stopping_or_driving(self):
        # One continuous turn at the 60 deg/s cap: every direction spends
        # at least 0.5 s (several frames, enough for the lock) well inside
        # the picture, and the whole turn takes about 6 s, not the 12 s of
        # six held looks.
        for side, bearing in ((1, 0.3), (-1, -0.3)):
            s, goals, headings = close_loss((math.cos(bearing), math.sin(bearing)), 12.0)
            for g in goals:
                self.assertEqual((g.kind, g.xy), ("viewpoint", (0.0, 0.0)))
            i = spin_start(goals, headings)
            done = next(k for k in range(i, len(goals)) if s.looks_done and k > i
                        and abs(wrap_angle(goals[k].face - headings[k])) < 1e-6)
            self.assertLessEqual((done - i) * 0.02, 2 * math.pi / math.radians(60) + 0.5)
            for b in range(-180, 180, 5):
                inside = sum(abs(wrap_angle(math.radians(b) - h)) <= GoalSelector.NEAR_LOOK_ANGLE
                             for h in headings[:done])
                self.assertGreaterEqual(inside * 0.02, 0.5, f"side {side}: {b} deg")
            self.assertTrue(s.looks_done)

    def test_hands_over_to_the_frontier_search_after_the_full_turn(self):
        class Fixed:
            def choose(self, grid, est_, robot, t, lost):
                return (5.0, 1.0, 0.3)
        s, goals, headings = close_loss((1.0, 0), 12.0, searcher=Fixed())
        away = next(i for i, g in enumerate(goals) if g.xy != (0.0, 0.0))
        turned = sum(abs(wrap_angle(b - a)) for a, b in zip(headings[:away], headings[1:away]))
        self.assertGreaterEqual(turned, 2 * math.pi - 0.05)
        for g in goals[away:]:
            self.assertEqual((g.kind, g.x, g.y, g.face), ("viewpoint", 5.0, 1.0, 0.3))

    def test_a_glimpse_on_the_way_to_a_viewpoint_stops_to_face_them(self):
        class Fixed:
            def choose(self, grid, est_, robot, t, lost):
                return (5.0, 1.0, 0.3)
        s, goals, headings = close_loss((1.0, 0), 12.0, searcher=Fixed())
        robot = Pose(x=1.0, y=0.2)
        g = s.update(est(12.0, 1.0, 2.2), robot, 12.0, grid=object())
        self.assertEqual((g.kind, g.xy), ("viewpoint", (1.0, 0.2)))
        self.assertAlmostEqual(g.face, math.pi / 2)

    def test_turns_one_way_round(self):
        # No doubling back over what it has already seen.
        for side in (1, -1):
            bearing = side * math.radians(20)
            s, goals, headings = close_loss((math.cos(bearing), math.sin(bearing)), 12.0)
            i = spin_start(goals, headings)
            steps = [wrap_angle(b - a) for a, b in zip(headings[i:], headings[i + 1:])]
            self.assertTrue(all(side * step >= -1e-9 for step in steps), f"side {side}")

    def test_the_turn_finds_them_wherever_they_stand(self):
        # Their legs gone (blind wedge, or out of range), they stand still
        # somewhere round the robot. Frames at 16 and 6.25 Hz, 20% of their
        # boxes missed, the lock taking six of them: the turn passes over
        # them and it follows them again.
        for fps in (16, 6.25):
            for b, xy in ring(range(-180, 180, 30)):
                missed = []
                for seed in range(10):
                    s, _ = leg_look(fps, lambda t: None, lambda t: (*xy, True),
                                    lock_frames=GoalSelector.OTHER_FRAMES, miss=0.2, seed=seed, seconds=10)
                    if s.mode != "follow":
                        missed.append(seed)
                with self.subTest(fps=fps, at=b):
                    self.assertEqual(missed, [])


TURN = math.radians(60)        # rad/s: the stack's turn cap while it looks round (FOLLOW_TURN_DPS)
VIEW = math.radians(50)        # half of the nominal 100 deg picture (geometry.HFOV_DEG)
STEP = 0.02                    # s per control step (50 Hz)
LOSS = (0.3, 0.32)             # their box left the picture's left edge (47 deg), 0.44 m away


def leg_look(fps, legs, person, lock_frames=None, miss=0.0, seed=0, frames=True, seconds=5.0):
    """A close loss searched with a camera, as on the robot.

    The robot turns toward each goal at the stack's 60 deg/s cap. Scans
    come at 10 Hz with the leg pair legs(t) (an (x, y) or None). Frames
    come at fps: person(t) is None (nobody there) or (x, y, is_target).
    A person inside the 100 deg picture gets a box, missed with
    probability miss (YOLO). The target's box counts as them once
    TargetLock has seen lock_frames of their boxes (None: never, a
    bystander); from then the tracker has them. Returns the selector and
    the steps as (t, goal, heading, legs_in_view, box): legs_in_view is
    None without a frame, else whether a look at legs had them inside
    the picture in this frame; box says a bystander's box was in it.
    """
    rng = random.Random(seed)
    s = GoalSelector()
    robot = Pose()
    s.lose_nearby(est(0, *LOSS), robot, 0)
    boxes, seen, steps = 0, False, []
    next_scan = next_frame = 0.0
    for k in range(round(seconds / STEP)):
        t = k * STEP
        if t >= next_scan - 1e-9:
            xy = legs(t)
            s.observe_pairs(t, [xy] if xy is not None else [])
            next_scan += 0.1
        in_view, visual, box = None, False, False
        who = person(t)
        if frames and t >= next_frame - 1e-9:
            next_frame += 1 / fps
            xy = legs(t)
            in_view = (s.pass_look is not None and s.pass_look.aim() is not None and xy is not None
                       and abs(wrap_angle(math.atan2(xy[1] - robot.y, xy[0] - robot.x) - robot.heading))
                       <= GoalSelector.NEAR_LOOK_ANGLE)
            others = []
            if who is not None:
                bearing = wrap_angle(math.atan2(who[1] - robot.y, who[0] - robot.x) - robot.heading)
                if abs(bearing) <= VIEW and rng.random() >= miss:
                    if who[2]:
                        boxes += 1
                        seen = seen or (lock_frames is not None and boxes >= lock_frames)
                    if who[2] and seen:
                        visual = True
                    else:
                        others.append(Sighting(bearing))
                        box = not who[2]
            s.observe_frame(t, robot, others, Sighting(bearing) if visual else None)
        e = est(t, who[0], who[1]) if seen else est(t, *LOSS, seen=False)
        g = s.update(e, robot, t, grid=object(), visual=visual)
        turn = wrap_angle(g.face - robot.heading) if g.face is not None else 0.0
        robot.heading = wrap_angle(robot.heading + max(-TURN * STEP, min(TURN * STEP, turn)))
        robot.t = t
        steps.append((t, g, robot.heading, in_view, box))
    return s, steps


def walker(spot, speed=1.38):
    """Their legs after the box left: walking on from LOSS to spot at the
    Dec 14 aisle pace (sim/crowd.py aisle_pass), then standing there."""
    def legs(t):
        f = min(1.0, speed * t / math.dist(LOSS, spot))
        return (LOSS[0] + f * (spot[0] - LOSS[0]), LOSS[1] + f * (spot[1] - LOSS[1]))
    return legs


def new_pair(spot):
    """A pair first seen 0.5 s after the loss, standing at spot: their legs
    out of the blind wedge, or a post or a chair seen for the first time."""
    return lambda t: spot if t >= 0.5 else None


def ring(bearings, r=1.5):
    return [(round(math.degrees(b)), (r * math.cos(b), r * math.sin(b))) for b in map(math.radians, bearings)]


# Where they end up: on round the side they left by (as far as behind),
# and the Dec 14 aisle walk. A new pair anywhere the first look didn't
# already cover (next_face skips 40 deg either side of it).
WALKS = [(f"walk to {b}", walker(xy)) for b, xy in ring(range(60, 181, 30))]
WALKS.append(("aisle walk", walker((-1.95, -0.8))))
PAIRS = [(f"pair at {b}", new_pair(xy)) for b, xy in ring(range(-180, 151, 30))
         if abs(wrap_angle(math.radians(b) - math.atan2(LOSS[1], LOSS[0]))) > math.radians(40)]


def answered(steps, legs):
    """(start, end): end is when the goal turned away from the legs (by more
    than 20 deg: the turn's next look is 35 deg on, and a scan lags a walker
    by a few degrees) after they were in the picture; start is the first
    frame of the run of frames with them in the picture up to then."""
    start = None
    for t, g, _, in_view, _ in steps:
        if in_view is False:
            start = None
        elif in_view and start is None:
            start = t
        xy = legs(t)
        if (start is not None and xy is not None and g.face is not None
                and abs(wrap_angle(g.face - math.atan2(xy[1], xy[0]))) > math.radians(20)):
            return start, t
    return start, None


def by_their_boxes(steps, start, fps):
    """The latest a look at a bystander may end: two frames (on 20 ms
    control steps) after the camera has had OTHER_FRAMES of their boxes,
    the first OTHER_S before."""
    boxes = [t for t, _, _, _, box in steps if box and t >= start]
    n = GoalSelector.OTHER_FRAMES
    if len(boxes) < n:
        return math.inf
    return max(boxes[n - 1], boxes[0] + GoalSelector.OTHER_S) + 2 / fps + STEP


class TestLegLookCamera(unittest.TestCase):
    """The camera decides a leg look. In the sim (2026-12-14) a moving pair
    held the camera on a bystander for 2 s, then on a post and a chair for
    about 5 s, while the target stood behind the robot. Turned to the legs,
    the camera tells at once whether anyone is there, and TargetLock within
    a few frames whether it is them. YOLO misses boxes and the lock needs
    several looks, so both answers take a few frames, not one.

    A first look also ends at LOOK_TIMEOUT_S (3 s), which a turn of more
    than about 160 deg at 60 deg/s can reach before the camera answers;
    the turn's next look, 35 deg on, still has the spot in the picture.
    So only the extra looks are checked for not ending too early."""

    def cases(self, who):
        for fps in (16, 6.25):
            for name, legs in WALKS + PAIRS:
                person = {None: lambda t: None,
                          False: lambda t, legs=legs: (*legs(t), False) if legs(t) else None,
                          True: lambda t, legs=legs: (*legs(t), True) if legs(t) else None}[who]
                yield fps, name, legs, person

    def test_a_look_at_legs_with_nobody_there_ends_soon_after_they_are_in_view(self):
        for fps, name, legs, person in self.cases(None):
            with self.subTest(fps=fps, legs=name):
                _, steps = leg_look(fps, legs, person)
                start, end = answered(steps, legs)
                self.assertIsNotNone(end)
                self.assertLessEqual(end - start, GoalSelector.EMPTY_S + 2 / fps)
                if name.startswith("pair"):
                    self.assertGreaterEqual(end - start, GoalSelector.EMPTY_S - 1e-9)   # a few frames, not one

    def test_a_bystander_at_the_legs_ends_the_look_once_the_lock_had_time(self):
        for fps, name, legs, person in self.cases(False):
            with self.subTest(fps=fps, legs=name):
                _, steps = leg_look(fps, legs, person)
                start, end = answered(steps, legs)
                self.assertIsNotNone(end)
                self.assertLessEqual(end, by_their_boxes(steps, start, fps))
                if name.startswith("pair"):
                    self.assertGreaterEqual(end - start, GoalSelector.OTHER_S - 1e-9)

    def test_the_target_at_the_legs_is_kept_while_the_lock_decides(self):
        # The lock takes as many of their boxes as the look waits for
        # (TargetLock accepts a score of 0.63 in six looks).
        for fps, name, legs, person in self.cases(True):
            with self.subTest(fps=fps, legs=name):
                s, _ = leg_look(fps, legs, person, lock_frames=GoalSelector.OTHER_FRAMES, seconds=8)
                self.assertEqual(s.mode, "follow")

    def test_missed_boxes_rarely_drop_the_target(self):
        # A pessimistic 20% of their boxes missed, independently. Count the
        # runs where the camera turned away and lost them.
        for fps, name, legs, person in self.cases(True):
            dropped = sum(leg_look(fps, legs, person, lock_frames=GoalSelector.OTHER_FRAMES,
                                   miss=0.2, seed=seed, seconds=8)[0].mode != "follow" for seed in range(50))
            with self.subTest(fps=fps, legs=name):
                self.assertLessEqual(dropped, 1)      # 2% of runs

    def test_missed_boxes_on_a_bystander_still_end_the_look(self):
        for fps, name, legs, person in self.cases(False):
            for seed in range(20):
                _, steps = leg_look(fps, legs, person, miss=0.2, seed=seed)
                start, end = answered(steps, legs)
                with self.subTest(fps=fps, legs=name, seed=seed):
                    self.assertIsNotNone(end)
                    self.assertLessEqual(end, by_their_boxes(steps, start, fps))

    def test_without_frames_a_leg_look_keeps_its_dwell_and_timeout(self):
        # No camera (a stalled frame loop): the old dwell and timeout decide.
        for name, legs in PAIRS:
            with self.subTest(legs=name):
                _, steps = leg_look(16, legs, lambda t: None, frames=False)
                spot = math.atan2(legs(1)[1], legs(1)[0])
                issued = next(t for t, g, *_ in steps if abs(wrap_angle(g.face - spot)) < 1e-6)
                reached = next(t for t, _, h, *_ in steps
                               if t >= issued and abs(wrap_angle(h - spot)) < math.radians(15))
                end = next(t for t, g, *_ in steps if t > issued and abs(wrap_angle(g.face - spot)) > 1e-6)
                self.assertAlmostEqual(end, min(reached + GoalSelector.LOOK_DWELL_S,
                                                issued + GoalSelector.LOOK_TIMEOUT_S), delta=STEP + 1e-9)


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
