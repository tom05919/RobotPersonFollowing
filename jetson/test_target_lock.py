"""Tests for keeping hold of the person being followed (jetson/target_lock.py),
from the ways the tracker lost them on the robot: their legs taken for two
people, a new number when they came close, boxes inside their box, stepping
out of view and back.

    python3 -m unittest jetson/test_target_lock.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from target_lock import (LOOK_FAR, LOOK_MARGIN, LOOK_NEAR, LOST_S, TargetLock, look,  # noqa: E402
                         similarity, whole_people)
from test_geometry import person_box                                        # noqa: E402

BINS = 28                                   # look()'s histogram length


def colours(**weights):
    """A look: histogram with weight on the bins named, e.g. colours(red=0.5, blue=0.5)."""
    at = {"red": 2, "green": 8, "blue": 14, "yellow": 5, "skin": 1, "black": 24, "white": 27}
    h = np.full(BINS, 0.001)
    for name, w in weights.items():
        h[at[name]] += w
    return h / h.sum()


ME = colours(red=0.45, blue=0.45, skin=0.1)          # red shirt, blue jeans
MY_LEGS = colours(blue=0.9, black=0.1)
OTHER = colours(green=0.45, black=0.45, skin=0.1)    # green shirt, black trousers
LOOKALIKE = colours(red=0.43, blue=0.47, skin=0.1)

STRANGER_IN_JEANS = colours(green=0.45, blue=0.45, skin=0.1)   # half like me: 0.55

WHOLE = (560.0, 120.0, 720.0, 690.0)                 # standing ~2.3 m away
LEFT_LEG = (575.0, 400.0, 635.0, 690.0)              # inside WHOLE
RIGHT_LEG = (645.0, 400.0, 705.0, 690.0)
FRAME_S = 0.1


class Clock:
    def __init__(self):
        self.now = 100.0

    def tick(self, seconds=FRAME_S):
        self.now += seconds
        return self.now


class TestTargetLock(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.lock = TargetLock()
        self.lock.lock((1, WHOLE, ME), self.clock.now)

    def update(self, people, seconds=FRAME_S):
        return self.lock.update(people, self.clock.tick(seconds))

    def test_keeps_the_same_track(self):
        moved = (580.0, 120.0, 740.0, 690.0)
        self.assertEqual(self.update([(1, moved, ME), (2, (100, 100, 250, 600), OTHER)]), moved)
        self.assertEqual(self.lock.track_id, 1)

    def test_legs_taken_for_two_people_are_still_me(self):
        # Close up the tracker drops the whole box and starts two new ones on the legs.
        got = self.update([(5, LEFT_LEG, MY_LEGS), (6, RIGHT_LEG, MY_LEGS)])
        self.assertEqual(got, (575.0, 400.0, 705.0, 690.0), "both legs, one person")
        self.assertIn(self.lock.track_id, (5, 6))
        for _ in range(20):                               # and it stays that way
            got = self.update([(5, LEFT_LEG, MY_LEGS), (6, RIGHT_LEG, MY_LEGS)])
        self.assertEqual(got, (575.0, 400.0, 705.0, 690.0))

    def test_new_number_in_the_same_place_carries_on(self):
        nearer = (540.0, 60.0, 740.0, 715.0)
        self.assertEqual(self.update([(9, nearer, ME)]), nearer)
        self.assertEqual(self.lock.track_id, 9)

    def test_boxes_inside_my_box_are_part_of_me(self):
        people = [(1, WHOLE, ME), (5, LEFT_LEG, MY_LEGS), (6, RIGHT_LEG, MY_LEGS)]
        self.assertEqual(self.update(people), WHOLE)
        self.assertEqual(self.lock.members, {1, 5, 6})
        self.assertEqual([p[0] for p in whole_people(people)], [1], "legs hidden on the page")

    def test_moves_from_a_leg_to_the_whole_person(self):
        lock = TargetLock()
        lock.lock((5, LEFT_LEG, MY_LEGS), self.clock.now)          # clicked on a leg
        got = lock.update([(5, LEFT_LEG, MY_LEGS), (8, WHOLE, ME)], self.clock.tick())
        self.assertEqual(got, WHOLE)
        self.assertEqual(lock.track_id, 8)

    def test_the_box_carrying_me_is_kept_apart_from_my_parts(self):
        # The union of my parts can take in someone stepping out from behind
        # me (seen in the sim, lookalike seed 1); where I am is the box
        # carrying me.
        beside = (500.0, 300.0, 600.0, 690.0)                 # half in my box, half out
        self.update([(1, WHOLE, ME), (3, beside, ME)])
        self.assertEqual(self.lock.carrier, WHOLE)
        self.assertIsNone(TargetLock().carrier)

    def test_clicked_on_a_leg_moves_to_my_whole_box_even_if_the_legs_stop_short(self):
        # Clicked when only my legs were boxed (ending 9% of me above my feet).
        h = WHOLE[3] - WHOLE[1]
        left = (575.0, 400.0, 635.0, WHOLE[3] - 0.09 * h)
        right = (645.0, 400.0, 705.0, WHOLE[3] - 0.09 * h)
        lock = TargetLock()
        lock.lock((5, left, MY_LEGS), self.clock.now)
        for _ in range(3):
            got = lock.update([(5, left, MY_LEGS), (6, right, MY_LEGS), (8, WHOLE, ME)],
                              self.clock.tick())
        self.assertEqual(got, WHOLE)
        self.assertEqual(lock.track_id, 8)

    def test_ignores_someone_else_in_the_same_place(self):
        self.assertIsNone(self.update([(9, WHOLE, OTHER)]))
        self.assertTrue(self.lock.locked, "still looking for me")

    def test_does_not_take_in_a_neighbour(self):
        beside = (700.0, 110.0, 870.0, 690.0)                     # overlaps my box a little
        got = self.update([(1, WHOLE, ME), (2, beside, ME)])      # even dressed like me
        self.assertEqual(got, WHOLE)
        self.assertEqual(self.lock.members, {1})

    def test_finds_me_again_after_stepping_out(self):
        for _ in range(40):                                       # 4 s out of view
            self.assertIsNone(self.update([(2, (100, 100, 250, 600), OTHER)]))
        back = (900.0, 150.0, 1050.0, 680.0)                      # back on the other side
        got = self.update([(2, (100, 100, 250, 600), OTHER), (14, back, ME)])
        self.assertEqual(got, back)
        self.assertEqual(self.lock.track_id, 14)

    def test_after_stepping_out_two_lookalikes_is_too_close_to_call(self):
        for _ in range(40):
            self.update([])
        a, b = (100.0, 100.0, 250.0, 600.0), (900.0, 150.0, 1050.0, 680.0)
        self.assertIsNone(self.update([(20, a, ME), (21, b, LOOKALIKE)]))

    def test_follows_my_look_when_two_people_swap_numbers(self):
        mine, theirs = (560.0, 120.0, 720.0, 690.0), (760.0, 120.0, 920.0, 690.0)
        self.update([(1, mine, ME), (2, theirs, OTHER)])
        got = self.update([(2, mine, ME), (1, theirs, OTHER)])    # crossing: numbers swapped
        self.assertEqual(got, mine)
        self.assertEqual(self.lock.track_id, 2)

    def test_my_number_on_someone_a_bit_like_me_does_not_take_them(self):
        mine, beside = (560.0, 120.0, 720.0, 690.0), (730.0, 120.0, 890.0, 690.0)
        bit = colours(red=0.15, black=0.75, skin=0.1)             # a red logo, black clothes
        self.assertTrue(0.35 < self.lock.likeness(bit) < LOOK_NEAR)
        got = self.update([(1, beside, bit), (2, mine, ME)])
        self.assertEqual(got, mine, "stay with my look, and never one box round us both")
        self.assertEqual(self.lock.track_id, 2)

    # Someone in jeans near me, boxes projected from where people stand: a box
    # that's part of me ends where my feet are; someone nearer or further
    # away has their feet lower or higher in the picture.

    def relock(self, z=2.3):
        me = person_box(z)
        self.lock.lock((1, me, ME), self.clock.now)
        return me

    def test_someone_walking_behind_me_is_not_part_of_me(self):
        me = self.relock()
        for i in range(40):                                    # 4 m away, walking across
            behind = person_box(4.0, cx=600 + 8 * i)
            got = self.update([(1, me, ME), (3, behind, STRANGER_IN_JEANS)])
            self.assertEqual(got, me, f"frame {i}")
            self.assertNotIn(3, self.lock.members)

    def test_someone_crossing_in_front_of_me_does_not_take_the_lock(self):
        me = self.relock()
        for i in range(10):                                    # 1.5 m away, covering me
            front = person_box(1.5, cx=560 + 16 * i, half_width_px=95)
            front = (front[0], max(front[1], 0.0), front[2], front[3])
            self.update([(1, me, ME), (2, front, STRANGER_IN_JEANS)])
            self.assertEqual(self.lock.track_id, 1, f"frame {i}")
        for i in range(10):                                    # it hides me now
            front = person_box(1.5, cx=640, half_width_px=95)
            self.update([(2, (front[0], 0.0, front[2], front[3]), STRANGER_IN_JEANS)])
            self.assertNotEqual(self.lock.track_id, 2, f"hidden frame {i}")

    def test_someone_in_jeans_turning_up_beside_where_i_was_is_not_me(self):
        self.relock()
        for _ in range(15):                                    # I've gone: 1.5 s
            self.update([])
        beside = person_box(2.3, cx=640 + 170)
        self.assertIsNone(self.update([(41, beside, STRANGER_IN_JEANS)]))

    def test_someone_my_size_in_front_of_me_is_not_the_whole_of_me(self):
        # Passing someone in jeans at about my distance: their box holds mine and
        # ends at my feet, but it's a person my height, not the rest of me.
        me = self.relock()
        them = person_box(2.25, cx=650, half_width_px=75)
        self.assertEqual(self.update([(1, me, ME), (2, them, STRANGER_IN_JEANS)]), me)
        self.assertEqual(self.lock.track_id, 1)
        self.assertEqual(self.lock.members, {1})

    def test_someone_seen_beside_me_is_never_taken_for_me(self):
        # Even dressed just like me, and however long I'm gone: they were
        # someone else while I was in view.
        me = self.relock()
        beside = person_box(2.6, cx=900)
        for _ in range(5):
            self.update([(1, me, ME), (3, beside, LOOKALIKE)])
        for i in range(60):                                    # I'm hidden 6 s
            self.assertIsNone(self.update([(3, beside, LOOKALIKE)]), f"frame {i}")
        back = person_box(2.3, cx=400)
        self.assertEqual(self.update([(3, beside, LOOKALIKE), (12, back, ME)]), back)

    def test_my_own_extra_boxes_carry_me_when_my_box_goes(self):
        # Boxes that first turn up inside my box are bits of me even if they
        # fail the tests for "part of me": legs ending a bit above my box's
        # bottom, a near copy of my box. Left alone, they carry me on.
        me = self.relock()
        h = me[3] - me[1]
        legs = [(5, (585.0, me[1] + 0.45 * h, 640.0, me[3] - 50.0), MY_LEGS),
                (6, (642.0, me[1] + 0.45 * h, 697.0, me[3] - 50.0), MY_LEGS)]
        copy = (7, (me[0] + 4, me[1] + 3, me[2] + 2, me[3] - 2), ME)
        for _ in range(5):
            self.update([(1, me, ME), copy] + legs)
        self.assertIsNotNone(self.update(legs), "only my legs left")
        self.assertIn(self.lock.track_id, (5, 6))
        self.relock()
        for _ in range(5):
            self.update([(1, me, ME), copy])
        self.assertIsNotNone(self.update([copy]), "only the copy left")
        self.assertEqual(self.lock.track_id, 7)

    def test_someone_who_walked_in_from_outside_my_box_never_carries_me(self):
        me = self.relock()
        for i in range(12):                                    # walks in behind me from the right
            behind = person_box(2.8, cx=900 - 25 * i)
            self.update([(1, me, ME), (3, behind, STRANGER_IN_JEANS)])
        behind = person_box(2.8, cx=600)
        for i in range(30):                                    # I'm hidden; they're still there
            self.assertIsNone(self.update([(3, behind, STRANGER_IN_JEANS)]), f"frame {i}")

    def test_an_implausible_box_never_carries_me(self):
        # The world model says I can't be there (seen in the sim, crossing,
        # 2026-12-10: my number moved onto someone passing close in front, who
        # looked 0.96 like me by colour).
        far = person_box(1.0, cx=150)
        not_far = lambda box: box != far
        self.assertIsNone(self.lock.update([(1, far, ME)], self.clock.tick(), plausible=not_far))
        self.assertEqual(self.lock.box, WHOLE)                 # still where it last saw me
        self.assertIsNone(self.lock.update([(1, far, ME), (7, far, ME)], self.clock.tick(),
                                           plausible=not_far))

    def test_with_my_number_elsewhere_a_box_where_i_am_carries_me(self):
        far = person_box(1.0, cx=150)
        got = self.lock.update([(1, far, ME), (5, WHOLE, ME)], self.clock.tick(),
                               plausible=lambda box: box != far)
        self.assertEqual(got, WHOLE)
        self.assertEqual(self.lock.track_id, 5)

    def test_without_a_check_my_number_still_carries_me(self):
        far = person_box(1.0, cx=150)
        self.assertEqual(self.update([(1, far, ME)]), far)

    def test_lets_go_after_a_long_time_lost(self):
        self.update([], seconds=LOST_S + 0.5)
        self.assertFalse(self.lock.locked)
        self.assertIsNone(self.update([(14, WHOLE, ME)]), "needs a new click")

    def test_clear(self):
        self.lock.clear()
        self.assertFalse(self.lock.locked)
        self.assertIsNone(self.update([(1, WHOLE, ME)]))


def scene(shirt, trousers, brightness=1.0, seed=0, size=(720, 1280)):
    """A person (head, shirt, trousers, shoes) on a noisy grey-beige wall, BGR."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.empty((h, w, 3), np.float32)
    img[:] = (150, 160, 170)                                   # wall
    img[500:] = (90, 110, 120)                                  # floor
    x1, x2 = 560, 720
    img[120:200, 610:670] = (140, 170, 220)                     # head (skin)
    img[200:420, x1:x2] = shirt
    img[420:670, x1 + 15:x2 - 15] = trousers
    img[670:690, x1 + 10:x2 - 10] = (20, 20, 20)                # shoes
    img += rng.normal(0, 8, img.shape)
    return np.clip(img * brightness, 0, 255).astype(np.uint8)


RED, GREEN, BLUE_JEANS, BLACK = (40, 40, 200), (60, 160, 50), (140, 80, 40), (30, 30, 30)


class TestLook(unittest.TestCase):
    def test_same_person_in_dimmer_light_matches(self):
        a = look(scene(RED, BLUE_JEANS), WHOLE)
        b = look(scene(RED, BLUE_JEANS, brightness=0.85, seed=1), WHOLE)
        self.assertGreater(similarity(a, b), 0.8)

    def test_different_clothes_do_not_match(self):
        a = look(scene(RED, BLUE_JEANS), WHOLE)
        b = look(scene(GREEN, BLACK, seed=1), WHOLE)
        self.assertLess(similarity(a, b), LOOK_NEAR)

    def test_same_jeans_different_shirt_is_not_found_again_anywhere(self):
        # Half of them matches, so near where you just were they'd pass (where
        # they stand decides then); anywhere else they must not.
        a = look(scene(RED, BLUE_JEANS), WHOLE)
        b = look(scene(GREEN, BLUE_JEANS, seed=1), WHOLE)
        self.assertLess(similarity(a, b), LOOK_FAR)

    def test_legs_close_up_match_the_whole_person(self):
        whole = look(scene(RED, BLUE_JEANS), WHOLE)
        legs = look(scene(RED, BLUE_JEANS, seed=1), (575.0, 420.0, 705.0, 690.0))   # below the shirt
        self.assertGreater(similarity(whole, legs), LOOK_NEAR)

    def test_tiny_box_has_no_look(self):
        self.assertIsNone(look(scene(RED, BLUE_JEANS), (600.0, 300.0, 603.0, 304.0)))

    def test_box_partly_outside_the_picture(self):
        self.assertIsNotNone(look(scene(RED, BLUE_JEANS), (-50.0, -20.0, 200.0, 800.0)))


class StubLook:
    """A look whose looks are plain numbers: likeness 1 - |a - b|."""
    near, far, margin = 0.8, 0.9, 0.05

    @staticmethod
    def similarity(a, b):
        return None if a is None or b is None else 1.0 - abs(a - b)


class TestAppearance(unittest.TestCase):
    """TargetLock takes its likeness and thresholds from the look it's given
    (appearance.Colour or appearance.OSNet); its rules stay the same."""

    def locked(self):
        lock = TargetLock(appearance=StubLook())
        lock.lock((1, WHOLE, 0.0), 0.0)
        return lock

    def test_default_uses_colour_thresholds(self):
        lock = TargetLock()
        self.assertEqual((lock.near, lock.far, lock.margin), (LOOK_NEAR, LOOK_FAR, LOOK_MARGIN))

    def test_stub_decides_near(self):
        # Their number is gone; a new number where they just were: the look's near threshold.
        self.assertIsNotNone(self.locked().update([(2, WHOLE, 0.15)], 0.5))   # likeness 0.85
        self.assertIsNone(self.locked().update([(2, WHOLE, 0.3)], 0.5))       # 0.7 < 0.8

    def test_stub_decides_far(self):
        # Unseen past NEAR_GAP_S: a box anywhere needs the look's far threshold.
        elsewhere = (100.0, 120.0, 260.0, 690.0)
        self.assertIsNone(self.locked().update([(3, elsewhere, 0.15)], 3.0))     # 0.85 < 0.9
        self.assertIsNotNone(self.locked().update([(3, elsewhere, 0.05)], 3.0))  # 0.95

    def test_clear_keeps_the_appearance(self):
        lock = self.locked()
        lock.clear()
        self.assertEqual(lock.far, 0.9)


if __name__ == "__main__":
    unittest.main()
