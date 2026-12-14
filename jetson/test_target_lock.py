"""Tests for keeping hold of the person being followed by how they look
(jetson/target_lock.py): OSNet looks, an online classifier of them against
the people around them, and evidence that builds up per track number. No
position is used to decide who someone is.

Looks here are made-up OSNet-style vectors: unit length, 512 numbers. Two
people share a common part, so they score about 0.33 alike (as in the sim);
two views of one person score about 0.92.

    python3 -m unittest jetson/test_target_lock.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import target_lock                                                         # noqa: E402
from target_lock import LOST_S, TargetLock, whole_people                   # noqa: E402

D = 512
FRAME_S = 0.1


def unit(v):
    return v / np.linalg.norm(v)


_COMMON = unit(np.random.default_rng(100).normal(size=D))


def person(seed, like=None, alike=0.0):
    """A person's base look. like/alike: a look this alike (cosine) to another person's."""
    own = unit(np.random.default_rng(seed).normal(size=D))
    base = unit(0.6 * _COMMON + 0.8 * own)
    if like is not None:
        base = unit(alike * like + np.sqrt(1 - alike ** 2) * base)
    return base


def view(base, seed, noise=0.3):
    """One picture of them: their look plus a little noise (about 0.95 alike to it)."""
    return unit(base + noise * unit(np.random.default_rng(seed).normal(size=D)))


ME, OTHER = person(1), person(2)
OBJECT = unit(np.random.default_rng(3).normal(size=D))     # a chair YOLO took for a person
MY_BOX = (560.0, 120.0, 720.0, 690.0)
OTHER_BOX = (200.0, 130.0, 350.0, 680.0)
FAR_BOX = (900.0, 140.0, 1040.0, 690.0)
LEG = (575.0, 400.0, 635.0, 690.0)                           # inside MY_BOX


class Run:
    """Feeds a TargetLock frames at FRAME_S apart."""

    def __init__(self, click=None, others=()):
        self.lock = TargetLock()
        self.t, self.k = 0.0, 1000
        self.lock.lock((1, MY_BOX, click if click is not None else view(ME, 0)), self.t, others=others)

    def frame(self, *people):
        self.t += FRAME_S
        return self.lock.update(list(people), self.t)

    def v(self, base, noise=0.3):
        self.k += 1
        return view(base, self.k, noise)


class TestTargetLock(unittest.TestCase):
    def test_click_then_carry(self):
        r = Run()
        for _ in range(20):
            self.assertEqual(r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER))), MY_BOX)
        self.assertEqual(r.lock.track_id, 1)

    def test_their_number_on_a_stranger_loses_them(self):
        """Crossing: the tracker moves their number onto someone else while
        they're hidden. That box doesn't look like them, so it's not them."""
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER)))
        for _ in range(20):
            self.assertIsNone(r.frame((1, MY_BOX, r.v(OTHER))))
        self.assertTrue(r.lock.locked)

    def test_back_with_a_new_number(self):
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)))
        for _ in range(20):                                  # out of view for 2 s
            r.frame((2, OTHER_BOX, r.v(OTHER)))
        found = [r.frame((2, OTHER_BOX, r.v(OTHER)), (5, FAR_BOX, r.v(ME))) for _ in range(5)]
        self.assertEqual(found[-1], FAR_BOX)
        self.assertLessEqual(next(i for i, b in enumerate(found) if b is not None), 2)
        self.assertEqual(r.lock.track_id, 5)

    def test_renumbered_takes_over_at_once(self):
        """The tracker gives them a new number (their old one is gone): a box
        that clearly looks like them carries them from its first frame."""
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER)))
        self.assertEqual(r.frame((5, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER))), MY_BOX)
        self.assertEqual(r.lock.track_id, 5)

    def test_a_new_number_on_a_stranger_does_not_take_over(self):
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER)))
        self.assertIsNone(r.frame((5, MY_BOX, r.v(OTHER))))

    def test_a_bystander_gains_nothing_while_they_are_seen(self):
        """Two boxes can't both be them: while they're seen, someone fairly
        alike builds no evidence, so it can't take over the moment they're hidden."""
        fairly_alike = person(5, like=ME, alike=0.78)
        beside = (650.0, 130.0, 800.0, 690.0)          # overlaps them: never learned as a negative
        r = Run()
        for _ in range(30):
            r.frame((1, MY_BOX, r.v(ME)), (2, beside, r.v(fairly_alike)))
        self.assertGreater(r.lock.score(r.v(fairly_alike)), target_lock.NOT_THEM)
        self.assertIsNone(r.frame((2, beside, r.v(fairly_alike))))

    def test_their_legs_are_learned_while_whole(self):
        """Up close only their legs are left. Their leg boxes inside their whole
        box are them in that frame, so they're learned before the whole box goes."""
        legs = unit(0.5 * ME + np.sqrt(0.75) * unit(np.random.default_rng(11).normal(size=D)))
        r = Run()
        for _ in range(20):
            r.frame((1, MY_BOX, r.v(ME)), (3, LEG, r.v(legs)))
        self.assertEqual(r.frame((4, LEG, r.v(legs))), LEG)

    def test_someone_further_back_inside_their_box_is_not_a_part(self):
        """A person standing behind them can sit inside their box in the
        picture, but ends higher up (further away): not one of their parts,
        and never learned as them."""
        behind = (600.0, 200.0, 680.0, 520.0)               # inside MY_BOX, feet 170 px higher
        r = Run()
        for _ in range(20):
            r.frame((1, MY_BOX, r.v(ME)), (2, behind, r.v(OTHER)))
        self.assertEqual(r.lock.members, {1})
        self.assertFalse(any(float(np.dot(p, OTHER)) > 0.6 for p in r.lock.positives))

    def test_someone_right_beside_them_is_not_a_part(self):
        """Someone standing at their shoulder has a box nearly as big as theirs,
        ending at the same height: another person, not one of their parts."""
        beside = (570.0, 130.0, 715.0, 688.0)
        r = Run()
        for _ in range(20):
            r.frame((1, MY_BOX, r.v(ME)), (2, beside, r.v(OTHER)))
        self.assertEqual(r.lock.members, {1})
        self.assertFalse(any(float(np.dot(p, OTHER)) > 0.6 for p in r.lock.positives))

    def test_a_stranger_never_carries_them(self):
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)))
        for _ in range(40):
            self.assertIsNone(r.frame((7, FAR_BOX, r.v(OTHER))))

    def test_an_object_never_carries_them(self):
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER)))
        for _ in range(40):
            self.assertIsNone(r.frame((9, FAR_BOX, r.v(OBJECT))))

    def test_the_classifier_tells_a_lookalike_apart(self):
        """Someone 0.9 alike to them (same clothes, near enough): the
        classifier learns what differs while both are in view."""
        twin = person(4, like=ME, alike=0.9)
        r = Run(others=[(2, OTHER_BOX, view(twin, 50))])
        for _ in range(60):
            self.assertEqual(r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(twin))), MY_BOX)
        self.assertTrue(r.lock.trained)
        mine = np.mean([r.lock.score(r.v(ME)) for _ in range(20)])
        theirs = np.mean([r.lock.score(r.v(twin)) for _ in range(20)])
        self.assertGreater(mine - theirs, 0.3)

    def test_a_tie_goes_to_the_highest_score(self):
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)))
        for _ in range(30):                                  # gone; then two new numbers
            r.frame()
        for _ in range(5):
            got = r.frame((7, OTHER_BOX, r.v(ME, noise=0.45)), (8, FAR_BOX, r.v(ME, noise=0.2)))
        self.assertEqual(got, FAR_BOX)

    def test_no_positive_while_someone_overlaps(self):
        r = Run()
        overlapping = (650.0, 130.0, 800.0, 690.0)          # crosses MY_BOX
        before = len(r.lock.positives)
        for _ in range(20):
            r.frame((1, MY_BOX, r.v(ME)), (2, overlapping, r.v(OTHER)))
        self.assertEqual(len(r.lock.positives), before)
        for _ in range(20):
            r.frame((1, MY_BOX, r.v(ME)), (2, OTHER_BOX, r.v(OTHER)))
        self.assertGreater(len(r.lock.positives), before)

    def test_no_negatives_while_they_are_unseen(self):
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)))
        before = len(r.lock.negatives)
        for _ in range(20):
            r.frame((2, OTHER_BOX, r.v(OTHER)))
        self.assertEqual(len(r.lock.negatives), before)

    def test_learns_new_views_of_them_while_nobody_is_near(self):
        """Their back or a new pose looks unlike the click (cosine about 0.5).
        While nobody's box touches theirs, the tracker can't have swapped
        numbers, so the box keeps them and its looks are learned as them."""
        back = person(6, like=ME, alike=0.55)
        r = Run(others=[(2, FAR_BOX, view(OTHER, 60))])
        for _ in range(30):
            self.assertEqual(r.frame((1, MY_BOX, r.v(back)), (2, FAR_BOX, r.v(OTHER))), MY_BOX)
        self.assertGreater(max(float(np.dot(p, back)) for p in r.lock.positives), 0.85)
        self.assertGreater(r.lock.score(r.v(back)), r.lock.score(r.v(OTHER)) + 0.3)

    def test_after_someone_touches_their_box_nothing_is_learned_until_their_looks_confirm(self):
        """Boxes touching is when the tracker can swap numbers: from then on
        their number is only trusted again once their looks say it's them."""
        r = Run()
        for _ in range(10):
            r.frame((1, MY_BOX, r.v(ME)), (2, FAR_BOX, r.v(OTHER)))
        touching = (700.0, 130.0, 850.0, 690.0)
        for _ in range(3):
            r.frame((1, MY_BOX, r.v(ME)), (2, touching, r.v(OTHER)))
        before = (len(r.lock.positives), len(r.lock.negatives))
        for _ in range(10):                                  # the tracker put their number on the other
            r.frame((1, MY_BOX, r.v(OTHER)))
        self.assertEqual((len(r.lock.positives), len(r.lock.negatives)), before)

    def test_a_blurred_click_takes_the_first_sharp_look(self):
        r = Run(click=None)
        r.lock.click = None                                  # the clicked box was too blurred for a look
        r.lock.lock((1, MY_BOX, None), r.t)
        for _ in range(3):
            self.assertEqual(r.frame((1, MY_BOX, r.v(ME))), MY_BOX)
        self.assertIsNotNone(r.lock.click)

    def test_leg_boxes_are_members(self):
        r = Run()
        box = r.frame((1, MY_BOX, r.v(ME)), (3, LEG, None))
        self.assertEqual(box, MY_BOX)
        self.assertEqual(r.lock.members, {1, 3})
        self.assertEqual(r.lock.carrier, MY_BOX)

    def test_lets_go_after_lost_s(self):
        r = Run()
        r.frame((1, MY_BOX, r.v(ME)))
        while r.t < LOST_S + 0.5:
            r.frame()
        self.assertFalse(r.lock.locked)

    def test_a_box_without_a_look_keeps_their_number(self):
        r = Run()
        for _ in range(5):
            r.frame((1, MY_BOX, r.v(ME)))
        self.assertEqual(r.frame((1, MY_BOX, None)), MY_BOX)

    def test_an_unscored_sliver_cannot_inherit_the_lock_behind_a_cabinet(self):
        r = Run()
        # Same number, with a bystander emerging behind the target.
        clear = (918, 180, 994, 536)
        self.assertEqual(r.frame((1, clear, r.v(ME))), clear)
        partial = (852, 280, 898, 518)
        self.assertEqual(r.frame((1, partial, None)), partial)
        self.assertIsNone(r.frame((1, (833, 311, 866, 505), None)))
        self.assertIsNone(r.frame((1, clear, None)))
        self.assertIsNone(r.frame((1, clear, r.v(OTHER))))
        for _ in range(4):
            match = r.frame((1, clear, r.v(ME)))
        self.assertEqual(match, clear)

    def test_not_locked_before_a_click(self):
        lock = TargetLock()
        self.assertFalse(lock.locked)
        self.assertIsNone(lock.update([(1, MY_BOX, view(ME, 1))], 0.0))


class TestWholePeople(unittest.TestCase):
    def test_leg_inside_a_person_is_dropped(self):
        people = [(1, MY_BOX, None), (3, LEG, None), (2, OTHER_BOX, None)]
        self.assertEqual([p[0] for p in whole_people(people)], [1, 2])


if __name__ == "__main__":
    unittest.main()
