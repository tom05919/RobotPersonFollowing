"""Tests for the person estimator (jetson/person.py), on hand-made scans.

    python3 -m unittest jetson/test_person.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_scan import person, room, scan  # noqa: E402
from legs import LegCandidate, detect_people  # noqa: E402
from person import (FreezableGallery, PersonTracker, Sighting, freeze_looks,  # noqa: E402
                    fuse)
from target_lock import TargetLock  # noqa: E402
from world import Pose2D  # noqa: E402

DT = 0.1                  # one scan


def leg(x, y, legs=2):
    return LegCandidate(x, y, legs, 0.3)


def sighting_of(pose, xy, box_noise=0.0, rng=None, track_id=1):
    """What the camera reports for a person at odom xy: their bearing, and a
    box-height range off by box_noise (a share)."""
    rx, ry = pose.to_robot(xy)
    r = math.hypot(rx, ry)
    if rng is not None and box_noise:
        r *= 1 + rng.normal(0, box_noise)
    return Sighting(math.atan2(ry, rx), r, track_id, 0.9)


def legs_seen(pose, people_xy, walls=(), seed=0):
    """detect_people() on a scan of people at odom positions, from pose."""
    circles = []
    for xy in people_xy:
        rx, ry = pose.to_robot(xy)
        circles += person(rx, ry, heading=math.atan2(ry, rx) + 0.4)
    return detect_people(scan(circles=circles, walls=walls, seed=seed))


class TestFuse(unittest.TestCase):
    def test_picks_the_cluster_at_the_cameras_bearing(self):
        cands = [leg(1.0, 1.0), leg(2.0, 0.05), leg(3.0, -2.0)]
        det, i = fuse(0.0, Sighting(0.0, None, 7, 0.8), cands)
        self.assertEqual(i, 1)
        self.assertEqual(det.range_source, "legs")
        self.assertAlmostEqual(det.range, math.hypot(2.0, 0.05))
        self.assertEqual(det.track_id, 7)

    def test_box_range_breaks_ties_in_line(self):
        # Two people in line with the camera: the box height says the far one.
        cands = [leg(1.0, 0.0), leg(3.0, 0.05)]
        det, i = fuse(0.0, Sighting(0.0, 2.8), cands)
        self.assertEqual(i, 1)

    def test_falls_back_to_box_height(self):
        det, i = fuse(0.0, Sighting(0.2, 2.5), [leg(1.0, -1.0)])
        self.assertIsNone(i)
        self.assertEqual((det.range, det.range_source), (2.5, "box"))

    def test_bearing_only_without_either(self):
        det, i = fuse(0.0, Sighting(0.2, None, likeness=None), [])
        self.assertIsNone(det.range)
        self.assertIsNone(det.range_source)
        self.assertEqual(det.likeness, 0.0)


class Walk:
    """A person walking at constant velocity in front of a still robot."""

    def __init__(self, start=(1.5, 0.0), vel=(0.5, 0.0), pose=None):
        self.p0, self.v = np.array(start), np.array(vel)
        self.pose = pose or Pose2D(0.0)

    def at(self, t):
        return tuple(self.p0 + self.v * t)


class TestTracker(unittest.TestCase):
    def test_range_from_legs_within_10cm(self):
        # The pass check: 0.5 to 4 m, camera bearing + leg range, walls behind.
        rng = np.random.default_rng(1)
        for d in (0.5, 1.0, 2.0, 3.0, 4.0):
            tr = PersonTracker()
            pose = Pose2D(0.0)
            for k in range(20):
                xy = (d, 0.3 * math.sin(k * 0.2))
                est = tr.update(k * DT, pose, sighting_of(pose, xy, 0.15, rng),
                                legs=legs_seen(pose, [xy], room(6.0), seed=k))
                self.assertEqual(tr.detection.range_source, "legs")
            self.assertLess(math.hypot(est.xy[0] - xy[0], est.xy[1] - xy[1]), 0.10, d)

    def test_box_height_alone_without_a_scan(self):
        rng = np.random.default_rng(2)
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(40):
            est = tr.update(k * DT, pose, sighting_of(pose, (2.0, 0.5), 0.10, rng), legs=None)
        self.assertEqual(tr.detection.range_source, "box")
        self.assertTrue(est.seen)
        self.assertLess(math.hypot(est.xy[0] - 2.0, est.xy[1] - 0.5), 0.25)

    def test_keeps_predicting_through_a_2s_occlusion(self):
        walk = Walk(vel=(0.5, 0.2))
        tr = PersonTracker()
        for k in range(30):                          # 3 s in view
            t = k * DT
            est = tr.update(t, walk.pose, sighting_of(walk.pose, walk.at(t)),
                            legs=legs_seen(walk.pose, [walk.at(t)], seed=k))
        sigma_seen = est.position_sigma
        for k in range(30, 50):                      # 2 s behind a wall: nothing at all
            est = tr.update(k * DT, walk.pose, None, legs=[])
        self.assertFalse(est.seen)
        self.assertEqual(est.hidden_by, "structure")
        truth = walk.at(4.9)
        self.assertLess(math.hypot(est.xy[0] - truth[0], est.xy[1] - truth[1]), 0.3)
        self.assertGreater(est.position_sigma, sigma_seen)
        vx, vy = est.velocity
        self.assertAlmostEqual(vx, 0.5, delta=0.1)
        self.assertAlmostEqual(vy, 0.2, delta=0.1)
        # Seen again: hidden_by goes back to none.
        est = tr.update(5.0, walk.pose, sighting_of(walk.pose, walk.at(5.0)),
                        legs=legs_seen(walk.pose, [walk.at(5.0)]))
        self.assertTrue(est.seen)
        self.assertEqual(est.hidden_by, "none")

    def test_pedestrian_crossing_in_between(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        them = (3.0, 0.0)
        for k in range(20):
            t = k * DT
            ped = (1.5, -1.5 + 0.8 * t)             # walking across, left
            seen = abs(ped[1]) > 0.35                # hides them once in line
            tr.update(t, pose, sighting_of(pose, them) if seen else None,
                      others=[sighting_of(pose, ped, track_id=2)],
                      legs=legs_seen(pose, [them, ped] if seen else [ped], seed=k))
            if not seen:
                break
        for k in range(k + 1, k + 6):
            ped = (1.5, -1.5 + 0.8 * k * DT)
            est = tr.update(k * DT, pose, None, others=[sighting_of(pose, ped, track_id=2)],
                            legs=legs_seen(pose, [ped], seed=k))
        self.assertFalse(est.seen)
        self.assertEqual(est.hidden_by, "pedestrian")

    def test_bystander_off_to_the_side_is_not_a_pedestrian_occlusion(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(10):
            tr.update(k * DT, pose, sighting_of(pose, (3.0, 0.0)),
                      others=[sighting_of(pose, (1.5, 1.5), track_id=2)])
        for k in range(10, 16):
            est = tr.update(k * DT, pose, None, others=[sighting_of(pose, (1.5, 1.5), track_id=2)])
        self.assertEqual(est.hidden_by, "structure")

    def test_legs_alone_keep_them_when_they_walk_behind(self):
        # Out of the camera's view (beside, then behind): the stand-in for the beacon.
        tr, pose = PersonTracker(), Pose2D(0.0)
        bystander = (2.5, 2.5)
        for k in range(10):
            xy = (1.0, 0.5)
            tr.update(k * DT, pose, sighting_of(pose, xy),
                      legs=legs_seen(pose, [xy, bystander], seed=k))
        # Walk round the robot's left side to behind it at 0.5 m/s, never in camera view.
        for k in range(10, 70):
            ang = math.atan2(0.5, 1.0) + (k - 9) * DT * 0.5 / 1.12
            xy = (1.12 * math.cos(ang), 1.12 * math.sin(ang))
            est = tr.update(k * DT, pose, None, legs=legs_seen(pose, [xy, bystander], seed=k))
        self.assertTrue(est.seen)
        self.assertGreater(abs(math.atan2(est.xy[1], est.xy[0])), math.radians(150))
        self.assertLess(math.hypot(est.xy[0] - xy[0], est.xy[1] - xy[1]), 0.15)
        self.assertEqual(len(tr.others), 1)          # the bystander, for W6's push

    def test_legs_alone_wont_guess_between_two_close_clusters(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(10):
            tr.update(k * DT, pose, sighting_of(pose, (2.0, 0.0)), legs=[leg(2.0, 0.0)])
        x_before = tr.x.copy()
        est = tr.update(1.0, pose, None, legs=[leg(2.0, 0.12), leg(2.0, -0.12)])
        self.assertTrue(np.allclose(est.mean[:2], x_before[:2] + x_before[2:] * DT, atol=1e-6))

    def test_legs_alone_wont_jump_to_someone_far_away(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(10):
            tr.update(k * DT, pose, sighting_of(pose, (2.0, 0.0)), legs=[leg(2.0, 0.0)])
        for k in range(10, 15):
            est = tr.update(k * DT, pose, None, legs=[leg(1.0, 1.5)])
        self.assertFalse(est.seen)
        self.assertLess(abs(est.xy[1]), 0.1)

    def test_camera_identity_restarts_a_far_off_filter(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(10):
            tr.update(k * DT, pose, sighting_of(pose, (2.0, 0.0)), legs=[leg(2.0, 0.0)])
        est = tr.update(1.0, pose, sighting_of(pose, (1.0, 2.0)), legs=[leg(1.0, 2.0)])
        self.assertAlmostEqual(est.xy[0], 1.0, delta=0.05)
        self.assertAlmostEqual(est.xy[1], 2.0, delta=0.05)

    def test_odom_frame_while_the_robot_turns_and_drives(self):
        tr = PersonTracker()
        them = (3.0, 1.0)                             # standing still in odom
        for k in range(30):
            t = k * DT
            pose = Pose2D(t, x=0.3 * t, y=0.0, heading=0.4 * t)
            est = tr.update(t, pose, sighting_of(pose, them), legs=legs_seen(pose, [them], seed=k))
        self.assertLess(math.hypot(est.xy[0] - 3.0, est.xy[1] - 1.0), 0.08)
        self.assertLess(est.speed, 0.15)

    def test_bearing_only_pulls_the_estimate_round(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        tr.update(0.0, pose, sighting_of(pose, (2.0, 0.0)))
        for k in range(1, 10):
            est = tr.update(k * DT, pose, Sighting(math.radians(5.0), None))
        self.assertTrue(est.seen)
        self.assertGreater(math.degrees(math.atan2(est.xy[1], est.xy[0])), 3.0)

    def test_bearing_only_holds_the_range(self):
        # Seen on the robot 2026-12-09: no LiDAR, and they walked up to a desk
        # and sat, so their box ran off the bottom of the picture and gave no
        # range. Bearings alone carried the estimate off to 12 m along the line.
        walk = Walk(start=(1.5, 0.0), vel=(0.5, 0.0))
        tr = PersonTracker()
        for k in range(10):                          # 1 s walking away, box range
            t = k * DT
            tr.update(t, walk.pose, sighting_of(walk.pose, walk.at(t)))
        seat = walk.at(0.9)
        for k in range(10, 210):                     # 20 s seated: bearings only
            est = tr.update(k * DT, walk.pose, Sighting(0.0, None))
        self.assertTrue(est.seen)
        self.assertLess(abs(math.hypot(*est.xy) - seat[0]), 0.5)
        # Held loosely: a real range read later still moves them most of the way.
        est = tr.update(21.0, walk.pose, Sighting(0.0, 3.0))
        self.assertGreater(math.hypot(*est.xy), 2.5)

    def test_no_estimate_before_first_seen(self):
        self.assertIsNone(PersonTracker().update(0.0, Pose2D(0.0), None, legs=[leg(1, 0)]))

    def test_trail_is_spaced_and_timestamped(self):
        walk = Walk(vel=(0.5, 0.0))
        tr = PersonTracker()
        for k in range(40):
            t = k * DT
            est = tr.update(t, walk.pose, sighting_of(walk.pose, walk.at(t)), legs=[])
        ts = [p[0] for p in est.trail]
        self.assertEqual(ts, sorted(ts))
        gaps = [math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(est.trail, est.trail[1:])]
        self.assertTrue(all(g >= 0.1 - 1e-9 for g in gaps))
        self.assertGreater(len(est.trail), 10)


class TestPlausible(unittest.TestCase):
    """Could a camera box be them, given where a fresh, sure estimate says they are?
    Seen in the sim (crossing, 2026-12-10): the tracker moved their number onto
    someone walking past, 1 m nearer and 20 deg off, and colours couldn't tell."""

    def tracked(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(10):
            tr.update(k * DT, pose, sighting_of(pose, (2.0, 0.0)), legs=[leg(2.0, 0.0)])
        return tr, pose

    def test_a_box_where_they_are_is_them(self):
        tr, pose = self.tracked()
        self.assertTrue(tr.plausible(1.0, pose, Sighting(math.radians(3), 2.1), legs=[leg(2.0, 0.1)]))
        self.assertTrue(tr.plausible(1.0, pose, Sighting(math.radians(-4), None)))

    def test_a_box_well_off_their_direction_is_not(self):
        tr, pose = self.tracked()
        self.assertFalse(tr.plausible(1.0, pose, Sighting(math.radians(30), None)))

    def test_someone_much_nearer_on_their_line_is_not(self):
        tr, pose = self.tracked()
        # Legs at the box's bearing, but only 0.6 m away ...
        self.assertFalse(tr.plausible(1.0, pose, Sighting(0.0, None), legs=[leg(0.6, 0.0)]))
        # ... feet visible, 0.8 m away ...
        self.assertFalse(tr.plausible(1.0, pose, Sighting(0.0, 0.8)))
        # ... or feet below the picture: nearer than 0.9 m.
        self.assertFalse(tr.plausible(1.0, pose, Sighting(0.0, None, range_bound=0.9)))
        # Their own legs there too: still not, the box is the near one.
        self.assertFalse(tr.plausible(1.0, pose, Sighting(0.0, None, range_bound=0.9),
                                      legs=[leg(0.6, 0.0), leg(2.0, 0.0)]))

    def test_a_far_bound_or_legs_behind_someone_still_fit(self):
        tr, pose = self.tracked()
        self.assertTrue(tr.plausible(1.0, pose, Sighting(0.0, None, range_bound=3.0)))
        self.assertTrue(tr.plausible(1.0, pose, Sighting(0.0, None), legs=[leg(0.6, 0.0), leg(2.0, 0.05)]))

    def test_their_legs_a_little_off_a_knocked_estimate_still_fit(self):
        # Seen in the sim (lookalike, seed 1): the LiDAR took the twin's legs
        # behind them for a frame and put the estimate 0.3 m too far; their own
        # legs at their own box were then refused, and the twin kept the lock.
        tr, pose = self.tracked()
        self.assertTrue(tr.plausible(1.0, pose, Sighting(0.0, 1.8), legs=[leg(1.7, 0.0)]))

    def test_a_fast_turn_widens_the_allowed_direction(self):
        # The picture is ~0.1 s old: turning at 120 deg/s, they can be 12 deg off.
        tr, pose = self.tracked()
        spinning = Pose2D(1.0, omega=math.radians(120))
        self.assertTrue(tr.plausible(1.0, spinning, Sighting(math.radians(24), None)))
        self.assertFalse(tr.plausible(1.0, pose, Sighting(math.radians(24), None)))

    def test_no_say_when_the_estimate_is_stale_or_unsure(self):
        tr, pose = self.tracked()
        for k in range(10, 30):                       # 2 s unseen
            tr.update(k * DT, pose, None, legs=[])
        self.assertTrue(tr.plausible(3.0, pose, Sighting(math.radians(40), None)))
        self.assertTrue(PersonTracker().plausible(0.0, pose, Sighting(math.radians(40), None)))


class TestFreezeLooks(unittest.TestCase):
    def setUp(self):
        self.lock = TargetLock()
        self.lock.lock((1, (100, 100, 200, 400), np.full(28, 1 / 28)), 0.0)

    def test_frozen_while_someone_else_overlaps(self):
        people = [(1, (100, 100, 200, 400), None), (2, (180, 120, 280, 420), None)]
        self.assertTrue(freeze_looks(self.lock, people))
        self.assertIsInstance(self.lock.gallery, FreezableGallery)
        self.lock.gallery.append("x")
        self.assertEqual(len(self.lock.gallery), 0)

    def test_open_when_alone_or_only_their_own_bits(self):
        people = [(1, (100, 100, 200, 400), None), (3, (500, 100, 600, 400), None)]
        self.assertFalse(freeze_looks(self.lock, people))
        self.lock.gallery.append("x")
        self.assertEqual(len(self.lock.gallery), 1)
        self.lock.bits.add(4)                        # a leg box of theirs
        self.assertFalse(freeze_looks(self.lock, [(4, (110, 250, 160, 400), None)]))

    def test_gallery_survives_and_keeps_its_size(self):
        self.lock.gallery.extend(range(5))
        freeze_looks(self.lock, [])
        self.assertEqual(list(self.lock.gallery), list(range(5)))
        self.assertEqual(self.lock.gallery.maxlen, 20)

    def test_target_lock_update_takes_no_looks_while_frozen(self):
        look = np.full(28, 1 / 28)
        people = [(1, (100, 100, 200, 400), look), (2, (150, 100, 260, 400), look)]
        for k in range(1, 6):
            freeze_looks(self.lock, people)
            self.lock.update(people, k * 1.0)
        self.assertEqual(len(self.lock.gallery), 0)


if __name__ == "__main__":
    unittest.main()
