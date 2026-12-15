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
from person import PersonTracker, Sighting, fuse  # noqa: E402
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

    def test_direction_is_the_cameras_range_is_the_legs(self):
        det, i = fuse(0.0, Sighting(0.1, None), [leg(2.0, 0.0)])
        self.assertEqual(i, 0)
        self.assertEqual(det.bearing, 0.1)
        self.assertAlmostEqual(det.range, 2.0)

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
        # A box range more than 1.5x off (FUSE_RANGE_FACTOR) leaves their
        # legs out of that frame: with 15% box noise, now and then.
        rng = np.random.default_rng(1)
        for d in (0.5, 1.0, 2.0, 3.0, 4.0):
            tr = PersonTracker()
            pose = Pose2D(0.0)
            from_legs = 0
            for k in range(20):
                xy = (d, 0.3 * math.sin(k * 0.2))
                est = tr.update(k * DT, pose, sighting_of(pose, xy, 0.15, rng),
                                legs=legs_seen(pose, [xy], room(6.0), seed=k))
                from_legs += tr.detection.range_source == "legs"
            self.assertGreaterEqual(from_legs, 18, d)
            self.assertLess(math.hypot(est.xy[0] - xy[0], est.xy[1] - xy[1]), 0.10, d)

    def test_furniture_in_front_of_them_does_not_give_their_range(self):
        """Robot, 2026-12-14: they walked round the far side of a table. Their
        legs were hidden behind it, and a leg-like cluster on the mapped table
        edge 1.3 m in front of them, on the camera's bearing, gave their range.
        The estimate went onto the table edge and the search went there."""
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(20):                          # followed in the open: legs and box agree
            xy = (2.4, 0.8 + 0.05 * k)
            tr.update(k * DT, pose, sighting_of(pose, xy), legs=legs_seen(pose, [xy], seed=k))
        for k in range(20, 26):                      # behind the table: walking on, 3.3 m away
            xy = (2.4 - 0.1 * (k - 20), 2.2 + 0.05 * (k - 20))
            seen = sighting_of(pose, xy)
            edge = leg(2.2 * math.cos(seen.bearing), 2.2 * math.sin(seen.bearing))
            est = tr.update(k * DT, pose, seen, legs=[], wall_legs=[edge])
            self.assertNotEqual(tr.detection.range_source, "legs", k)
        self.assertGreater(math.hypot(*est.xy), 2.8)

    def test_a_cluster_well_in_front_of_the_camera_range_is_not_them(self):
        # The same table edge counted as open floor (its centre on no mapped
        # cell). Logged at 210.42 s: the camera 3.55 m, the edge 2.24 m. (At
        # 210.24 s it was 3.40 m against 2.35 m, 1.45x: only the learned box
        # scale, 1.04 then, took it past 1.5x.)
        tr, pose = PersonTracker(), Pose2D(0.0)
        seen = Sighting(0.2, 3.55, 1, 0.9)
        edge = leg(2.24 * math.cos(0.2), 2.24 * math.sin(0.2))
        tr.update(0.0, pose, seen, legs=[edge])
        self.assertEqual(tr.detection.range_source, "box")

    def test_a_cluster_nearer_than_the_camera_allows_is_not_them(self):
        """Robot, 2026-12-14: a trash can 0.55 m away on their bearing, their
        legs hidden behind it, their feet below the picture (no box range)."""
        tr, pose = PersonTracker(), Pose2D(0.0)
        xy = (1.3, 0.0)
        for k in range(15):
            tr.update(k * DT, pose, sighting_of(pose, xy), legs=legs_seen(pose, [xy], seed=k))
        can = leg(0.55, 0.0)
        for k in range(15, 30):
            est = tr.update(k * DT, pose, Sighting(0.0, None, 1, 0.9, min_range=0.75), legs=[can])
            self.assertGreater(math.hypot(*est.xy), 1.0, k)

    def test_their_legs_on_a_mapped_wall_still_give_their_range(self):
        # Standing against a wall long enough to be mapped into it: the
        # cluster there agrees with the camera, so it is them.
        tr, pose = PersonTracker(), Pose2D(0.0)
        xy = (2.0, 0.5)
        for k in range(15):
            rx, ry = pose.to_robot(xy)
            tr.update(k * DT, pose, sighting_of(pose, (xy[0] * 1.1, xy[1] * 1.1)), legs=[],
                      wall_legs=[leg(rx, ry)])
            self.assertEqual(tr.detection.range_source, "legs")

    def test_a_biased_box_range_is_learned_from_their_legs(self):
        """On the robot the camera's box range read about 0.45 m short (its
        tilt and field of view are placeholders), so frames without their legs
        threw the estimate 0.5-1 m (2026-12-11). Their legs teach the bias."""
        tr, pose = PersonTracker(), Pose2D(0.0)
        xy = (1.75, 0.0)
        short = Sighting(0.0, 1.30, 1, 0.9)                 # the camera's biased box range
        for k in range(30):
            tr.update(k * DT, pose, short, legs=legs_seen(pose, [xy], seed=k))
        self.assertAlmostEqual(tr.box_scale, 1.75 / 1.30, delta=0.05)
        self.assertAlmostEqual(tr.scaled(short).box_range, 1.75, delta=0.08)

    def test_a_frame_without_their_legs_keeps_the_legs_range(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        xy = (1.75, 0.0)
        for k in range(10):
            tr.update(k * DT, pose, sighting_of(pose, xy), legs=legs_seen(pose, [xy], seed=k))
        for k in range(10, 13):                             # legs missed; the box says 1.30
            est = tr.update(k * DT, pose, Sighting(0.0, 1.30, 1, 0.9), legs=[])
        self.assertAlmostEqual(est.xy[0], 1.75, delta=0.1)

    def test_hopping_between_their_legs_does_not_move_them(self):
        """On the robot (2026-12-11, log 22:00) the LiDAR saw one person
        standing still as two clusters 0.43 m apart, at -17 and -30 deg, while
        the camera's bearing held at -22.7 deg (sd 0.2). Taking each cluster's
        direction made the estimate hop between them at about 0.9 m/s, so the
        goal swung behind them as if they walked. The camera gives the
        direction now: the hop only changes the range, by 8 cm."""
        tr, pose = PersonTracker(), Pose2D(0.0)
        cam = Sighting(math.radians(-22.7), 1.40, 31, 0.9)
        a = leg(1.86 * math.cos(math.radians(-17)), 1.86 * math.sin(math.radians(-17)), 1)
        b = leg(1.94 * math.cos(math.radians(-30)), 1.94 * math.sin(math.radians(-30)), 1)
        ys, speeds = [], []
        for k in range(60):
            est = tr.update(k * DT, pose, cam, legs=[a] if (k // 3) % 2 else [b])
            if k >= 10:
                ys.append(est.xy[1])
                speeds.append(math.hypot(*est.velocity))
        self.assertLess(max(ys) - min(ys), 0.05)
        self.assertLess(max(speeds), 0.2)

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

    def test_predictions_and_rejected_bearings_are_not_sightings(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        est = tr.update(0.0, pose, Sighting(0.0, 2.0))
        tr.x[2] = 1.0
        for k in range(1, 6):
            later = tr.update(k * DT, pose, Sighting(math.pi, None))
            self.assertEqual(later.trail, est.trail)
        self.assertFalse(later.seen)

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


# The robot, 2026-12-13 (main 7a1877f): they walked behind an office chair and
# a desk about 2 m off, unseen for 2.3 s. Then a sliver of them showed for
# 0.8 s, and the box round it gave these ranges (m). The last good range
# before the gap was 1.5-1.7 m.
FOLLOWED_AT = 1.6
UNSEEN_S = 2.3
SLIVER_RANGES = (3.7, 4.1, 4.9, 4.7, 4.8, 5.1, 5.2, 6.5)
LOST_S = 20.0


def followed_then_unseen(tr, pose, xy=(FOLLOWED_AT, 0.0), followed_s=3.0, unseen_s=UNSEEN_S):
    """Follow someone standing at xy by their legs, then lose them. Returns the time."""
    t = 0.0
    for k in range(round(followed_s / DT)):
        t = k * DT
        tr.update(t, pose, sighting_of(pose, xy), legs=[leg(*pose.to_robot(xy))])
    for _ in range(round(unseen_s / DT) - 1):
        t += DT
        tr.update(t, pose, None, legs=[])
    return t


class TestSeenAgain(unittest.TestCase):
    def test_a_sliver_of_them_seen_again_does_not_run_away(self):
        """On the robot the filter read the jump from 1.6 to 3.7 m and the
        rise to 6.5 m as running away: 9 m out when the box went, 66 m out
        23 s later, and the trail's end (the trail goal) on a point 8.9 m off."""
        tr, pose = PersonTracker(), Pose2D(0.0)
        t = followed_then_unseen(tr, pose)
        seen = []
        for r in SLIVER_RANGES:
            t += DT
            est = tr.update(t, pose, Sighting(0.0, r, 2, 0.9), legs=[])     # back with a new number
            self.assertTrue(est.seen)
            seen.append(math.hypot(*est.xy))
        speed_when_lost = est.speed
        for _ in range(round(LOST_S / DT)):
            t += DT
            est = tr.update(t, pose, None, legs=[])
        end = math.hypot(*est.xy)
        trail_end = math.hypot(est.trail[-1][1], est.trail[-1][2])
        said = (f"seen again at {[round(r, 2) for r in seen]} m, {speed_when_lost:.2f} m/s when lost, "
                f"trail ends {trail_end:.2f} m out, {end:.1f} m out after {LOST_S:.0f} s unseen")
        print("\n  " + said)
        # The first range may be right: someone can walk 2.1 m in 2.4 s. The
        # rise after it, 2.8 m in 0.7 s, is not walking.
        self.assertLess(max(seen), SLIVER_RANGES[0] + 0.3, said)
        self.assertLess(speed_when_lost, 0.3, said)
        self.assertLess(trail_end, SLIVER_RANGES[0] + 0.3, said)
        self.assertLess(end, SLIVER_RANGES[0] + 0.5, said)

    def test_the_jump_when_seen_again_is_not_their_speed(self):
        # Where they went while unseen isn't known, so where they turn up
        # says nothing about how fast they are going now.
        for what, sighting, legs in (
                ("legs", Sighting(0.0, 3.7, 2, 0.9), [leg(3.7, 0.0)]),
                ("box", Sighting(0.0, 3.7, 2, 0.9), []),
                ("direction alone", Sighting(math.radians(30.0), None, 2, 0.9), [])):
            tr, pose = PersonTracker(), Pose2D(0.0)
            t = followed_then_unseen(tr, pose)
            est = tr.update(t + DT, pose, sighting, legs=legs)
            said = f"{what}: {math.hypot(*est.xy):.2f} m at {est.speed:.2f} m/s"
            print("\n  " + said)
            self.assertTrue(est.seen, said)
            self.assertLess(est.speed, 0.05, said)
        self.assertAlmostEqual(math.degrees(math.atan2(est.xy[1], est.xy[0])), 30.0, delta=3.0)

    def test_the_first_second_seen_again_teaches_no_speed(self):
        # A slower rise than the robot's, 2 m/s: some of these ranges are
        # within a runner's reach and are taken. Eight box ranges in 0.8 s
        # still don't measure a speed (each is good to about 0.7 m out here).
        tr, pose = PersonTracker(), Pose2D(0.0)
        t = followed_then_unseen(tr, pose)
        for r in (3.7, 3.9, 4.2, 4.4, 4.5, 4.7, 4.9, 5.1):
            t += DT
            est = tr.update(t, pose, Sighting(0.0, r, 2, 0.9), legs=[])
        when_lost, speed = math.hypot(*est.xy), est.speed
        for _ in range(round(LOST_S / DT)):
            t += DT
            est = tr.update(t, pose, None, legs=[])
        said = f"{when_lost:.2f} m at {speed:.2f} m/s when lost, {math.hypot(*est.xy):.1f} m after {LOST_S:.0f} s"
        print("\n  " + said)
        self.assertGreater(when_lost, 3.7, said)        # the ranges are taken ...
        self.assertLess(when_lost, 5.1, said)
        self.assertLess(speed, 0.05, said)              # ... as where they are, not how fast
        self.assertAlmostEqual(math.hypot(*est.xy), when_lost, delta=0.1, msg=said)

    def test_a_box_range_out_of_reach_keeps_only_the_bearing(self):
        tr, pose = PersonTracker(), Pose2D(0.0)
        for k in range(10):                          # their legs place them at 2 m
            tr.update(k * DT, pose, sighting_of(pose, (2.0, 0.0)), legs=[leg(2.0, 0.0)])
        for k in range(10, 21):                      # legs hidden; the box agrees
            tr.update(k * DT, pose, Sighting(0.0, 2.0, 1, 0.9), legs=[])
        for k in range(21, 26):                      # 5 m further in 1.2-1.6 s: faster than MAX_SPEED
            est = tr.update(k * DT, pose, Sighting(math.radians(5.0), 7.0, 1, 0.9), legs=[])
        said = f"{math.hypot(*est.xy):.2f} m at {math.degrees(math.atan2(est.xy[1], est.xy[0])):.1f} deg"
        print("\n  " + said)
        self.assertTrue(est.seen, said)
        self.assertLess(math.hypot(*est.xy), 2.3, said)
        self.assertGreater(math.degrees(math.atan2(est.xy[1], est.xy[0])), 3.0, said)

    def test_a_brisk_walker_seen_by_the_box_alone_is_still_followed(self):
        """The reach is MAX_SPEED, not a walking speed: with 1.5 m/s the box
        ranges of someone walking off at 1.4 m/s were mostly thrown away and
        the estimate fell 0.8 m behind, and at 1.8 m/s it never caught up."""
        for gap in (False, True):
            for speed in (1.4, 1.8):
                lags = []
                for seed in range(20):
                    rng = np.random.default_rng(seed)
                    tr, pose = PersonTracker(), Pose2D(0.0)
                    t = followed_then_unseen(tr, pose, (2.0, 0.0), 1.0, UNSEEN_S if gap else DT)
                    for k in range(1, 41):               # 4 s walking straight off, legs hidden
                        r = 2.0 + speed * k * DT
                        est = tr.update(t + k * DT, pose, Sighting(0.0, r * (1 + rng.normal(0, 0.15)), 1, 0.9),
                                        legs=[])
                    lags.append(r - math.hypot(*est.xy))
                said = f"seen again {gap}, {speed} m/s: {np.mean(lags):.2f} m behind after 4 s"
                print("\n  " + said)
                self.assertLess(abs(np.mean(lags)), 0.6, said)


if __name__ == "__main__":
    unittest.main()
