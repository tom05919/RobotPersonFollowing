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
from person import COAST_S, PersonTracker, Sighting, fuse  # noqa: E402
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

    def lost_for(self, seconds, vel=(1.0, 0.0)):
        """Seen walking for 3 s, then nothing at all. (tracker, walk, last estimate)."""
        walk = Walk(vel=vel)
        tr = PersonTracker()
        for k in range(30):
            t = k * DT
            tr.update(t, walk.pose, sighting_of(walk.pose, walk.at(t)),
                      legs=legs_seen(walk.pose, [walk.at(t)], seed=k))
        for k in range(30, 30 + int(seconds / DT)):
            est = tr.update(k * DT, walk.pose, None, legs=[])
        return tr, walk, est

    def test_the_estimate_stops_where_coast_s_of_walking_takes_it(self):
        """Lab, 2026-12-13: hidden for 24 s, the estimate ran on at the
        2.5 m/s cap to 66 m from the robot."""
        tr, walk, est = self.lost_for(24.0)
        last_seen = walk.at(2.9)
        gone = math.dist(est.xy, last_seen)
        print(f"\n  unseen 24 s at 1 m/s: estimate {gone:.2f} m past where last seen")
        self.assertAlmostEqual(gone, 1.0 * COAST_S, delta=0.3)
        self.assertAlmostEqual(est.velocity[0], 1.0, delta=0.15)   # still which way, for the search
        _, _, sooner = self.lost_for(COAST_S + 1.0)
        self.assertLess(math.dist(est.xy, sooner.xy), 0.01)        # it has stopped, not slowed
        self.assertGreater(est.position_sigma, sooner.position_sigma)

    def test_seen_after_the_estimate_stopped_starts_afresh(self):
        """A reading far from a long-stopped estimate says where they are,
        not how fast they went there."""
        tr, walk, est = self.lost_for(24.0)
        back = (2.0, 1.5)
        for k in range(4):
            t = 27.0 + k * DT
            est = tr.update(t, walk.pose, sighting_of(walk.pose, back), legs=[leg(*back)])
            self.assertLess(math.dist(est.xy, back), 0.1, k)
            self.assertLess(math.hypot(*est.velocity), 0.3, k)
        self.assertTrue(est.seen)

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


if __name__ == "__main__":
    unittest.main()
