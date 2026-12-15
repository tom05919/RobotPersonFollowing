"""Tests for the camera geometry (jetson/geometry.py).

    python3 -m unittest jetson/test_geometry.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import (PERSON_HEIGHT_M, _depth_from_height, bearing_deg, closer_than,  # noqa: E402
                      distance_m, implied_pitch, min_distance_m, pick_track)

W, H = 1280, 720
HFOV = 100.0
F = (W / 2) / math.tan(math.radians(HFOV / 2))     # focal length, pixels (square pixels)


def person_box(z_m, cam_height_m=0.40, pitch_deg=0.0, cx=W / 2, half_width_px=60):
    """Pixel box of a 1.7 m person standing z_m in front of the camera (pinhole model).

    pitch_deg: camera tilted up (+) or down (-). Rows are not clipped to the frame.
    """
    def row(height_above_floor_m):
        below_horizon = math.atan2(cam_height_m - height_above_floor_m, z_m)
        return H / 2 + F * math.tan(below_horizon + math.radians(pitch_deg))
    return (cx - half_width_px, row(PERSON_HEIGHT_M), cx + half_width_px, row(0.0))


class TestBearing(unittest.TestCase):
    def test_centre_is_zero(self):
        self.assertAlmostEqual(bearing_deg(W / 2, W, HFOV), 0.0)

    def test_edges_are_half_fov_left_positive(self):
        self.assertAlmostEqual(bearing_deg(0, W, HFOV), HFOV / 2)
        self.assertAlmostEqual(bearing_deg(W, W, HFOV), -HFOV / 2)

    def test_pinhole_not_linear(self):
        # A quarter of the way in from the left edge: atan(0.5 * tan(50 deg)) = 30.8 deg, not 25.
        expected = math.degrees(math.atan(0.5 * math.tan(math.radians(HFOV / 2))))
        self.assertAlmostEqual(bearing_deg(W / 4, W, HFOV), expected)
        self.assertAlmostEqual(bearing_deg(3 * W / 4, W, HFOV), -expected)


class TestDistance(unittest.TestCase):
    def test_whole_person_from_box_height(self):
        for z in (2.5, 4.0, 8.0):
            box = person_box(z)
            self.assertGreater(box[1], 5)            # whole body in frame
            self.assertLess(box[3], H - 5)
            self.assertAlmostEqual(distance_m(box, W, H, HFOV, 0.40, 0.0), z, places=3)

    def test_whole_person_barely_depends_on_camera_height(self):
        box = person_box(4.0)
        self.assertAlmostEqual(distance_m(box, W, H, HFOV, 1.0, 0.0), 4.0, delta=0.05)

    def test_head_cut_off_uses_feet_on_floor(self):
        for z in (0.8, 1.0, 1.5):
            x1, _, x2, y2 = person_box(z)
            box = (x1, 0.0, x2, y2)                  # top clipped to the frame
            self.assertAlmostEqual(distance_m(box, W, H, HFOV, 0.40, 0.0), z, places=3)

    def test_feet_with_camera_tilted_up(self):
        x1, _, x2, y2 = person_box(1.2, pitch_deg=10.0)
        self.assertLess(y2, H - 5)
        box = (x1, 0.0, x2, y2)
        self.assertAlmostEqual(distance_m(box, W, H, HFOV, 0.40, 10.0), 1.2, places=3)

    def test_feet_with_different_camera_height(self):
        x1, _, x2, y2 = person_box(1.5, cam_height_m=0.30)
        box = (x1, 0.0, x2, y2)
        self.assertAlmostEqual(distance_m(box, W, H, HFOV, 0.30, 0.0), 1.5, places=3)

    def test_head_cut_off_never_further_than_its_visible_height_allows(self):
        # The robot leans 8 deg forward and nobody told the maths (pitch 0): the
        # feet ray alone puts a person 2 m away several metres off. The part of
        # them in view is at most their whole height, which caps the answer.
        x1, _, x2, y2 = person_box(2.0, pitch_deg=-8.0)
        box = (x1, 0.0, x2, y2)
        cap = _depth_from_height(0.0, y2, H, F, 0.40)
        got = distance_m(box, W, H, HFOV, 0.40, 0.0)
        self.assertLessEqual(got, cap + 1e-9)
        self.assertGreater(got, 1.8)                     # short of the truth if anything: stops early
        self.assertLess(got, 2.5)

    def test_box_round_only_the_legs_goes_by_the_feet(self):
        # Hip to feet, top not cut off: the box height alone says twice as far.
        def row(z_m, h):
            return H / 2 + F * (0.40 - h) / z_m
        legs = (600.0, row(1.5, 0.85), 680.0, row(1.5, 0.0))
        self.assertAlmostEqual(distance_m(legs, W, H, HFOV, 0.40, 0.0), 1.5, places=3)

    def test_legs_box_with_the_aim_a_bit_off_is_not_read_twice_as_far(self):
        # Level camera, the maths told 2-4 deg up: the feet say a bit too far,
        # but still far nearer than "a whole 1.7 m person that size".
        def row(z_m, h):
            return H / 2 + F * (0.40 - h) / z_m
        for z in (1.0, 1.5):
            legs = (600.0, row(z, 0.85), 680.0, row(z, 0.0))
            for aim_error, most in ((2.0, 1.3), (3.0, 1.5), (4.0, 1.7)):
                with self.subTest(z=z, aim_error=aim_error):
                    got = distance_m(legs, W, H, HFOV, 0.40, aim_error)
                    self.assertLess(got, most * z)

    def test_no_jump_in_distance_as_the_aim_error_grows(self):
        # The lean reading wobbles a degree or two while driving: the distance
        # it gives a whole person must change smoothly with it, not leap.
        last = None
        for tenth in range(0, 50):
            box = person_box(2.5, pitch_deg=tenth / 10)
            got = distance_m(box, W, H, HFOV, 0.40, 0.0)
            if last is not None:
                self.assertLess(abs(got - last), 0.05, f"aim error {tenth / 10} deg")
            last = got

    def test_whole_person_with_the_aim_believed_too_low(self):
        # Camera 2 deg further up than the maths was told: the feet say 2.0 m,
        # not off enough to mean the box is only part of them: the box height.
        box = person_box(2.5, pitch_deg=2.0)
        self.assertAlmostEqual(distance_m(box, W, H, HFOV, 0.40, 0.0), 2.5, delta=0.1)
        # 4 deg: taken for part of them, so read short (it hangs back), never long.
        box = person_box(2.5, pitch_deg=4.0)
        got = distance_m(box, W, H, HFOV, 0.40, 0.0)
        self.assertLess(got, 2.5)
        self.assertGreaterEqual(got, 1.25)

    def test_camera_aimed_up_but_maths_told_level_is_off_by_at_most_half(self):
        # 10 deg aim error: the feet ray alone says 0.9 m for someone 3 m away.
        # A box is never less than half a person, so no nearer than half the
        # box height's answer: too far a gap, not a robot that stops dead.
        box = person_box(3.0, pitch_deg=10.0)
        got = distance_m(box, W, H, HFOV, 0.40, 0.0)
        self.assertGreaterEqual(got, 0.5 * 3.0 - 1e-9)

    def test_off_to_the_side_is_the_range_not_the_depth(self):
        # 2 m away, 35 deg left: 1.64 m deep along the camera's axis.
        rng, bearing = 2.0, math.radians(35)
        depth = rng * math.cos(bearing)
        cx = W / 2 - F * math.tan(bearing)
        whole = person_box(depth, cx=cx)
        self.assertAlmostEqual(distance_m(whole, W, H, HFOV, 0.40, 0.0), rng, places=3)
        x1, _, x2, y2 = person_box(depth * 0.7, cx=cx)               # nearer: head cut off
        self.assertAlmostEqual(distance_m((x1, 0.0, x2, y2), W, H, HFOV, 0.40, 0.0), rng * 0.7,
                               places=3)

    def test_head_cut_off_is_nearer_than_where_a_head_would_fit(self):
        # Level camera, maths told it's aimed 10 deg up: the feet say much too
        # far. A head above the picture means nearer than 1.3 m / tan(33.8 + 10).
        x1, _, x2, y2 = person_box(1.5)
        got = distance_m((x1, 0.0, x2, y2), W, H, HFOV, 0.40, 10.0)
        self.assertLessEqual(got, 1.3 / math.tan(math.atan((H / 2) / F) + math.radians(10)) + 1e-9)

    def test_near_top_edge_counts_as_cut(self):
        x1, _, x2, y2 = person_box(1.0)
        box = (x1, 2.0, x2, y2)                      # within the few-pixel margin
        self.assertAlmostEqual(distance_m(box, W, H, HFOV, 0.40, 0.0), 1.0, places=3)

    def test_feet_cut_off_is_unknown(self):
        self.assertIsNone(distance_m((500, 100, 700, H), W, H, HFOV, 0.40, 0.0))
        self.assertIsNone(distance_m((500, 100, 700, H - 2), W, H, HFOV, 0.40, 0.0))

    def test_both_cut_off_is_unknown(self):
        self.assertIsNone(distance_m((500, 0, 700, H), W, H, HFOV, 0.40, 0.0))

    def test_feet_above_horizon_is_unknown(self):
        # Head cut off and the box's bottom above the centre row with a level camera:
        # that ray never reaches the floor.
        self.assertIsNone(distance_m((500, 0, 700, H / 2 - 50), W, H, HFOV, 0.40, 0.0))
        self.assertIsNone(distance_m((500, 0, 700, H / 2), W, H, HFOV, 0.40, 0.0))

    def test_empty_box_is_unknown(self):
        self.assertIsNone(distance_m((500, 300, 700, 300), W, H, HFOV, 0.40, 0.0))


def seen_box(d, head_m=1.7, width_m=0.45, cam_height_m=0.40, pitch_deg=10.0):
    """Clipped pixel box of a person head_m tall and width_m wide, d m straight ahead."""
    def row(h):
        return H / 2 + F * math.tan(math.atan2(cam_height_m - h, d) + math.radians(pitch_deg))
    half = F * (width_m / 2) / d
    return (max(0.0, W / 2 - half), max(0.0, row(head_m)), min(float(W), W / 2 + half), min(float(H), row(0.0)))


class TestMinDistance(unittest.TestCase):
    """How near the person in a box can be, from what's in the picture: their
    head's height in view, and the box's width. On the robot (2026-12-14) a
    trash can 0.5 m away hid the legs of someone 1.3 m away; with their feet
    below the picture there was no distance, and the can's 0.5 m was taken."""

    def test_never_nearer_than_they_are(self):
        # Heads from a seated 1.0 m to 1.9 m, widths from side-on to arms out,
        # the camera's tilt 5 deg off what the app assumes (the robot leans).
        for d in (0.6, 0.8, 1.0, 1.15, 1.3, 1.6, 2.0, 3.0, 4.5, 6.0):
            for head in (1.0, 1.2, 1.5, 1.7, 1.9):
                for width in (0.22, 0.3, 0.45, 0.6):
                    for tilt in (-5.0, 0.0, 5.0):
                        b = min_distance_m(seen_box(d, head, width, pitch_deg=10.0 + tilt), W, H, HFOV, 0.40, 10.0)
                        with self.subTest(d=d, head=head, width=width, tilt=tilt):
                            if b is not None:
                                self.assertLessEqual(b, d + 1e-9)

    def test_someone_beyond_a_can_rules_the_can_out(self):
        for d in (1.15, 1.3, 1.6):
            with self.subTest(d=d):
                self.assertGreater(min_distance_m(seen_box(d), W, H, HFOV, 0.40, 10.0), 0.55)

    def test_no_bound_from_a_box_cut_on_every_side(self):
        self.assertIsNone(min_distance_m((0.0, 0.0, float(W), float(H)), W, H, HFOV, 0.40, 10.0))


class TestCloserThan(unittest.TestCase):
    """Feet below the picture: how far they can be at most."""

    def test_feet_cut_off_close_up(self):
        # The bottom of the picture meets the floor 0.60 m out (0.40 m lens, 33.8 deg down).
        edge = 0.40 / math.tan(math.atan((H / 2) / F))
        for z in (0.3, 0.5):
            x1, y1, x2, _ = person_box(z)
            box = (x1, max(y1, 0.0), x2, float(H))
            got = closer_than(box, W, H, HFOV, 0.40, 0.0)
            self.assertGreaterEqual(got, z)
            self.assertLessEqual(got, edge + 1e-9)

    def test_camera_tilted_down_sees_closer(self):
        box = (500.0, 0.0, 780.0, float(H))
        self.assertLess(closer_than(box, W, H, HFOV, 0.40, -10.0), closer_than(box, W, H, HFOV, 0.40, 0.0))

    def test_leg_box_ending_just_above_bottom_gives_only_an_upper_bound(self):
        y2 = 0.97 * H
        box = (500.0, 80.0, 710.0, y2)
        self.assertIsNone(distance_m(box, W, H, HFOV, 0.40, 0.0))
        depth = 0.40 * F / (y2 - H / 2)
        bearing = math.radians(bearing_deg(605.0, W, HFOV))
        self.assertAlmostEqual(closer_than(box, W, H, HFOV, 0.40, 0.0), depth / math.cos(bearing))

    def test_bottom_edge_above_the_horizon_falls_back_on_the_height(self):
        box = (500.0, 300.0, 780.0, float(H))                 # camera tilted far up
        self.assertAlmostEqual(closer_than(box, W, H, HFOV, 0.40, 40.0),
                               _depth_from_height(300.0, H, H, F, 0.40))

    def test_feet_in_view_is_none(self):
        self.assertIsNone(closer_than(person_box(2.5), W, H, HFOV, 0.40, 0.0))


class TestImpliedPitch(unittest.TestCase):
    """The camera's aim, worked out from a whole person in view."""

    def test_aim_from_a_whole_person(self):
        for pitch, z in ((-5.0, 3.5), (0.0, 2.5), (0.0, 4.0), (10.0, 1.5), (10.0, 3.0)):
            with self.subTest(pitch=pitch, z=z):
                box = person_box(z, pitch_deg=pitch)
                self.assertAlmostEqual(implied_pitch(box, W, H, HFOV, 0.40), pitch, places=6)

    def test_needs_head_and_feet_in_view(self):
        x1, _, x2, y2 = person_box(1.2)
        self.assertIsNone(implied_pitch((x1, 0.0, x2, y2), W, H, HFOV, 0.40))
        self.assertIsNone(implied_pitch((500.0, 100.0, 700.0, float(H)), W, H, HFOV, 0.40))


class TestPickTrack(unittest.TestCase):
    TRACKS = [
        (1, (100, 100, 500, 700)),      # big
        (2, (200, 200, 300, 400)),      # small, inside 1
        (3, (900, 100, 1000, 600)),
    ]

    def test_point_inside_one_box(self):
        self.assertEqual(pick_track(self.TRACKS, 950, 300, W), 3)

    def test_overlapping_boxes_smallest_wins(self):
        self.assertEqual(pick_track(self.TRACKS, 250, 300, W), 2)
        self.assertEqual(pick_track(self.TRACKS, 450, 300, W), 1)

    def test_near_miss_takes_nearest_centre(self):
        # 40 px right of box 3 (centre 950, 350); 128 px = 10% of the width is the limit.
        self.assertEqual(pick_track(self.TRACKS, 1040, 350, W), 3)

    def test_far_miss_is_none(self):
        self.assertIsNone(pick_track(self.TRACKS, 1200, 350, W))

    def test_no_tracks(self):
        self.assertIsNone(pick_track([], 640, 360, W))


if __name__ == "__main__":
    unittest.main()
