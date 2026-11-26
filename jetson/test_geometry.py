"""Tests for the camera geometry (jetson/geometry.py).

    python3 -m unittest jetson/test_geometry.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import PERSON_HEIGHT_M, bearing_deg, distance_m, pick_track   # noqa: E402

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

    def test_whole_person_ignores_camera_height(self):
        box = person_box(4.0)
        self.assertAlmostEqual(distance_m(box, W, H, HFOV, 1.0, 0.0), 4.0, places=3)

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
