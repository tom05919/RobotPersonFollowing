"""Tests for the LiDAR leg detector (jetson/legs.py), on hand-made scans.

    python3 -m unittest jetson/test_legs.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_scan import person, room, scan  # noqa: E402
from legs import detect_people, segments  # noqa: E402
from world import Scan  # noqa: E402


class TestSegments(unittest.TestCase):
    def test_no_returns_no_pieces(self):
        s = scan()
        self.assertEqual(segments(s.angles, s.ranges), [])
        self.assertEqual(detect_people(s), [])

    def test_closed_room_is_one_piece_per_wall_run(self):
        s = scan(walls=room(), noise=0.0)
        pieces = segments(s.angles, s.ranges)
        self.assertEqual(sum(len(p) for p in pieces), len(s))
        self.assertLessEqual(len(pieces), 4)

    def test_nan_splits(self):
        a = np.radians(np.arange(10) * 0.8)
        r = np.array([2.0] * 4 + [np.nan] + [2.0] * 5)
        pieces = segments(a, r)
        self.assertEqual([len(p) for p in pieces], [4, 5])


class TestDetectPeople(unittest.TestCase):
    def test_range_within_10cm_from_half_to_four_metres(self):
        # The W4 pass check, on hand-made scans: 0.5 to 4 m, several bearings.
        for d in (0.5, 0.8, 1.2, 2.0, 3.0, 4.0):
            for bearing in (0.0, 0.6, -1.2, 2.5):
                x, y = d * math.cos(bearing), d * math.sin(bearing)
                for seed in range(3):
                    s = scan(circles=person(x, y, heading=bearing + 0.3), walls=room(6.0), seed=seed)
                    found = detect_people(s)
                    near = [p for p in found if math.hypot(p.x - x, p.y - y) < 0.3]
                    self.assertEqual(len(near), 1, f"d={d} bearing={bearing}: {found}")
                    self.assertAlmostEqual(near[0].range, d, delta=0.10)
                    self.assertEqual(near[0].legs, 2)

    def test_walls_alone_are_not_people(self):
        self.assertEqual(detect_people(scan(walls=room(3.0))), [])

    def test_person_in_front_of_a_wall(self):
        s = scan(circles=person(1.5, 0.0), walls=[(1.8, -2, 1.8, 2)])
        found = detect_people(s)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].x, 1.5, delta=0.1)

    def test_thin_pole_is_not_a_leg(self):
        s = scan(circles=[(1.0, 0.3, 0.015)], walls=room(4.0))
        self.assertEqual(detect_people(s), [])

    def test_big_drum_is_not_a_person(self):
        s = scan(circles=[(1.5, 0.0, 0.3)], walls=room(4.0))
        self.assertEqual(detect_people(s), [])

    def test_person_behind_across_the_scan_seam(self):
        # Straight behind is where the scan starts and ends (-pi / +pi).
        s = scan(circles=person(-1.5, 0.0, heading=math.pi), walls=room(4.0))
        found = detect_people(s)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].range, 1.5, delta=0.1)
        self.assertGreater(abs(found[0].bearing), math.pi - 0.1)

    def test_leg_on_the_seam(self):
        # One leg right on the -pi / +pi seam: its points sit at both ends of the arrays.
        s = scan(circles=person(-1.5, 0.0, heading=math.pi, stance=0.0) + [(-1.5, 0.4, 0.06)],
                 walls=room(4.0))
        found = detect_people(s)
        self.assertEqual(len(found), 1, found)
        self.assertEqual(found[0].legs, 2)
        self.assertAlmostEqual(found[0].range, 1.52, delta=0.1)

    def test_one_leg_hidden_behind_the_other(self):
        s = scan(circles=person(2.0, 0.0, heading=math.pi / 2), walls=room(4.0))  # legs in line
        found = detect_people(s)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].legs, 1)

    def test_legs_together_seen_as_one_piece(self):
        s = scan(circles=person(1.5, 0.0, stance=0.11), walls=room(4.0))
        found = detect_people(s)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].legs, 2)
        self.assertAlmostEqual(found[0].range, 1.5, delta=0.1)

    def test_two_people(self):
        s = scan(circles=person(1.5, 1.0) + person(2.5, -1.0), walls=room(5.0))
        found = detect_people(s)
        self.assertEqual(len(found), 2)
        self.assertTrue(all(p.legs == 2 for p in found))
        self.assertLess(found[0].range, found[1].range)

    def test_works_on_a_partial_scan(self):
        s = scan(circles=person(1.5, 0.0), walls=room(4.0))
        keep = np.abs(s.angles) < 1.0
        part = Scan(s.t0, s.angles[keep], s.ranges[keep], s.strength[keep], s.stamps[keep])
        self.assertEqual(len(detect_people(part)), 1)


if __name__ == "__main__":
    unittest.main()
