"""Shirt colours (shirts.py) on drawn people, as the camera would see them.

    python3 -m unittest jetson/test_shirts.py      (needs OpenCV)
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def installed(module):
    """Really there, not a stand-in another test put in its place."""
    try:
        return importlib.util.find_spec(module) is not None
    except ValueError:
        return False


HAVE_CV2 = installed("cv2")
if HAVE_CV2:
    import cv2
    import shirts                                        # noqa: E402
from test_geometry import person_box                     # noqa: E402

W, H = 1280, 720
VIEW = (100.0, 0.40, 10.0)                # field of view (deg), lens height (m), tilt (deg), as in the sim
SKIN, JEANS = (120, 150, 205), (90, 60, 40)
# BGR, as a camera gives them: none is a pure primary.
PAINT = {"red": (45, 35, 190), "orange": (40, 120, 235), "yellow": (50, 205, 235),
         "green": (80, 150, 50), "blue": (180, 90, 40), "purple": (150, 45, 120),
         "pink": (165, 110, 235), "brown": (35, 60, 95), "black": (28, 26, 26),
         "grey": (125, 125, 125), "white": (235, 235, 235)}
# Middle colour of real clothes on the robot's camera (hue, saturation, value as OpenCV
# has them): its recordings of 2026-12-11, in the lab. Dark cloth comes out blue, pale
# pink nearly grey.
REAL = {"black": ((124, 160, 44), (123, 151, 53), (125, 116, 62), (132, 132, 57), (123, 126, 68)),
        "blue": ((120, 114, 76), (117, 125, 87), (117, 97, 96)),
        "white": ((38, 25, 201), (36, 30, 175), (35, 25, 216), (103, 14, 165)),
        "pink": ((8, 39, 224), (11, 41, 170), (147, 39, 186)),
        "red": ((173, 154, 126), (172, 194, 134), (174, 129, 122), (176, 171, 140))}
REAL_SKIN = ((174, 103, 91), (177, 93, 88), (3, 88, 129), (175, 111, 105))


def draw_person(image, box, shirt, trousers=JEANS, hem=0.52):
    """Head 0-15% of the box, shirt 15% to hem, trousers below, arms of skin at the sides."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = y2 - y1, x2 - x1

    def fill(xa, ya, xb, yb, colour):
        xa, ya, xb, yb = (max(0, int(v)) for v in (xa, ya, xb, yb))
        image[ya:yb, xa:xb] = colour

    fill(x1 + 0.35 * w, y1, x2 - 0.35 * w, y1 + 0.15 * h, SKIN)
    fill(x1 + 0.2 * w, y1 + 0.15 * h, x2 - 0.2 * w, y1 + hem * h, shirt)
    fill(x1, y1 + 0.2 * h, x1 + 0.2 * w, y1 + 0.5 * h, SKIN)
    fill(x2 - 0.2 * w, y1 + 0.2 * h, x2, y1 + 0.5 * h, SKIN)
    fill(x1 + 0.2 * w, y1 + hem * h, x2 - 0.2 * w, y2, trousers)


def scene(*people):
    """A picture of a room in plain beige with people [(box, shirt BGR), ...]."""
    image = np.full((H, W, 3), (170, 185, 195), np.uint8)
    for box, shirt in people:
        draw_person(image, box, shirt)
    rng = np.random.default_rng(0)
    return np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)


def seen(box):
    """box cut to the picture, as YOLO reports it."""
    return (max(box[0], 0.0), max(box[1], 0.0), min(box[2], float(W)), min(box[3], float(H)))


@unittest.skipUnless(HAVE_CV2, "needs OpenCV")
class TestShirtColour(unittest.TestCase):
    def share(self, box, paint):
        return shirts.shirt_shares(scene((box, paint)), seen(box), VIEW)

    def test_each_colour_gets_its_name(self):
        box = person_box(2.5, pitch_deg=10.0)
        for name, paint in PAINT.items():
            with self.subTest(name):
                got = self.share(box, paint)
                best = max(got, key=got.get)
                self.assertEqual(best, name, {k: round(v, 2) for k, v in got.items() if v > 0.02})
                self.assertGreater(got[name], 0.8)

    def test_clothes_as_the_robots_camera_saw_them(self):
        for name, colours in REAL.items():
            for hsv in colours:
                with self.subTest(f"{name} {hsv}"):
                    got = shirts.colour_shares(cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR))
                    self.assertEqual(max(got, key=got.get), name)
        for hsv in REAL_SKIN:
            with self.subTest(f"skin {hsv}"):
                self.assertEqual(shirts.colour_shares(cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR))["red"], 0)

    def test_a_t_shirt_is_shorter_than_a_jumper(self):
        """Seen from 0.4 m up, a T-shirt ends about 38 % of the way down."""
        box = person_box(2.5, pitch_deg=10.0)
        image = scene()
        draw_person(image, box, PAINT["red"], hem=0.38)
        got = shirts.shirt_shares(image, seen(box), VIEW)
        self.assertGreater(got["red"], 0.9, got)

    def test_bare_skin_is_not_red(self):
        got = self.share(person_box(2.5, pitch_deg=10.0), SKIN)
        self.assertLess(got["red"], 0.1, got)

    def test_pink_is_not_red_and_red_is_not_pink(self):
        box = person_box(2.5, pitch_deg=10.0)
        self.assertLess(self.share(box, PAINT["pink"])["red"], 0.2)
        self.assertLess(self.share(box, PAINT["red"])["pink"], 0.2)

    def test_brown_leather_is_not_red(self):
        """A brown leather jacket (BGR from a Rocketbox adult's picture) used to read as red."""
        got = self.share(person_box(2.5, pitch_deg=10.0), (46, 56, 89))
        self.assertLess(got["red"], 0.2, got)

    def test_pink_in_dim_light_is_not_red(self):
        got = self.share(person_box(2.5, pitch_deg=10.0), tuple(int(c * 0.5) for c in PAINT["pink"]))
        self.assertLess(got["red"], 0.2, got)

    def test_red_in_dim_and_bright_light(self):
        box = person_box(2.5, pitch_deg=10.0)
        for k in (0.55, 0.8, 1.25):
            with self.subTest(light=k):
                paint = tuple(min(255, int(c * k)) for c in PAINT["red"])
                self.assertGreater(self.share(box, paint)["red"], 0.8)

    def test_head_above_the_picture_still_reads_the_shirt(self):
        """Standing 1.2 m away, talking to it: the head is cut off, the feet aren't."""
        box = person_box(1.2, pitch_deg=10.0)
        self.assertLess(box[1], 0, "the head should be out of the picture here")
        got = self.share(box, PAINT["red"])
        self.assertGreater(got["red"], 0.7, got)

    def test_legs_only_gives_no_reading(self):
        box = person_box(0.5, pitch_deg=10.0)
        self.assertIsNone(self.share(box, PAINT["red"]), "read a shirt off their trousers")

    def test_tiny_or_empty_box_gives_no_reading(self):
        image = scene()
        self.assertIsNone(shirts.shirt_shares(image, (100, 100, 104, 110), VIEW))
        self.assertIsNone(shirts.shirt_shares(image, (100, 100, 100, 100), VIEW))


@unittest.skipUnless(HAVE_CV2, "needs OpenCV")
class TestShirtVotes(unittest.TestCase):
    RED, BLUE = person_box(2.5, pitch_deg=10.0, cx=440.0), person_box(2.5, pitch_deg=10.0, cx=840.0)

    def setUp(self):
        self.votes = shirts.ShirtVotes()
        self.t = 100.0

    def look(self, people, times=1):
        """people: [(track_id, box, paint)], seen `times` frames at 10 fps."""
        image = scene(*[(box, paint) for _, box, paint in people])
        for _ in range(times):
            self.t += 0.1
            self.votes.update(image, [(i, seen(b), None) for i, b, _ in people], self.t, VIEW)

    def test_needs_three_readings(self):
        self.look([(1, self.RED, PAINT["red"])], times=2)
        self.assertIsNone(self.votes.shares(1))
        self.look([(1, self.RED, PAINT["red"])])
        self.assertGreater(self.votes.shares(1)["red"], 0.8)
        self.assertEqual(self.votes.name(1), "red")

    def test_one_odd_frame_does_not_change_the_name(self):
        self.look([(1, self.RED, PAINT["red"])], times=6)
        self.look([(1, self.RED, PAINT["green"])])
        self.assertEqual(self.votes.name(1), "red")

    def test_a_number_that_moved_to_someone_else_is_relearnt(self):
        self.look([(1, self.RED, PAINT["red"])], times=8)
        self.look([(1, self.RED, PAINT["blue"])], times=shirts.READINGS)
        self.assertEqual(self.votes.name(1), "blue")

    def test_a_number_gone_for_a_while_is_forgotten(self):
        self.look([(1, self.RED, PAINT["red"])], times=5)
        self.t += shirts.FORGET_S
        self.look([(2, self.BLUE, PAINT["blue"])])
        self.assertIsNone(self.votes.shares(1))

    def test_who_wears_a_colour(self):
        self.look([(1, self.RED, PAINT["red"]), (2, self.BLUE, PAINT["blue"])], times=3)
        self.assertEqual(self.votes.wearing("red", [1, 2]), [1])
        self.assertEqual(self.votes.wearing("blue", [1, 2]), [2])
        self.assertEqual(self.votes.wearing("green", [1, 2]), [])

    def test_two_in_the_same_colour_both_match(self):
        self.look([(1, self.RED, PAINT["red"]), (2, self.BLUE, (40, 30, 150))], times=3)
        self.assertEqual(sorted(self.votes.wearing("red", [1, 2])), [1, 2])

    def test_a_red_jacket_with_a_zip_is_red_too(self):
        """The sim's two red shirts read 99 % and 75 % red. Both are: it has to ask which."""
        none = {c: 0.0 for c in shirts.COLOURS}
        self.votes.readings = {1: [(self.t, {**none, "red": 0.99})] * 3,
                               2: [(self.t, {**none, "red": 0.75, "black": 0.2})] * 3}
        self.assertEqual(self.votes.wearing("red", [1, 2]), [1, 2])

    def test_a_red_stripe_loses_to_a_red_shirt(self):
        """Someone partly in red must not make "the red shirt" ambiguous."""
        self.look([(1, self.RED, PAINT["red"]), (2, self.BLUE, PAINT["blue"])], times=3)
        self.votes.readings[2] = [(self.t, {**{c: 0.0 for c in shirts.COLOURS}, "red": 0.45, "blue": 0.55})] * 3
        self.assertEqual(self.votes.wearing("red", [1, 2]), [1])


if __name__ == "__main__":
    unittest.main()
