"""What colour people's shirts are, to pick someone by description ("the person
in the red shirt", voice.py).

Only for picking: once someone is picked, target_lock.py keeps them by their
OSNet look and nothing here is used. Colour can't tell two people in red apart,
so it's no good for keeping hold of anyone.

For every box: find the shirt in it, give each of its pixels one of the 11
COLOURS from hue, saturation and brightness, and take the share of each. One
picture can be wrong (a lamp, an arm in front), so a track's colour is the
average of its last READINGS pictures, once there are MIN_READINGS.

    votes = ShirtVotes()
    votes.update(image, people, now, view)     # every frame
    votes.wearing("red", track_ids)            # [track_id, ...]
"""
import math
from collections import deque

import cv2
import numpy as np

import geometry

COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
           "black", "grey", "white")

# Where the shirt is in a box round a whole standing person (shares of the box). From
# 0.4 m up and aimed 13 deg up, this is 1.35 to 1.0 m off the floor. Further down is
# jeans under a T-shirt (the robot's recordings, 2026-12-11).
SHIRT_ROWS = (0.17, 0.36)
SHIRT_COLUMNS = (0.30, 0.70)         # between the arms
# ... and on a body, for a box whose head is above the picture: heights above the floor.
SHIRT_HEIGHTS_M = (0.95, 1.35)
CHEST_M = 1.15                       # a box that ends below this is only their legs
MIN_SIDE_PX = 6                      # a shirt fewer pixels across than this gives no reading
SAMPLE = (32, 32)                    # the shirt is shrunk to this first: fast, and it evens out noise

READINGS, MIN_READINGS = 8, 3        # pictures averaged per track, and needed before it counts
FORGET_S = 2.0                       # a track unseen this long is forgotten (numbers get reused)
MIN_SHARE = 0.35                     # share of the shirt a colour must cover to be "their" colour
MOSTLY = 0.50                        # if anyone's shirt is more than this much of it, only those count

# OpenCV's 8-bit HSV: hue 0-179 (2 degrees a step), saturation and value 0-255.
# Limits set on the preview pictures of the 40 Rocketbox adults (red shirts:
# saturation 175-200; pink 99-130; brown leather 64-150), then 2026-12-12 on 541 real
# pictures from the robot (lab, 6 ms exposure): red cloth 129-200, skin 80-115, a pink
# jumper 40. Nobody wore a red shirt in those. Recheck under the demo room's lights.
BLACK_V = 50                         # darker than this is black, whatever the hue
GREY_S = 45                          # less colourful than this is black, grey or white
DARK_GREY_V, WHITE_V = 70, 160
WARM_PALE_S = 60                     # yellowish, pale and bright: a white shirt under warm light
WARM_WHITE_V = 200
RED_S = 124                          # red hues paler than this are pink, or brown if dark
PINK_V = 90
PALE_PINK_HUE, PALE_PINK_S, PALE_PINK_V = (13, 145), 30, 150   # below or above, at least, at least
BLACKISH_HUE, BLACKISH_V = (105, 145), 72    # the robot's camera turns black cloth this blue (value 43-68; navy 76-96)
LEATHER_HUE, LEATHER_S, LEATHER_V = (4, 8), 155, 130    # dull and dark, red leaning to orange: brown
ORANGE_S, ORANGE_V = 120, 150        # orange paler or darker than this is brown (tan, beige, skin)
OLIVE_V = 175                        # yellow darker than this is green
HUES = ((8, "red"), (20, "orange"), (34, "yellow"), (85, "green"), (130, "blue"),
        (157, "purple"), (169, "pink"), (180, "red"))      # upper ends

def shirt_rows(box, frame_w, frame_h, view):
    """The shirt's rows (top, bottom) in the picture, or None if it isn't in view.
    view: (horizontal field of view deg, lens height m, tilt deg, nose up +)."""
    hfov, cam_height, pitch = view
    _, y1, _, y2 = box
    distance = geometry.distance_m(box, frame_w, frame_h, hfov, cam_height, pitch)
    if y1 > geometry.EDGE_MARGIN_PX:
        if distance is not None and _height_at(y1, distance, frame_w, frame_h, view) < CHEST_M:
            return None                      # a box round their legs only
        return tuple(y1 + k * (y2 - y1) for k in SHIRT_ROWS)
    if distance is None:
        return None                          # head and feet both out of the picture
    f = geometry._focal_px(frame_w, hfov)
    low, high = (frame_h / 2 - f * math.tan(math.atan((h - cam_height) / distance) - math.radians(pitch))
                 for h in SHIRT_HEIGHTS_M)
    return (max(high, y1), low) if low > y1 else None


def _height_at(row, distance, frame_w, frame_h, view):
    """How high above the floor (m) a picture row is, at this distance."""
    hfov, cam_height, pitch = view
    up = math.atan((frame_h / 2 - row) / geometry._focal_px(frame_w, hfov)) + math.radians(pitch)
    return cam_height + distance * math.tan(up)


def colour_shares(pixels):
    """{colour: share, for all COLOURS} of BGR pixels (any shape, 3 channels)."""
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = (hsv[:, k].astype(int) for k in range(3))
    names = np.empty(len(h), dtype=object)
    low = 0
    for high, name in HUES:
        names[(h >= low) & (h < high)] = name
        low = high
    red, orange, yellow = names == "red", names == "orange", names == "yellow"
    names[red & (s < RED_S)] = "pink"
    names[red & (s < RED_S) & (v < PINK_V)] = "brown"
    names[red & (h >= LEATHER_HUE[0]) & (h < LEATHER_HUE[1]) & (s < LEATHER_S) & (v < LEATHER_V)] = "brown"
    names[orange & ((s < ORANGE_S) | (v < ORANGE_V))] = "brown"
    names[yellow & (v < OLIVE_V)] = "green"
    names[(orange | yellow) & (s < WARM_PALE_S) & (v >= WARM_WHITE_V)] = "white"
    pale = s < GREY_S
    names[pale] = "grey"
    names[pale & (v >= WHITE_V)] = "white"
    names[(pale | (yellow & (s < WARM_PALE_S))) & (v < DARK_GREY_V)] = "black"
    names[pale & ((h < PALE_PINK_HUE[0]) | (h >= PALE_PINK_HUE[1])) & (s >= PALE_PINK_S) & (v >= PALE_PINK_V)] = "pink"
    names[(h >= BLACKISH_HUE[0]) & (h < BLACKISH_HUE[1]) & (v < BLACKISH_V)] = "black"
    names[v < BLACK_V] = "black"
    return {c: float(np.mean(names == c)) for c in COLOURS}


def shirt_shares(image, box, view):
    """{colour: share} of the shirt in box (x1, y1, x2, y2) of a BGR image, or
    None when the shirt isn't in view. view: see shirt_rows()."""
    frame_h, frame_w = image.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    rows = shirt_rows(box, frame_w, frame_h, view)
    if rows is None:
        return None
    xa, xb = (int(round(x1 + k * (x2 - x1))) for k in SHIRT_COLUMNS)
    ya, yb = (int(round(v)) for v in rows)
    crop = image[max(ya, 0):min(yb, frame_h), max(xa, 0):min(xb, frame_w)]
    if min(crop.shape[:2]) < MIN_SIDE_PX:
        return None
    return colour_shares(cv2.resize(crop, SAMPLE, interpolation=cv2.INTER_AREA))


class ShirtVotes:
    """Each track's shirt colour, averaged over its last few pictures."""

    def __init__(self):
        self.readings = {}                   # track_id -> deque of (time, {colour: share})

    def update(self, image, people, now, view):
        """One frame. people: [(track_id, box, look), ...]."""
        for track_id, box, _ in people:
            shares = shirt_shares(image, box, view)
            if shares is not None:
                self.readings.setdefault(track_id, deque(maxlen=READINGS)).append((now, shares))
        self.readings = {i: r for i, r in self.readings.items() if now - r[-1][0] < FORGET_S}

    def shares(self, track_id):
        """Their average {colour: share}, or None before MIN_READINGS."""
        got = self.readings.get(track_id, ())
        if len(got) < MIN_READINGS:
            return None
        return {c: sum(s[c] for _, s in got) / len(got) for c in COLOURS}

    def name(self, track_id):
        """The colour covering most of their shirt, or None."""
        shares = self.shares(track_id)
        if shares is None:
            return None
        best = max(shares, key=shares.get)
        return best if shares[best] >= MIN_SHARE else None

    def wearing(self, colour, track_ids):
        """Which of track_ids wear colour, best first: everyone whose shirt is MOSTLY
        that, or failing them, those it covers MIN_SHARE of."""
        got = [(shares[colour], i) for i in track_ids if (shares := self.shares(i)) is not None]
        got = sorted((g for g in got if g[0] >= MIN_SHARE), reverse=True)
        mostly = [g for g in got if g[0] >= MOSTLY]
        return [i for _, i in mostly or got]
