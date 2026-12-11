"""Keeps hold of the person being followed from one frame to the next.

The tracker (BoT-SORT, botsort_reid.yaml) numbers the boxes it sees, but a
number doesn't stay with a person. In ultralytics 8.4.218 its ReID only counts
a look for a box that already overlaps where the track was predicted (IoU 0.5:
get_dists() in trackers/bot_sort.py), and it drops a track 30 frames (about
3 s here) after losing it. So "the same person, now only their legs", "the
same person, much closer" and "the same person, back from out of view" each
get a new number. So do the extra boxes YOLO puts on one person's legs or
torso.

TargetLock follows the person instead of the number:
- every box gets a look, a colour histogram of its middle (look()). Colours
  alone don't tell two people in jeans apart, so where their feet are counts
  too: a box that's part of them ends at their feet, and someone nearer or
  further away has their feet lower or higher in the picture;
- the person's box is the box carrying them, plus any box lying mostly inside
  where they just were, ending at their feet and looking like them (their
  other leg);
- the person moves from a part to a bigger box around it that ends at their
  feet and looks like them (the whole person rather than a leg);
- where a box first turns up while they're in view says whose it is: inside
  their box, or round it, it's a bit of them (YOLO's extra boxes on one
  person: legs, a near copy, a new number for the same box, their whole box
  when a leg was clicked); elsewhere, someone else from then on, however
  alike they dress, who is never part of them and never carries them on
  (but see the whole person above and swapped numbers below);
- when their number is gone, one of their own bits near where they were
  carries them on if it looks like them; another box must also be where they
  just were and end near their feet, or else look clearly like them (the
  search area grows with the time since). After
  NEAR_GAP_S, only a box anywhere that looks clearly like them, and clearly
  more like them than anyone else in view;
- if the box carrying them stops looking like them (two people crossed and
  the tracker swapped their numbers), a box close by that looks clearly like
  them carries them on;
- with the stack, a box where its estimate says they can't be (another
  direction, or much nearer or further) never carries them, whatever its
  number or look (update()'s plausible: PersonTracker.plausible());
- after LOST_S without them it lets go: click them again.

Pure Python and numpy, so the sim and the tests run without a camera; look()
needs OpenCV.
"""
from collections import deque

import numpy as np

FRAGMENT_INSIDE = 0.8    # a box this much inside a bigger one is part of that person...
PART_HEIGHT = 0.8        # ... if it's no taller than this share of it (legs: about half); a
                         # box near their height is another person at their distance
PART_AREA = 0.6          # a part of them covers at most this share of where they just were
                         # (their other leg: about a third; another person: all of it)
MEMBER_INSIDE = 0.7      # a box this much inside where they just were is part of them...
MEMBER_GROW = 0.1        # ... that place grown by this much each side (fraction of its size)
MEMBER_GAP_S = 0.5       # "just were": seen this recently
NEAR_GROW = 0.3          # a lost person is looked for within their last box grown by this
NEAR_GROW_PER_S = 1.0    # ... plus this much per second since
NEAR_GAP_S = 2.0         # after this long unseen, look anywhere (for a clear match only)
LOST_S = 10.0            # after this long unseen, let go
LOOK_NEAR = 0.5          # likeness (Bhattacharyya, 0 to 1) for a box where they just were;
                         # lenient, so their legs close up still pass (same trousers do too)
LOOK_FAR = 0.75          # ... for a box anywhere,
LOOK_MARGIN = 0.1        # ... and this much more like them than anyone else in view
FEET_SLACK = 0.08         # feet within this (share of their box height) of theirs: the same distance
FEET_SLACK_PER_S = 0.1    # ... plus this much per second since they were seen
GALLERY_SIZE = 20        # recent looks kept, besides the one from the click
GALLERY_EVERY_S = 0.5


def area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def inside(a, b):
    """The fraction of box a's area that lies inside box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h / area(a) if w > 0 and h > 0 and area(a) > 0 else 0.0


def grow(box, k):
    x1, y1, x2, y2 = box
    dx, dy = k * (x2 - x1), k * (y2 - y1)
    return (x1 - dx, y1 - dy, x2 + dx, y2 + dy)


def union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def centre_in(box, region):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def feet_agree(box, ref, slack):
    """box ends within slack (a share of ref's height) of where ref ends: the
    feet of someone at about the same distance."""
    return abs(box[3] - ref[3]) <= slack * (ref[3] - ref[1])


def similarity(a, b):
    """How alike two looks are, 0 to 1 (Bhattacharyya coefficient); None if either is missing."""
    if a is None or b is None:
        return None
    return float(np.sum(np.sqrt(a * b)))


def whole_people(people):
    """people [(track_id, box, look), ...] without the boxes that are mostly inside
    a bigger one: YOLO's extra boxes on one person's legs or torso."""
    return [p for p in people
            if not any(q is not p and area(q[1]) > area(p[1])
                       and inside(p[1], q[1]) >= FRAGMENT_INSIDE for q in people)]


def look(image, box):
    """A colour histogram of the middle of box in a BGR image (sums to 1), or None
    if too little of it is in the picture. Coloured pixels count by hue and
    saturation, not brightness, so a shadow changes them little; grey, black and
    white ones by brightness alone (their hue means nothing)."""
    import cv2
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    # The middle: arms and the background beside the legs are mostly outside it.
    xa, xb = max(int(x1 + 0.2 * w), 0), min(int(x2 - 0.2 * w), image.shape[1])
    ya, yb = max(int(y1 + 0.05 * h), 0), min(int(y2 - 0.05 * h), image.shape[0])
    if xb - xa < 4 or yb - ya < 8:
        return None
    crop = cv2.resize(image[ya:yb, xa:xb], (16, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    coloured = (sat >= 50) & (val >= 50)
    colour_bin = (hue[coloured] * 8 // 180) * 3 + np.minimum((sat[coloured] - 50) * 3 // 206, 2)
    grey_bin = np.digitize(val[~coloured], [60, 130, 200])
    hist = np.concatenate([np.bincount(colour_bin, minlength=24),
                           np.bincount(grey_bin, minlength=4)]).astype(np.float64)
    return hist / hist.sum()


class TargetLock:
    def __init__(self, appearance=None):
        """appearance: the look that tells people apart (appearance.Colour or
        appearance.OSNet): its similarity(a, b) and its near, far and margin
        thresholds. None: this module's colour histograms and thresholds."""
        a = appearance
        self.near = a.near if a is not None else LOOK_NEAR
        self.far = a.far if a is not None else LOOK_FAR
        self.margin = a.margin if a is not None else LOOK_MARGIN
        self._similarity = a.similarity if a is not None else similarity
        self.clear()

    def clear(self):
        self.track_id = None          # tracker number carrying them now
        self.box = None               # their box, the last time they were seen (with their parts)
        self.carrier = None           # ... the one box carrying them then: where they are
        self.seen_at = None
        self.members = set()          # tracker numbers that were part of them this frame
        self.bits = set()             # tracker numbers that first turned up inside their box
        self.others = set()           # ... outside it: someone else
        self.first_look = None        # from the click
        self.gallery = deque(maxlen=GALLERY_SIZE)
        self.sampled_at = float("-inf")

    @property
    def locked(self):
        return self.box is not None

    def lock(self, person, now):
        """Start following person (track_id, box, look), seen at time now."""
        self.clear()
        self.track_id, self.box, self.first_look = person
        self.carrier = self.box
        self.seen_at, self.sampled_at = now, now
        self.members = {self.track_id}

    def likeness(self, look_):
        """How much look_ looks like them: the best match over their looks; None if unknown."""
        views = [v for v in (self.first_look, *self.gallery) if v is not None]
        if look_ is None or not views:
            return None
        return max(self._similarity(look_, v) for v in views)

    def update(self, people, now, plausible=None):
        """Their box in this frame of people [(track_id, box, look), ...], or None.
        plausible(box) -> bool: whether they could be in that box, by where the
        world model says they are (Follower's, from the stack). A box it rules
        out never carries them, whatever its number or look."""
        self.members = set()
        if not self.locked:
            return None
        gap = now - self.seen_at
        if gap > LOST_S:
            self.clear()
            return None
        like = {id(p): self.likeness(p[2]) for p in people}
        ok = plausible or (lambda box: True)
        anchor = self._anchor(people, like, gap, ok)
        if anchor is None:
            return None
        anchor = self._whole(anchor, people, like)
        # Their parts lie inside where they just were, if that's where they still
        # are; otherwise (moved, or found again) inside the box carrying them.
        where = grow(self.box, MEMBER_GROW)
        if gap > MEMBER_GAP_S or inside(anchor[1], where) < MEMBER_INSIDE:
            where = grow(anchor[1], MEMBER_GROW)
        parts = [anchor] + [p for p in people if p is not anchor and p[0] not in self.others
                            and inside(p[1], where) >= MEMBER_INSIDE
                            and area(p[1]) <= PART_AREA * area(where)
                            and feet_agree(p[1], anchor[1], FEET_SLACK)
                            and _passes(like[id(p)], self.near)]
        a_like = like[id(anchor)]
        if _passes(a_like, self.near) and now - self.sampled_at >= GALLERY_EVERY_S \
                and anchor[2] is not None:
            self.gallery.append(anchor[2])
            self.sampled_at = now
        self.track_id, self.seen_at = anchor[0], now
        self.box = union([p[1] for p in parts])
        self.carrier = anchor[1]
        self.members = {p[0] for p in parts}
        self.others.discard(anchor[0])                 # moved to the whole of them, or a swap
        whose = grow(self.box, MEMBER_GROW)
        for p in people:                               # first time seen with them in view
            if p[0] not in self.bits and p[0] not in self.others:
                theirs = inside(p[1], whose) >= MEMBER_INSIDE or inside(self.box, p[1]) >= FRAGMENT_INSIDE
                (self.bits if theirs else self.others).add(p[0])
        return self.box

    def _near(self, gap):
        return grow(self.box, NEAR_GROW + NEAR_GROW_PER_S * gap)

    def _anchor(self, people, like, gap, ok):
        """The box carrying them this frame, or None."""
        same = next((p for p in people if p[0] == self.track_id), None)
        if same is not None and not ok(same[1]):
            # Their number is on someone where they can't be (the tracker moved
            # it onto someone passing): look for them as if it were gone.
            people = [p for p in people if p is not same]
            same = None
        if same is not None:
            if _passes(like[id(same)], self.near):
                return same
            # Doesn't look like them: numbers swapped? Take a clear look-alike close by.
            near = self._near(gap)
            swaps = [p for p in people if p is not same and centre_in(p[1], near)
                     and feet_agree(p[1], self.box, FEET_SLACK + FEET_SLACK_PER_S * gap)
                     and _passes(like[id(p)], self.far, unknown=False) and ok(p[1])]
            return max(swaps, key=lambda p: like[id(p)], default=same)
        if gap <= NEAR_GAP_S:
            near, was = self._near(gap), grow(self.box, MEMBER_GROW)
            slack = FEET_SLACK + FEET_SLACK_PER_S * gap

            def could_be_them(p):
                if p[0] in self.others or not centre_in(p[1], near) or not ok(p[1]):
                    return False
                if p[0] in self.bits:                    # one of their own boxes
                    return _passes(like[id(p)], self.near)
                if not feet_agree(p[1], self.box, slack):
                    return False
                where_they_were = inside(p[1], was) >= 0.5
                return _passes(like[id(p)], self.near if where_they_were else self.far,
                               unknown=where_they_were)

            close = [p for p in people if could_be_them(p)]
            # Most like them; then the one overlapping where they were most.
            return max(close, key=lambda p: (like[id(p)] or 0.0, inside(p[1], self.box)),
                       default=None)
        strangers = [p for p in people if p[0] not in self.others and like[id(p)] is not None
                     and ok(p[1])]
        ranked = sorted((like[id(p)] for p in strangers), reverse=True)
        if not ranked or ranked[0] < self.far or (len(ranked) > 1 and ranked[0] - ranked[1] < self.margin):
            return None
        return next(p for p in strangers if like[id(p)] == ranked[0])

    def _whole(self, anchor, people, like):
        """A bigger box around the anchor that looks like them (the whole person,
        not a leg): the smallest such; else the anchor. One of their own boxes
        (their whole box coming back) may end below a leg box that stops short
        of the feet; any other must end at the anchor's feet."""
        around = [p for p in people if p is not anchor and area(p[1]) > area(anchor[1])
                  and inside(anchor[1], p[1]) >= FRAGMENT_INSIDE
                  and _height(anchor[1]) <= PART_HEIGHT * _height(p[1])
                  and (p[0] in self.bits or feet_agree(p[1], anchor[1], FEET_SLACK))
                  and _passes(like[id(p)], self.near)]
        return min(around, key=lambda p: area(p[1]), default=anchor)


def _height(box):
    return box[3] - box[1]


def _passes(likeness, threshold, unknown=True):
    """likeness at least threshold; an unknown one (no look) passes if unknown."""
    return unknown if likeness is None else likeness >= threshold
