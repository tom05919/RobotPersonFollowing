"""Finds people's legs in a 2D LiDAR scan: the stand-in for ETH's RF beacon.

Geometric rules only, nothing learned:
- split the scan where the distance between neighbouring points jumps (or a
  point has no return), so each piece is one surface;
- keep pieces in front of what's around them that are leg-sized (about 5 to
  20 cm across);
- pair legs that stand 10 to 60 cm apart into a person, halfway between them.
  A leg with no partner (the other one hidden behind it) is a person too, with
  less confidence, and so is one 20 to 45 cm piece (both legs together, seen
  as one).

The scan is in the robot's frame: angles in radians, left positive, ranges in
metres, as W1's jetson/scan.py and the simulated LD19 (W2) hand it over. Only
scan.angles and scan.ranges are read, so any object with those two arrays
works. Pure numpy, so the sim and the tests run without the LiDAR.

The LD19 at 10 Hz puts points 0.8 deg apart: a 12 cm leg is about 17 points at
0.5 m and 2 at 4 m, which is why MIN_POINTS is 2.
"""
import math
from dataclasses import dataclass

import numpy as np

MIN_RANGE = 0.05         # m: closer returns are the robot itself or noise (the LD19 sends 0 for none)
MAX_RANGE = 8.0          # m: past this a leg is one point and anything matches
JUMP_M = 0.10            # m: neighbours further apart than this are different surfaces...
JUMP_PER_M = 0.03        # ... plus this per metre of range (points spread out with distance)
MIN_POINTS = 2
LEG_MIN_W = 0.05         # m: narrower is a chair or table leg, a cable, a pole
LEG_MAX_W = 0.20         # m: wider is a wall, a box, or both legs together
BOTH_MAX_W = 0.45        # m: two legs side by side, seen as one piece
PAIR_MIN = 0.10          # m between leg centres: closer and it's one leg split in two
PAIR_MAX = 0.60          # m: a long stride
ARC_DEPTH = math.pi / 4  # a round leg's visible points sit this share of its radius in
                         # front of its centre (mean of cos over the half facing the LiDAR)
MAX_SPAN = math.pi / 2   # rad: a piece seen across more than this surrounds the robot
FULL_TURN_GAP = 2.0      # a scan covering 360 deg less this many point spacings wraps round


@dataclass
class Leg:
    x: float             # centre, robot frame (m)
    y: float
    width: float         # m across, as seen
    points: int


@dataclass
class LegCandidate:
    """A person the scan suggests, in the robot's frame."""
    x: float
    y: float
    legs: int            # 2: a pair (or one piece wide enough for both), 1: a lone leg
    width: float         # m: between the legs' outer edges for a pair, the piece's width otherwise

    @property
    def range(self):
        return math.hypot(self.x, self.y)

    @property
    def bearing(self):
        return math.atan2(self.y, self.x)


def segments(angles, ranges):
    """Index arrays of the scan's pieces, each one surface, in scan order.
    Points with no usable return split the scan and belong to no piece."""
    a = np.asarray(angles, dtype=float)
    r = np.asarray(ranges, dtype=float)
    n = len(r)
    if n == 0:
        return []
    ok = np.isfinite(r) & (r >= MIN_RANGE) & (r <= MAX_RANGE)
    x, y = r * np.cos(a), r * np.sin(a)
    nxt = np.roll(np.arange(n), -1)
    gap = np.hypot(x[nxt] - x, y[nxt] - y)
    limit = JUMP_M + JUMP_PER_M * np.minimum(r, r[nxt])
    joined = ok & ok[nxt] & (gap <= limit)          # joined[i]: point i and i+1 are one surface
    step = np.median(np.abs(np.diff(a))) if n > 1 else 0.0
    span = abs(a[-1] - a[0])
    wraps = n > 2 and 2 * math.pi - span <= FULL_TURN_GAP * step
    if not wraps:
        joined[-1] = False
    if joined.all():
        return [np.arange(n)] if ok.any() else []
    # Start right after a break so no piece is cut by the scan's seam.
    start = int(np.flatnonzero(~joined)[0]) + 1 if wraps else 0
    order = np.roll(np.arange(n), -start)
    pieces, current = [], []
    for i in order:
        if ok[i]:
            current.append(i)
        if not joined[i]:
            if current:
                pieces.append(np.array(current))
            current = []
    if current:
        pieces.append(np.array(current))
    return pieces


def _in_front(piece, ranges, ok):
    """A leg stands in front of what's beside it. A piece whose neighbours on
    both sides are nearer is something further away seen through a gap."""
    n = len(ranges)
    first, last = piece[0], piece[-1]
    before, after = (first - 1) % n, (last + 1) % n
    r_first, r_last = ranges[first], ranges[last]
    nearer_before = ok[before] and ranges[before] < r_first
    nearer_after = ok[after] and ranges[after] < r_last
    return not (nearer_before and nearer_after)


def _piece(angles, ranges, idx):
    """Centre and width of the round thing the points idx lie on."""
    a, r = angles[idx], ranges[idx]
    x, y = r * np.cos(a), r * np.sin(a)
    chord = math.hypot(x[-1] - x[0], y[-1] - y[0])
    turns = (np.diff(a) + math.pi) % (2 * math.pi) - math.pi   # safe across the scan's seam
    span = float(np.sum(np.abs(turns)))
    if span > MAX_SPAN:
        return None                             # wraps round the robot: a wall, not a leg
    step = span / (len(idx) - 1) if len(idx) > 1 else 0.0
    width = chord + float(np.mean(r)) * step    # half a spacing missed at each edge
    cx, cy = float(np.mean(x)), float(np.mean(y))
    d = math.hypot(cx, cy)
    if d > 0:                                   # from its front surface to its centre
        push = ARC_DEPTH * width / 2
        cx, cy = cx + push * cx / d, cy + push * cy / d
    return Leg(cx, cy, width, len(idx))


def find_legs(scan):
    """(legs, wide): leg-sized pieces, and pieces wide enough to be two legs together."""
    angles = np.asarray(scan.angles, dtype=float)
    ranges = np.asarray(scan.ranges, dtype=float)
    ok = np.isfinite(ranges) & (ranges >= MIN_RANGE) & (ranges <= MAX_RANGE)
    legs, wide = [], []
    for idx in segments(angles, ranges):
        if len(idx) < MIN_POINTS or not _in_front(idx, ranges, ok):
            continue
        leg = _piece(angles, ranges, idx)
        if leg is None:
            continue
        if LEG_MIN_W <= leg.width <= LEG_MAX_W:
            legs.append(leg)
        elif LEG_MAX_W < leg.width <= BOTH_MAX_W:
            wide.append(leg)
    return legs, wide


def pair_legs(legs):
    """[(leg, leg or None), ...]: closest pairs first, each leg used once."""
    pairs = []
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            d = math.hypot(legs[i].x - legs[j].x, legs[i].y - legs[j].y)
            if PAIR_MIN <= d <= PAIR_MAX:
                pairs.append((d, i, j))
    used, out = set(), []
    for _, i, j in sorted(pairs):
        if i not in used and j not in used:
            used.update((i, j))
            out.append((legs[i], legs[j]))
    out += [(leg, None) for k, leg in enumerate(legs) if k not in used]
    return out


def detect_people(scan):
    """Where the scan says people stand: [LegCandidate, ...] in the robot's frame,
    nearest first."""
    legs, wide = find_legs(scan)
    people = []
    for a, b in pair_legs(legs):
        if b is None:
            people.append(LegCandidate(a.x, a.y, 1, a.width))
        else:
            span = math.hypot(a.x - b.x, a.y - b.y) + (a.width + b.width) / 2
            people.append(LegCandidate((a.x + b.x) / 2, (a.y + b.y) / 2, 2, span))
    people += [LegCandidate(w.x, w.y, 2, w.width) for w in wide]
    people.sort(key=lambda p: p.range)
    return people
