"""Keeps hold of the person being followed, by how they look and nothing else.

The tracker (BoT-SORT) numbers the boxes from frame to frame, but a number
doesn't stay with a person: it can move onto someone else when two boxes
overlap, and the same person gets a new number after a gap. Where a box is
doesn't decide who it is either: people move fast, jump, and leave the picture
and come back. So only looks decide.

Each box's look is an OSNet vector (appearance.py: 512 numbers, unit length).
Each frame:
1. Score every whole box (not a leg box inside a bigger one), 0 to 1:
   - c: its best cosine to their stored looks, mapped to 0..1 between COS_LO
     (most other people score below it) and COS_HI (their own pictures score
     above it);
   - p: an online classifier's probability that it's them. The classifier
     learns them against the people seen with them here: their looks are
     positives, everyone else's negatives. It weighs the features that
     actually differ (two people in jeans: the jeans count for nothing). It
     exists once there are NEG_MIN negatives, and is refit every
     SAMPLE_EVERY_S;
   - the score is min(c, p): it must look like them and more like them than
     like the others here. Before the classifier exists, c alone.
2. Evidence per track number: a running average of its scores (EVIDENCE of
   the old value kept each frame). A new number starts at 0, so it has to look
   like them for a frame or two; one bad frame doesn't flip anything. Two
   boxes can't both be them: in a frame where they're seen, every other box
   counts as scoring 0, so a bystander can't build evidence beside them and
   take over the moment they're hidden.
3. The box with the most evidence is them if it clears ACCEPT, or if it's the
   number already carrying them and it clears KEEP, or if their number is gone
   from the frame and a number new this frame scores CONFIDENT (the tracker
   renumbered them: no need to wait for evidence; a bystander's number isn't
   new, so it can't step in this way). A box scoring under
   NOT_THEM this frame is never them, whatever its number: that is what stops
   the tracker moving their number onto someone passing. Nothing qualifies:
   they're not seen this frame. Ties go to the highest score.
4. Their parts are YOLO's extra boxes on their legs: mostly inside their box,
   ending at their feet, and clearly smaller (at most PART_HEIGHT of their
   height, PART_AREA of their box). Their box is the union. Someone further
   back sits inside their box but ends higher up; someone at their shoulder is
   nearly their size: neither is a part.
5. Learning, every SAMPLE_EVERY_S per number, only in frames where they're
   seen: their look becomes a positive if it scored at least CONFIDENT,
   nobody else's box overlaps theirs (a crop with two people in it is never
   learned as them) and it's at least DRIFT_COS alike to the click (a slow
   slide can't carry the model onto someone else). In that same frame their
   parts (leg boxes inside their box) become positives too, so their legs are
   known before close up leaves only legs. Every other whole box that
   doesn't overlap theirs becomes a negative: two boxes can't both be them.

After LOST_S without them it lets go: click them again.

Pure numpy, so the sim and the tests run without a camera or torch.
"""
import numpy as np

# Fitted 2026-12-11 with reid_compare.py on the realistic sim's crossing and
# bystander runs, seed 0 (logs/reid_band.md): other people's 90th percentile
# cosine to the click, and the person's own 10th. Refit on recorded real runs.
COS_LO = 0.41
COS_HI = 0.84
ACCEPT = 0.6             # evidence for a number to become them
KEEP = 0.3               # evidence for the number carrying them to keep them
NOT_THEM = 0.05          # a box scoring under this in a frame is never them in that frame
EVIDENCE = 0.6           # share of a number's evidence kept each frame
FORGET_S = 3.0           # a number unseen this long loses its evidence
CONFIDENT = 0.75         # a look scoring this much may become a positive ...
DRIFT_COS = 0.6          # ... if it's this alike to the click
SAMPLE_EVERY_S = 0.5     # at most one sample per number this often; the classifier is refit as often
POS_MAX = 200            # positives kept (the click stays for good)
NEG_MAX = 400            # negatives kept
NEG_MIN = 5              # negatives needed before the classifier is used
L2 = 0.01                # the classifier's weight penalty
ITERS = 50               # gradient steps per refit (warm-started from the last fit)
STEP = 2.0               # gradient step: the looks are unit vectors, so this is stable
LOST_S = 10.0            # after this long unseen, let go
FRAGMENT_INSIDE = 0.8    # a box this much inside a bigger one is part of that person
MEMBER_INSIDE = 0.7      # a box this much inside their box is one of their parts
MEMBER_GROW = 0.1        # ... their box grown by this much each side (fraction of its size) ...
PART_FEET = 0.08         # ... and ending within this share of their height of their feet: a leg
                         # box ends at their feet; someone further back inside their box ends higher
PART_HEIGHT = 0.8        # a part is no taller than this share of them (legs: about half); a box
                         # near their height is another person at their distance
PART_AREA = 0.6          # ... and covers at most this share of their box (one leg: about a third)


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


def boxes_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def whole_people(people):
    """people [(track_id, box, look), ...] without the boxes that are mostly inside
    a bigger one: YOLO's extra boxes on one person's legs or torso."""
    return [p for p in people
            if not any(q is not p and area(q[1]) > area(p[1])
                       and inside(p[1], q[1]) >= FRAGMENT_INSIDE for q in people)]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class TargetLock:
    def __init__(self):
        self.clear()

    def clear(self):
        self.track_id = None          # tracker number carrying them now
        self.box = None               # their box the last time they were seen (with their parts)
        self.carrier = None           # ... the one box carrying them then
        self.seen_at = None
        self.members = set()          # tracker numbers that were part of them this frame
        self.click = None             # their look when clicked
        self.positives = []           # their looks since (the click is kept apart, for good)
        self.negatives = []           # other people's looks seen with them
        self.evidence = {}            # track number -> (evidence, last seen)
        self.sampled = {}             # track number -> when it last gave a sample
        self.w, self.b = None, 0.0    # the classifier, once trained
        self.fit_at = float("-inf")
        self.new_samples = False

    @property
    def locked(self):
        return self.box is not None

    @property
    def trained(self):
        return self.w is not None

    def lock(self, person, now, others=()):
        """Start following person (track_id, box, look), seen at time now.
        others: the other people in that frame [(track_id, box, look), ...]:
        they're not them, so they're the first negatives."""
        self.clear()
        self.track_id, self.box, look = person
        self.carrier, self.seen_at, self.members = self.box, now, {self.track_id}
        if look is not None:
            self.click = np.asarray(look, dtype=np.float64)
        self.evidence[self.track_id] = (1.0, now)
        for p in others:
            if p[0] != self.track_id and p[2] is not None and not boxes_overlap(p[1], self.box):
                self.negatives.append(np.asarray(p[2], dtype=np.float64))
                self.sampled[p[0]] = now
        self._fit(now)

    # --- scoring --------------------------------------------------------

    def _looks_of_them(self):
        return ([self.click] if self.click is not None else []) + self.positives

    def similarity(self, look):
        """look's best cosine to their looks; None if either is unknown."""
        mine = self._looks_of_them()
        if look is None or not mine:
            return None
        return float(np.max(np.stack(mine) @ np.asarray(look, dtype=np.float64)))

    def score(self, look):
        """How much look is them, 0 to 1; None if look or their looks are unknown."""
        cos = self.similarity(look)
        if cos is None:
            return None
        look = np.asarray(look, dtype=np.float64)
        c = min(1.0, max(0.0, (cos - COS_LO) / (COS_HI - COS_LO)))
        if self.w is None:
            return c
        return min(c, float(_sigmoid(look @ self.w + self.b)))

    # --- each frame -----------------------------------------------------

    def update(self, people, now):
        """Their box in this frame of people [(track_id, box, look), ...], or None."""
        self.members = set()
        if not self.locked:
            return None
        if now - self.seen_at > LOST_S:
            self.clear()
            return None
        whole = whole_people(people)
        scores = {id(p): self.score(p[2]) for p in whole}
        before = {k: v[0] for k, v in self.evidence.items()}
        for p in whole:
            s = scores[id(p)]
            old = self.evidence.get(p[0], (0.0, now))[0]
            self.evidence[p[0]] = (old if s is None else EVIDENCE * old + (1 - EVIDENCE) * s, now)
        self.evidence = {k: v for k, v in self.evidence.items() if now - v[1] <= FORGET_S}

        def ev(p):
            return self.evidence[p[0]][0]

        possible = [p for p in whole if scores[id(p)] is None or scores[id(p)] >= NOT_THEM]
        if not possible:
            return None
        # Ties (two boxes nothing tells apart) go to the higher score, then the
        # higher raw cosine to their looks.
        best = max(possible, key=lambda p: (ev(p), scores[id(p)] or 0.0, self.similarity(p[2]) or -1.0))
        chosen = None
        carried = any(p[0] == self.track_id for p in whole)
        if ev(best) >= ACCEPT or (best[0] == self.track_id and ev(best) >= KEEP):
            chosen = best
        elif not carried and best[0] not in before and (scores[id(best)] or 0.0) >= CONFIDENT:
            chosen = best                  # renumbered: their number is gone, a new one is clearly them
        else:
            current = next((p for p in possible if p[0] == self.track_id), None)
            if current is not None and ev(current) >= KEEP:
                chosen = current
        if chosen is None:
            return None

        where = grow(chosen[1], MEMBER_GROW)
        feet, height = chosen[1][3], chosen[1][3] - chosen[1][1]
        parts = [chosen] + [p for p in people if p is not chosen and area(p[1]) < area(chosen[1])
                            and inside(p[1], where) >= MEMBER_INSIDE
                            and abs(p[1][3] - feet) <= PART_FEET * height
                            and p[1][3] - p[1][1] <= PART_HEIGHT * height
                            and area(p[1]) <= PART_AREA * area(chosen[1])]
        self.track_id, self.seen_at, self.carrier = chosen[0], now, chosen[1]
        self.box = union([p[1] for p in parts])
        self.members = {p[0] for p in parts}
        for p in whole:                    # two boxes can't both be them: the rest scored 0
            if p is not chosen and p[0] not in self.members:
                self.evidence[p[0]] = (EVIDENCE * before.get(p[0], 0.0), now)
        self._learn(chosen, scores[id(chosen)], [p for p in whole if p is not chosen], parts, now)
        return self.box

    # --- learning -------------------------------------------------------

    def _due(self, track_id, now):
        return now - self.sampled.get(track_id, float("-inf")) >= SAMPLE_EVERY_S

    def _learn(self, chosen, score, others, parts, now):
        others = [p for p in others if p not in parts]
        crowded = any(boxes_overlap(p[1], chosen[1]) for p in others)
        look = chosen[2]
        sure = look is not None and score is not None and score >= CONFIDENT and not crowded
        if (sure and self._due(chosen[0], now)
                and (self.click is None or float(np.dot(look, self.click)) >= DRIFT_COS)):
            self.positives = (self.positives + [np.asarray(look, dtype=np.float64)])[-POS_MAX:]
            self.sampled[chosen[0]] = now
            self.new_samples = True
        if sure:                           # their leg boxes, in a frame where they're surely them
            for p in parts[1:]:
                if p[2] is not None and self._due(p[0], now):
                    self.positives = (self.positives + [np.asarray(p[2], dtype=np.float64)])[-POS_MAX:]
                    self.sampled[p[0]] = now
                    self.new_samples = True
        for p in others:
            if p[2] is not None and not boxes_overlap(p[1], chosen[1]) and self._due(p[0], now):
                self.negatives = (self.negatives + [np.asarray(p[2], dtype=np.float64)])[-NEG_MAX:]
                self.sampled[p[0]] = now
                self.new_samples = True
        if self.new_samples and now - self.fit_at >= SAMPLE_EVERY_S:
            self._fit(now)

    def _fit(self, now):
        """Refit the classifier: L2-regularised logistic regression, them against
        the others, each side weighted equally however many samples it has."""
        mine = self._looks_of_them()
        if len(self.negatives) < NEG_MIN or not mine:
            return
        x = np.vstack(mine + self.negatives)
        y = np.r_[np.ones(len(mine)), np.zeros(len(self.negatives))]
        weight = np.where(y == 1, 0.5 / len(mine), 0.5 / len(self.negatives))
        w = self.w if self.w is not None else np.zeros(x.shape[1])
        b = self.b
        for _ in range(ITERS):
            g = weight * (_sigmoid(x @ w + b) - y)
            w = w - STEP * (x.T @ g + L2 * w)
            b = b - STEP * float(g.sum())
        self.w, self.b, self.fit_at, self.new_samples = w, b, now, False
