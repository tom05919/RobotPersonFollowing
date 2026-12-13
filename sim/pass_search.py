"""Experimental close-pass search for MuJoCo only. No changes to target identity."""
import math
from collections import deque
from dataclasses import replace
from statistics import median

from stack import LOSS_MARGIN, Stack
from world import wrap_angle


class PassStack(Stack):
    """Keep the last sighting and a possible pass behind as separate places to look."""

    def __init__(self, config, lock=None, lidar_hints=True, allow_frontier=False):
        self.lock = lock             # rendered camera provides actual box widths
        self.lidar_hints = lidar_hints
        self.allow_frontier = allow_frontier
        super().__init__(config)

    def reset(self, t=None):
        super().reset(t)
        self.samples = deque()
        self.bystanders = []
        self.previous = None
        self.approach_at = -math.inf
        self.rear = None
        self.hint = None
        self.started_look = False
        self.cue = None

    def update(self, t, pose, dt, frame=False, target=None, others=()):
        if frame and target is not None:
            while self.samples and t - self.samples[0][0] > 0.4:
                self.samples.popleft()
            box = self.lock.carrier if self.lock is not None else None
            width = box[2] - box[0] if box is not None else None
            # Odometry bearing removes the robot's own turn.
            self.samples.append((t, pose.heading + target.bearing, target.box_range, width))
            self.previous = self.rear = self.hint = None
            self.started_look = False
            self.cue = None
        if frame and not self.started_look and self.samples and t - self.samples[-1][0] <= 1.5:
            self._pass_hint(t, pose, target is None)
        command = super().update(t, pose, dt, frame, target, others)
        if frame and target is not None:
            self.bystanders = self.others
        return command

    def _pass_hint(self, t, pose, missing):
        t0, front, r0, w0 = self.samples[0]
        last, bearing, r, w = self.samples[-1]
        age = t - last
        sweep = wrap_angle(bearing - front)
        side = -1 if sweep < 0 else 1
        crossing = abs(sweep) > math.radians(12) and abs(sweep) > math.radians(60) * (last - t0)
        closing = (r0 and r and r0 - r > 0.25) or (w0 and w and w > 1.35 * w0)
        # A bad final leg match can put a close pass outside the fused gap.
        if (missing and self.selector.mode == "follow" and self.estimate is not None
                and (crossing or closing)
                and r and r <= self.selector.FOLLOW_DISTANCE + LOSS_MARGIN):
            self.selector.lose_nearby(self.estimate, pose, t)
        if age >= 0.15 and (crossing or closing):
            self.rear = front + side * math.radians(145)
            self.cue = "camera"
        if not self.lidar_hints or self._pending_legs is None:
            return
        stamp, legs, _ = self._pending_legs
        candidates = []
        near = []
        for (x, y), c in legs:
            dx, dy = x - pose.x, y - pose.y
            distance = math.hypot(dx, dy)
            offset = wrap_angle(math.atan2(dy, dx) - front)
            if abs(offset) < math.radians(20) and distance < self.selector.FOLLOW_DISTANCE + LOSS_MARGIN:
                near.append(distance)
            if c.legs != 2 or any(math.dist((x, y), p) < 0.4 for p in self.bystanders):
                continue
            if distance > 2.5 or abs(offset) < math.radians(100):
                continue
            if crossing and offset * side < 0 and abs(offset) < math.radians(155):
                continue
            candidates.append((x, y))

        # A straight pass can vanish into the mast's rear blind wedge.
        # Look behind if a closing return vanished too, even without a pair behind.
        ranges = [d for _, _, d, _ in self.samples if d]
        if len(near) == 1 and age <= 0.25 and ranges and near[0] < median(ranges) - 0.15:
            self.approach_at = t
        if not missing:
            return
        if not near and t - self.approach_at <= 0.5 and age >= 0.25 and self.rear is None:
            self.rear = front + side * math.radians(165)
            self.cue = "approach"

        prev = self.previous
        self.previous = None
        if len(candidates) != 1 or (near and not crossing):
            return
        xy = candidates[0]
        self.previous = stamp, xy
        if prev is None or not 0 < stamp - prev[0] <= 0.25:
            return
        if math.dist(prev[1], xy) <= 0.15 + 3.0 * (stamp - prev[0]):
            self.hint = math.atan2(xy[1] - pose.y, xy[0] - pose.x)
            self.cue = "pair"

    def _navigate(self, pose, dt):
        sel = self.selector
        if sel.look_here and self.goal.kind == "viewpoint" and not self._has_box:
            if not self.started_look and (self.hint is not None or self.rear is not None):
                first = self.hint if self.hint is not None else self.rear
                sign = -1 if wrap_angle(first - pose.heading) < 0 else 1
                # A continuous turn to the rear, then cover the remaining headings.
                sel.looks = [wrap_angle(first + sign * math.radians(a)) for a in (0, 90, 180, 270)]
                sel.look_since, sel.look_start = None, pose.t
                self.goal = replace(self.goal, face=sel.looks[0])
                self.started_look = True
            if not self.allow_frontier and self.goal.xy != (pose.x, pose.y):
                # Even after a full sweep, look toward a doorway from here.
                face = math.atan2(self.goal.y - pose.y, self.goal.x - pose.x)
                self.goal = replace(self.goal, x=pose.x, y=pose.y, face=face)
        return super()._navigate(pose, dt)
