"""Scenes for following and search in the sim: walls, obstacles and leg-shaped
people around the balance car, the simulated LD19 (sim_lidar.py), and the
"perfect" camera detections the follow app would get, with dropouts and ID
swaps injected. sim/run_scenes.py drives scenes and logs them.

    world = SimWorld(SCENES["blind-corner"])
    world.advance(0.005)                 # one 5 ms control tick (or more)
    world.scans, world.detections        # what came out, as jetson/world.py types
    world.drive(Command(0.3, 10))        # what the robot is told

Frames: the robot starts at (0, 0) facing +x, and the odometry frame is that
start, so scene coordinates are odom coordinates. Pose2D here is the truth
(W3's odometry estimates it). People are drawn as two leg cylinders (12 cm
across, swinging as they walk) and a torso, all ray-visible but not solid:
the robot can't bump them. Walls and obstacles are solid.

Named scene parts (the names the LiDAR's truth labels come from):
wall* = structure, obst* = furniture, person<i>_* = person i (0 = the one
being followed).
"""
import math
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jetson"))
import balance_sim as bs                          # noqa: E402
from sim_link import SimLink                      # noqa: E402
from sim_lidar import SimLD19                     # noqa: E402
from world import Command, Detection, Pose2D, wrap_angle   # noqa: E402

WALL_HEIGHT = 2.0
WALL_THICKNESS = 0.1
LEG_RADIUS, HIP = 0.06, 0.85          # legs 12 cm across: inside W4's 5-20 cm clusters
HIP_HALF_WIDTH = 0.10                 # legs 0.2 m apart, centre to centre
TORSO_RADIUS, SHOULDER = 0.17, 1.5
STEP_HZ = 0.9                         # strides a second (each leg); ~1.8 steps/s
WALK = 0.4                            # m/s, as in sim/check_follow.py

# The camera, as in sim/check_follow.py: on the mast, 100 deg across.
CAMERA_HEIGHT = 0.40                  # MEASURE: above the floor
CAMERA_HFOV = math.radians(100.0)
CAMERA_FPS = 11.0
CAMERA_RANGE = 8.0                    # YOLO stops finding people past about this
VISIBLE_FRACTION = 0.35               # of sample points on the person in sight to count as seen


# ---- Scene parts --------------------------------------------------------------

def wall(x0, y0, x1, y1, height=WALL_HEIGHT, thickness=WALL_THICKNESS):
    """A straight wall from (x0, y0) to (x1, y1): ("box", cx, cy, half_len, half_thick, yaw, height)."""
    length = math.hypot(x1 - x0, y1 - y0)
    return ("box", (x0 + x1) / 2, (y0 + y1) / 2, length / 2 + thickness / 2, thickness / 2,
            math.atan2(y1 - y0, x1 - x0), height)


def room(x0, y0, x1, y1):
    return [wall(x0, y0, x1, y0), wall(x1, y0, x1, y1), wall(x1, y1, x0, y1), wall(x0, y1, x0, y0)]


def pillar(x, y, radius=0.15, height=WALL_HEIGHT):
    return ("cylinder", x, y, radius, height)


def chair(x, y, size=0.42, seat=0.45, back=0.8, leg=0.015):
    """Four thin legs (the LiDAR mostly sees these), a seat and a back, facing -x,
    and low rails between the legs so the robot can't drive in under the seat."""
    h = size / 2 - leg
    parts = [("cylinder", x + dx, y + dy, leg, seat) for dx in (-h, h) for dy in (-h, h)]
    rail_z, rail = 0.12, 0.01
    parts += [("slab", x + dx, y, rail, h, rail, rail_z + rail) for dx in (-h, h)]
    parts += [("slab", x, y + dy, h, rail, rail, rail_z + rail) for dy in (-h, h)]
    parts.append(("slab", x, y, size / 2, size / 2, 0.02, seat))           # seat top at `seat`
    parts.append(("slab", x + size / 2 - 0.01, y, 0.01, size / 2, (back - seat) / 2, back))
    return parts


class Route:
    """Walks waypoints at `speed`, starting at time `start`, then stands.
    pause: [(t0, t1)] times it stands still on the way. face: heading (rad) while
    standing before it moves (default: toward the first leg)."""

    def __init__(self, points, speed=WALK, start=0.0, pauses=(), face=None):
        self.points = [tuple(map(float, p)) for p in points]
        self.speed, self.start, self.pauses = speed, start, list(pauses)
        self.lengths = [math.dist(a, b) for a, b in zip(self.points, self.points[1:])]
        self.face = face

    def walked(self, t):
        moving = max(0.0, t - self.start)
        for a, b in self.pauses:
            moving -= max(0.0, min(t, b) - max(a, self.start))
        return max(0.0, moving) * self.speed

    def state(self, t):
        """(x, y, heading, speed now)."""
        d = self.walked(t)
        heading = self.face
        for (a, b), length in zip(zip(self.points, self.points[1:]), self.lengths):
            seg_heading = math.atan2(b[1] - a[1], b[0] - a[0])
            if heading is None:
                heading = seg_heading
            if d <= length and length > 0:
                f = d / length
                moving = d > 0 and t >= self.start and not any(p0 <= t < p1 for p0, p1 in self.pauses)
                return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]),
                        seg_heading if d > 0 else heading, self.speed if moving else 0.0)
            d -= length
            heading = seg_heading
        x, y = self.points[-1]
        return x, y, heading if heading is not None else 0.0, 0.0


def stand(x, y, face=math.pi):
    return Route([(x, y)], face=face)


@dataclass
class Swap:
    """At time t the tracker swaps the numbers of people a and b (b None: a gets a new number)."""
    t: float
    a: int
    b: int = None


@dataclass
class Scene:
    name: str
    about: str
    seconds: float
    people: list                       # Routes; people[0] is the person being followed
    parts: list = field(default_factory=list)   # walls, pillars, obstacles
    dropout: float = 0.05              # chance a frame misses someone in view
    dropouts: tuple = ()               # (t0, t1): the detector misses the followed person
    swaps: tuple = ()                  # Swap events
    looks: tuple = ()                  # avatar per person for camera="render" (sim_camera.LOOKS by default)
    script: tuple = ()                 # [(t, speed m/s, turn deg/s)]: drive this instead of following
    range_noise: float = 0.0           # fraction, 1 sigma, on detection range
    bearing_noise: float = 0.0         # rad, 1 sigma


def scene_mjcf(scene):
    """MJCF for the scene's walls, obstacles and people (people as mocap bodies)."""
    out = []
    wall_rgba, obst_rgba = ".75 .72 .65 1", ".55 .35 .2 1"
    for i, p in enumerate(scene.parts):
        kind = p[0]
        name = ("wall" if kind in ("box", "cylinder") and p[-1] >= 1.0 else "obst") + str(i)
        if kind == "box":
            _, cx, cy, hx, hy, yaw, h = p
            out.append(f'<geom name="{name}" type="box" pos="{cx} {cy} {h / 2}" size="{hx} {hy} {h / 2}" '
                       f'euler="0 0 {yaw}" rgba="{wall_rgba}" group="1"/>')
        elif kind == "cylinder":
            _, cx, cy, r, h = p
            rgba = wall_rgba if name.startswith("wall") else obst_rgba
            out.append(f'<geom name="{name}" type="cylinder" pos="{cx} {cy} {h / 2}" size="{r} {h / 2}" '
                       f'rgba="{rgba}" group="1"/>')
        elif kind == "slab":
            _, cx, cy, hx, hy, hz, top = p
            out.append(f'<geom name="obst{i}" type="box" pos="{cx} {cy} {top - hz}" size="{hx} {hy} {hz}" '
                       f'rgba="{obst_rgba}" group="1"/>')
    for i, _ in enumerate(scene.people):
        rgba = ".9 .2 .2 1" if i == 0 else ".2 .3 .9 1"
        for part, r, z0, z1 in (("left", LEG_RADIUS, 0.0, HIP), ("right", LEG_RADIUS, 0.0, HIP),
                                ("torso", TORSO_RADIUS, HIP, SHOULDER)):
            out.append(f'<body name="person{i}_{part}" mocap="true" pos="0 0 {(z0 + z1) / 2}">'
                       f'<geom name="person{i}_{part}" type="cylinder" size="{r} {(z1 - z0) / 2}" '
                       f'contype="0" conaffinity="0" group="2" rgba="{rgba}"/></body>')
    return "\n    ".join(out)


def legs(x, y, heading, speed, t):
    """Where the two legs are: side by side standing; swinging fore and aft walking."""
    c, s = math.cos(heading), math.sin(heading)
    swing = min(0.3, 0.6 * speed) * math.sin(2 * math.pi * STEP_HZ * t)   # +-0.12 m at 0.4 m/s
    out = []
    for side, sign in (("left", 1), ("right", -1)):
        fore = sign * swing / 2
        lat = sign * HIP_HALF_WIDTH
        out.append((x + fore * c - lat * s, y + fore * s + lat * c))
    return out


# ---- Scenes -------------------------------------------------------------------
# The robot starts at the origin facing +x. people[0] is the one being followed.

OPEN_ROOM = room(-2.0, -4.0, 10.0, 4.0)

SCENES = {s.name: s for s in [
    Scene("hallway", "you walk down a 2 m wide hallway", 22.0,
          [Route([(1.2, 0.0), (9.0, 0.0)], start=1.0)],
          room(-1.0, -1.0, 11.0, 1.0)),
    Scene("pillar", "you walk past a pillar and cross behind it", 22.0,
          [Route([(1.2, 0.5), (3.2, 0.5), (3.2, -0.5), (7.0, -0.5)], start=1.0)],
          OPEN_ROOM + [pillar(2.4, 0.0)]),
    # The plan's search check: a blind corner 1.5 m ahead.
    Scene("blind-corner", "the hallway turns left 1.5 m ahead; you walk round it at 1.2 m/s", 20.0,
          [Route([(1.5, 0.0), (1.9, 0.0), (1.9, 5.0)], speed=1.2, start=1.0)],
          [wall(-1.0, -0.8, 3.1, -0.8), wall(3.1, -0.8, 3.1, 6.0),
           wall(-1.0, 0.8, 1.5, 0.8), wall(1.5, 0.8, 1.5, 6.0), wall(-1.0, -0.8, -1.0, 0.8)]),
    Scene("t-junction", "the hallway ends in a T 2.5 m ahead; you turn right at 1.2 m/s", 20.0,
          [Route([(1.5, 0.0), (2.9, 0.0), (2.9, -5.0)], speed=1.2, start=1.0)],
          [wall(-1.0, 0.8, 2.5, 0.8), wall(2.5, 0.8, 2.5, 6.0),
           wall(-1.0, -0.8, 2.5, -0.8), wall(2.5, -0.8, 2.5, -6.0),
           wall(4.1, -6.0, 4.1, 6.0), wall(-1.0, -0.8, -1.0, 0.8)]),
    # The plan's obstacle check: a chair in the way of a goal 3 m ahead.
    Scene("chair", "a chair stands between it and you, 3 m ahead", 15.0,
          [stand(3.0, 0.0)], OPEN_ROOM + chair(1.5, 0.0)),
    Scene("crossing", "someone walks across between you, hiding you a while", 18.0,
          [Route([(1.5, 0.0), (8.0, 0.0)], start=1.0),
           Route([(3.0, 3.0), (3.0, -3.5)], speed=0.6, start=2.0)],
          OPEN_ROOM, swaps=(Swap(7.0, 0),)),
    # The bystander is in view first; you walk in from the left, and the
    # tracker swaps your numbers while you're both in view.
    Scene("bystander", "a bystander stands ahead; you walk in from the left; numbers swap", 18.0,
          [Route([(1.5, 2.5), (2.5, 0.4), (8.0, 0.4)], speed=0.6, start=0.5),
           Route([(2.2, -1.2), (2.2, -0.5)], speed=0.6, start=0.0)],
          OPEN_ROOM, swaps=(Swap(3.5, 0, 1),)),
    # No following: drive at 0.5 m/s and stop hard, to see the floor hits.
    Scene("braking", "drives at 0.5 m/s toward a wall 8 m off and stops hard", 9.0,
          [stand(9.0, 3.0)], OPEN_ROOM,
          script=((0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (5.0, 0.0, 0.0))),
]}


# ---- The world ------------------------------------------------------------------

class SimWorld:
    """A scene around the sim robot: the robot (SimLink), the LiDAR, the people
    and the camera detections, on one clock (the sim's data.time).

    camera="detections": each camera frame is the perfect Detections above.
    camera="render": each frame is a rendered picture of Rocketbox people
    (sim_camera.py) in self.images, (t, BGR image, lens pose), for the app's own YOLO;
    self.frames then keeps only the truth (who was in sight). Rows of
    telemetry also go to every function in self.row_listeners."""

    def __init__(self, scene, seed=0, settle=4.0, lidar_noise=None, payload=None, camera="detections"):
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.camera = None
        if camera == "render":
            import sim_camera
            assets, parts = sim_camera.mjcf(scene)
            robot = bs.Robot(payload=payload, scene=scene_mjcf(scene) + "\n    " + parts, assets=assets)
        else:
            robot = bs.Robot(payload=payload, scene=scene_mjcf(scene))
        self.robot = robot
        self.model, self.data = robot.model, robot.data
        self.mocap = {}
        for i in range(len(scene.people)):
            for part in ("left", "right", "torso"):
                self.mocap[i, part] = self.model.body(f"person{i}_{part}").mocapid[0]
        self.link = SimLink(robot=robot, on_row=self._on_row)
        self.t = 0.0                    # scene time; the sim's clock minus the settle time
        self._t_offset = 0.0
        self._place_people(0.0)
        self.link.advance(settle)       # stand still first (settled by ~3 s), people frozen
        self._t_offset = self.data.time
        # Standing still drifts it a few cm; put it back on the origin, so the
        # scene and odometry frames are the same. (Translation on a flat floor
        # changes nothing else.)
        self.data.qpos[0:2] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.chassis = self.model.body("chassis").id
        kw = {} if lidar_noise is None else dict(noise=lidar_noise)
        self.lidar = SimLD19(robot, seed=seed, start_time=self.data.time, **kw)
        self.rest_pitch = robot.pitch_deg()
        if camera == "render":
            self.camera = sim_camera.SimCamera(robot, scene, self.rest_pitch)
            self.camera.place_people(0.0)
        self.images = deque()                     # (t, BGR image, lens pose) with camera="render", for the taking
        self.row_listeners = []
        self.ids = {i: i + 1 for i in range(len(scene.people))}    # tracker numbers
        self._next_id = 100
        self._seen_before = {}
        self._swaps = sorted(scene.swaps, key=lambda s: s.t)
        self._frame_due = 0.0
        self.scans, self.scan_truth = [], []      # Scan, (labels, person index) per point
        self.poses, self.rows = [], []            # truth Pose2D and telemetry, every tick
        self.people_log = []                      # (t, [(x, y, heading, speed)...]) every tick
        self.frames = []                          # (t, [Detection], truth: [(person, seen, hidden_by, track_id)])
        self.commands = []                        # (t, Command)
        self.contacts = 0                         # ticks the robot touched a wall or obstacle

    # ---- clock and logging
    def _on_row(self, row):
        if not hasattr(self, "lidar"):
            return
        self.rows.append(row)
        self.t = self.data.time - self._t_offset
        self._place_people(self.t)
        mujoco.mj_kinematics(self.model, self.data)
        self.poses.append(self.pose())
        self.people_log.append((self.t, [r.state(self.t) for r in self.scene.people]))
        if self._touching():
            self.contacts += 1
        scan = self.lidar.poll()
        if scan is not None:
            scan.t0 -= self._t_offset
            scan.stamps = scan.stamps - self._t_offset
            self.scans.append(scan)
            self.scan_truth.append(self.lidar.last)
        if self.camera is not None:
            self.camera.place_people(self.t)
        while self._frame_due <= self.t + 1e-9:
            frame = self._camera_frame(self._frame_due)
            if self.camera is not None:
                frame = (frame[0], [], frame[2])           # the app finds people itself
                self.images.append((self._frame_due, self.camera.render(), self.camera.lens()))
            self.frames.append(frame)
            self._frame_due += 1.0 / CAMERA_FPS
        for listener in self.row_listeners:
            listener(row)

    def _place_people(self, t):
        for i, route in enumerate(self.scene.people):
            x, y, heading, speed = route.state(t)
            for (lx, ly), part in zip(legs(x, y, heading, speed, t), ("left", "right")):
                self.data.mocap_pos[self.mocap[i, part]] = (lx, ly, HIP / 2)
            self.data.mocap_pos[self.mocap[i, "torso"]] = (x, y, (HIP + SHOULDER) / 2)

    def _touching(self):
        for c in self.data.contact[:self.data.ncon]:
            names = (self.model.geom(c.geom1).name or "", self.model.geom(c.geom2).name or "")
            if any(n.startswith(("wall", "obst")) for n in names):
                return True
        return False

    def advance(self, seconds):
        self.link.advance(seconds)

    def drive(self, command):
        """command: Command (m/s, deg/s) or a (speed, turn) pair."""
        if not isinstance(command, Command):
            command = Command(*command)
        command = command.clamped()
        self.commands.append((self.t, command))
        self.link.drive(command.speed_mps, command.turn_dps)

    # ---- truth
    def pose(self):
        """The robot's true Pose2D (odom = where it started)."""
        q = self.data.qpos
        heading = math.radians(self.robot.heading_deg())
        vel = self.data.qvel
        v = vel[0] * math.cos(heading) + vel[1] * math.sin(heading)
        omega = float(self.robot.orientation() @ vel[3:6] @ np.array([0, 0, 1.0]))
        return Pose2D(t=self.t, x=float(q[0]), y=float(q[1]), heading=wrap_angle(heading),
                      v=float(v), omega=omega,
                      pitch=math.radians(self.robot.pitch_deg() - self.rest_pitch))

    def fallen(self):
        return abs(self.robot.pitch_deg() - self.rest_pitch) > 30

    # ---- camera
    def _sight(self, cam, i, xy):
        """Fraction of sample points on person i the camera sees, and what hides the rest."""
        to = np.array(xy) - cam[:2]
        n = np.linalg.norm(to)
        side = np.array([-to[1], to[0]]) / max(n, 1e-6)
        seen, by_person, by_structure = 0, 0, 0
        samples = [(w, z) for w in (-0.15, 0.0, 0.15) for z in (0.3, 0.9, 1.3, 1.6)]
        gid = np.zeros(1, dtype=np.int32)
        groups = np.array([0, 1, 1, 0, 0, 0], dtype=np.uint8)      # walls, obstacles, people
        for w, z in samples:
            target = np.array([xy[0] + w * side[0], xy[1] + w * side[1], z])
            vec = target - cam
            d = mujoco.mj_ray(self.model, self.data, cam, vec, groups, 1, self.chassis, gid)
            name = self.model.geom(gid[0]).name if gid[0] >= 0 else ""
            if d < 0 or d > 0.97 or name.startswith(f"person{i}_"):
                seen += 1
            elif name.startswith("person"):
                by_person += 1
            else:
                by_structure += 1
        hidden_by = "none" if seen == len(samples) else (
            "pedestrian" if by_person >= by_structure else "structure")
        return seen / len(samples), hidden_by

    def _camera_frame(self, t):
        """What a detector and tracker would hand on at time t: one Detection per
        person in view, numbered by the tracker, with the injected faults."""
        while self._swaps and self._swaps[0].t <= t:
            s = self._swaps.pop(0)
            if s.b is None:
                self.ids[s.a] = self._new_id()
            else:
                self.ids[s.a], self.ids[s.b] = self.ids[s.b], self.ids[s.a]
        pose = self.pose()
        cam = np.array([pose.x, pose.y, CAMERA_HEIGHT])
        dets, truth = [], []
        for i, route in enumerate(self.scene.people):
            x, y, _, _ = route.state(t)
            rel = pose.to_robot((x, y))
            rng_true = float(np.hypot(*rel))
            bearing = math.atan2(rel[1], rel[0])
            in_view = abs(bearing) < CAMERA_HFOV / 2 and 0.3 < rng_true < CAMERA_RANGE
            visible, hidden_by = self._sight(cam, i, (x, y)) if in_view else (0.0, "none")
            seen = in_view and visible >= VISIBLE_FRACTION
            if in_view and not seen and hidden_by == "none":
                hidden_by = "structure"
            truth.append((i, seen, hidden_by if in_view else "out-of-view", self.ids[i]))
            if not seen:
                self._seen_before[i] = False
                continue
            if self._seen_before.get(i) is False:            # back in sight: a new number
                self.ids[i] = self._new_id()
                truth[-1] = truth[-1][:3] + (self.ids[i],)
            self._seen_before[i] = True
            dropped = self.rng.random() < self.scene.dropout or (
                i == 0 and any(a <= t < b for a, b in self.scene.dropouts))
            if dropped:
                continue
            r = rng_true * (1 + self.scene.range_noise * self.rng.normal())
            b = bearing + self.scene.bearing_noise * self.rng.normal()
            likeness = float(np.clip((0.9 if i == 0 else 0.35) + 0.05 * self.rng.normal(), 0, 1))
            dets.append(Detection(t=t, bearing=wrap_angle(b), range=r, range_source="box",
                                  track_id=self.ids[i], likeness=likeness))
        return t, dets, truth

    def _new_id(self):
        self._next_id += 1
        return self._next_id
