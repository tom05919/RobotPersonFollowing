"""A simulated LD19 on the sim robot: 450 rays a revolution at 10 Hz, cast with
MuJoCo's ray caster from a point fixed to the chassis, so the scan plane tilts
with the body. When the robot leans, rays hit the floor, as the real one's do
(the floor hits the tilt filter in jetson/scan.py has to remove).

    lidar = SimLD19(robot)                 # robot: balance_sim.Robot
    scan = lidar.poll()                    # after every 5 ms tick; a Scan once a revolution ends

The sensor turns clockwise seen from above, like the real one, so points come
in order of decreasing (left-positive) angle. Each point is cast at the pose
the robot has when it is measured, so turning smears the scan the way it does
on the robot. The Scan is already in the robot frame (angle flipped, mount
angle added), as jetson/world.py says the driver hands it on; a point with no
return keeps its slot with range NaN.

Every point also gets a truth label (what the ray hit, see HIT_*) for checks
and for testing the tilt filter and the leg detector; the robot never sees it.
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jetson"))
from world import Scan, wrap_angle   # noqa: E402

POINTS = 450                 # per revolution: 4,500 points/s at 10 Hz
RATE_HZ = 10.0
MIN_RANGE, MAX_RANGE = 0.02, 12.0
RANGE_NOISE = 0.015          # m, 1 sigma. ESTIMATE: LD19 datasheet accuracy is +/-45 mm
STRENGTH = 200.0             # what a hit reports (jetson/world.py: sim uses 200)
# Where the scan plane sits on the robot, from the axle centre (robot frame).
# MEASURE: "low on the lid" of the Jetson case, whose top is ~205 mm above the axle.
MOUNT = (0.0, 0.0, 0.23)
# The camera mast blocks a wedge behind the sensor (plan: mast's blind wedge
# pointing backward). MEASURE from the first real scans.
BLIND_WEDGE_CENTER = math.pi
BLIND_WEDGE_HALF = math.radians(8.0)

# Truth labels for each point.
HIT_NONE, HIT_FLOOR, HIT_WALL, HIT_OBSTACLE, HIT_PERSON, HIT_ROBOT, HIT_BLIND = range(7)
HIT_NAMES = ("none", "floor", "wall", "obstacle", "person", "robot", "blind")


def geom_labels(model):
    """Per geom: (truth label, person index or -1), from the geom names sim_world.py gives."""
    labels = np.full(model.ngeom, HIT_ROBOT, dtype=np.int8)
    person = np.full(model.ngeom, -1, dtype=np.int16)
    for g in range(model.ngeom):
        name = model.geom(g).name or ""
        if name == "floor":
            labels[g] = HIT_FLOOR
        elif name.startswith("wall"):
            labels[g] = HIT_WALL
        elif name.startswith("obst"):
            labels[g] = HIT_OBSTACLE
        elif name.startswith("person"):
            labels[g] = HIT_PERSON
            person[g] = int(name[len("person"):].split("_")[0])
    return labels, person


class SimLD19:
    def __init__(self, robot, seed=0, noise=RANGE_NOISE, mount=MOUNT, start_time=None):
        self.robot = robot
        self.model, self.data = robot.model, robot.data
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.mount = np.array(mount, dtype=float)
        self.chassis = self.model.body("chassis").id
        self.labels, self.person_of = geom_labels(self.model)
        self.groups = np.ones(6, dtype=np.uint8)
        self.groups[4] = 0          # group 4: the camera's rendered people (sim_camera.py); the LiDAR sees their legs
        # Sweep order: clockwise from straight ahead, so the angle goes down.
        self.angles = wrap_angle(-2 * math.pi * np.arange(POINTS) / POINTS)
        self.period = 1.0 / RATE_HZ
        self.t0 = self.data.time if start_time is None else start_time
        self._new_revolution(self.t0)
        self.scans = 0

    def _new_revolution(self, t0):
        self.t0 = t0
        self.stamps = t0 + np.arange(POINTS) * self.period / POINTS
        self.ranges = np.full(POINTS, np.nan)
        self.strength = np.zeros(POINTS)
        self.truth = np.full(POINTS, HIT_NONE, dtype=np.int8)
        self.truth_person = np.full(POINTS, -1, dtype=np.int16)
        self.next = 0
        self.last = None              # the last finished revolution's truth

    def cast(self, angles):
        """Cast rays at these robot-frame angles from the current pose.
        Returns (ranges with NaN for no return, truth labels, person index)."""
        chassis_pos = self.data.xpos[self.chassis]
        rot = self.data.xmat[self.chassis].reshape(3, 3)
        origin = chassis_pos + rot @ self.mount
        local = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
        vec = (local @ rot.T).ravel()                        # tilts with the body
        n = len(angles)
        geomid = np.zeros(n, dtype=np.int32)
        dist = np.zeros(n)
        mujoco.mj_multiRay(self.model, self.data, origin, vec, self.groups, 1, self.chassis,
                           geomid, dist, None, n, MAX_RANGE)
        hit = (geomid >= 0) & (dist >= 0)
        labels = np.where(hit, self.labels[np.maximum(geomid, 0)], HIT_NONE).astype(np.int8)
        person = np.where(hit, self.person_of[np.maximum(geomid, 0)], -1).astype(np.int16)
        ranges = np.where(hit, dist, np.nan)
        if self.noise:
            ranges = ranges + self.rng.normal(0.0, self.noise, n)
        ranges[(ranges < MIN_RANGE) | (ranges > MAX_RANGE)] = np.nan
        labels[~np.isfinite(ranges) & (labels != HIT_NONE)] = HIT_NONE
        blind = np.abs(wrap_angle(angles - BLIND_WEDGE_CENTER)) < BLIND_WEDGE_HALF
        ranges[blind] = np.nan
        labels[blind] = HIT_BLIND
        person[~np.isfinite(ranges)] = -1
        return ranges, labels, person

    def poll(self):
        """Measure every point due by now (data.time). Returns the finished Scan
        when a revolution completes, else None. Call after each control tick."""
        now = self.data.time
        done = None
        while True:
            end = int(np.searchsorted(self.stamps, now, side="right"))
            if end > self.next:
                i = slice(self.next, end)
                r, lab, per = self.cast(self.angles[i])
                self.ranges[i], self.truth[i], self.truth_person[i] = r, lab, per
                self.strength[i] = np.where(np.isfinite(r), STRENGTH, 0.0)
                self.next = end
            if self.next < POINTS:
                return done
            done = Scan(t0=self.t0, angles=self.angles.copy(), ranges=self.ranges.copy(),
                        strength=self.strength.copy(), stamps=self.stamps.copy())
            truth = (self.truth.copy(), self.truth_person.copy())
            self.scans += 1
            self._new_revolution(self.t0 + self.period)
            self.last = truth
