#!/usr/bin/env python3
"""Run the following-and-search scenes (sim/sim_world.py) headless and log
scans, pose and truth, for the LiDAR, person, map and search work to test on.

    python3 sim/run_scenes.py                      every scene, a line each
    python3 sim/run_scenes.py blind-corner chair   just those
    python3 sim/run_scenes.py --log logs/scenes    ... and save <scene>.npz there
    python3 sim/run_scenes.py --controller still   don't drive (scans of a standing robot)

Scenes with a script (braking) drive it. The others follow with today's
FollowController (jetson/follow.py, the plan's condition 1) fed by the sim's
camera detections: no map, no avoiding, so it bumps the chair and loses you
at the corner. That's the baseline the new stack has to beat; other
controllers plug in through run(scene, controller=...): anything with
step(t, pose, scan, detections, dt) -> Command, where scan is the newest Scan
or None and detections are this camera frame's (or None between frames).

The log (load it with load_run()) holds, all in the odometry frame of
jetson/world.py (the robot starts at (0, 0) facing +x):
  scan_t0, scan_angles, scan_ranges, scan_strength, scan_stamps   (scans, 450)
  scan_truth (what each ray hit: sim_lidar.HIT_*), scan_person (which person)
  pose (t, x, y, heading, v, omega, pitch) at 200 Hz, the truth
  telemetry: the robot's 200 Hz telemetry rows (tools/log_robot.py COLUMNS)
  people (t, person, x, y, heading, speed) at 200 Hz
  detections (t, bearing, range, track_id, likeness, person)
  sight (t, person, seen, hidden_by code, track_id) per camera frame
  commands (t, speed m/s, turn deg/s)
  scene: JSON with the walls and obstacles (sim_world.Scene.parts)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jetson"))
sys.path.insert(0, str(HERE.parent / "tools"))
from follow import FollowController, Target      # noqa: E402
from log_robot import COLUMNS                     # noqa: E402
from sim_lidar import HIT_FLOOR, HIT_NAMES, POINTS  # noqa: E402
from sim_world import SCENES, SimWorld            # noqa: E402
from world import Command, Detection, Pose2D, Scan  # noqa: E402

HIDDEN_CODES = {"none": 0, "pedestrian": 1, "structure": 2, "out-of-view": 3}
CONTROL_DT = 0.02                 # s between controller steps (50 Hz)


class Script:
    """Drive a fixed list of (t, speed m/s, turn deg/s), each held until the next."""

    def __init__(self, steps):
        self.steps = sorted(steps)

    def step(self, t, pose, scan, detections, dt):
        cmd = (0.0, 0.0)
        for t0, speed, turn in self.steps:
            if t >= t0:
                cmd = (speed, turn)
        return Command(*cmd)


class Still:
    def step(self, t, pose, scan, detections, dt):
        return Command.stop()


class DirectFollow:
    """Today's app in its simplest form: lock on the most alike detection, keep
    its number, and feed FollowController. Lets go (stops) when it's gone."""

    LOCK_LIKENESS = 0.7

    def __init__(self):
        self.ctrl = FollowController()
        self.track = None
        self.target = None
        self.last_t = None

    def step(self, t, pose, scan, detections, dt):
        if detections is not None:
            mine = [d for d in detections if d.track_id == self.track]
            if not mine:
                alike = [d for d in detections if d.likeness >= self.LOCK_LIKENESS]
                mine = sorted(alike, key=lambda d: -d.likeness)[:1]
            if mine and mine[0].range is not None:
                d = mine[0]
                self.track = d.track_id
                self.target = Target(math.degrees(d.bearing), d.range)
            else:
                self.target = None
            step_dt = t - self.last_t if self.last_t is not None else dt
            self.last_t = t
            self.cmd = self.ctrl.update(self.target, step_dt)
        return Command(*getattr(self, "cmd", (0.0, 0.0)))


def default_controller(scene):
    return Script(scene.script) if scene.script else DirectFollow()


def run(scene, controller=None, seed=0, log=None):
    """Run one scene. Returns (summary dict, SimWorld)."""
    world = SimWorld(scene, seed=seed)
    controller = controller or default_controller(scene)
    n_scans, n_frames = 0, 0
    max_tilt, min_gap = 0.0, 99.0
    t = 0.0
    while t < scene.seconds - 1e-9:
        world.advance(CONTROL_DT)
        t = world.t
        scan = world.scans[-1] if len(world.scans) > n_scans else None
        n_scans = len(world.scans)
        dets = None
        if len(world.frames) > n_frames:
            dets = world.frames[-1][1]
            n_frames = len(world.frames)
        pose = world.poses[-1]
        world.drive(controller.step(t, pose, scan, dets, CONTROL_DT))
        max_tilt = max(max_tilt, abs(math.degrees(pose.pitch)))
        x, y, _, _ = scene.people[0].state(t)
        min_gap = min(min_gap, math.hypot(x - pose.x, y - pose.y))
        if world.fallen():
            break
    summary = summarize(world, max_tilt, min_gap)
    if log:
        save(world, Path(log) / f"{scene.name}.npz")
    return summary, world


def summarize(world, max_tilt, min_gap):
    labels = np.array([lab for lab, _ in world.scan_truth]) if world.scan_truth else np.zeros((0, POINTS))
    floor = labels == HIT_FLOOR
    floor_ranges = np.array([s.ranges[f] for s, f in zip(world.scans, floor)], dtype=object)
    near_floor = min((r.min() for r in floor_ranges if len(r)), default=None)
    floor_angles = np.concatenate([s.angles[f] for s, f in zip(world.scans, floor)]) if floor.any() else []
    ahead = int(np.sum(np.abs(floor_angles) < math.pi / 2)) if len(floor_angles) else 0
    pts = sum(int(np.isfinite(s.ranges).sum()) for s in world.scans)
    seen = [s for _, _, truth in world.frames for s in truth if s[0] == 0]
    return dict(
        seconds=world.t, scans=len(world.scans), frames=len(world.frames),
        points_per_s=pts / max(world.t, 1e-9),
        floor_hits=int(floor.sum()), floor_hits_ahead=ahead, nearest_floor_hit=near_floor,
        max_tilt_deg=max_tilt, fell=world.fallen(), contact_ticks=world.contacts,
        min_gap=min_gap, final_gap=math.hypot(*np.subtract(world.scene.people[0].state(world.t)[:2],
                                                           (world.poses[-1].x, world.poses[-1].y))),
        you_seen=sum(s[1] for s in seen) / max(len(seen), 1),
        hits={HIT_NAMES[k]: int(v) for k, v in enumerate(np.bincount(labels.ravel(), minlength=len(HIT_NAMES))) if v})


def save(world, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    scans = world.scans
    people = [(t, i, *st) for t, states in world.people_log for i, st in enumerate(states)]
    detections, sight = [], []
    for t, dets, truth in world.frames:
        owner = {tid: i for i, _, _, tid in truth}
        for d in dets:
            detections.append((d.t, d.bearing, np.nan if d.range is None else d.range,
                               d.track_id, d.likeness, owner.get(d.track_id, -1)))
        for i, seen, hidden_by, tid in truth:
            sight.append((t, i, seen, HIDDEN_CODES[hidden_by], tid))
    np.savez_compressed(
        path,
        scan_t0=np.array([s.t0 for s in scans]),
        scan_angles=np.array([s.angles for s in scans]).reshape(-1, POINTS),
        scan_ranges=np.array([s.ranges for s in scans]).reshape(-1, POINTS),
        scan_strength=np.array([s.strength for s in scans]).reshape(-1, POINTS),
        scan_stamps=np.array([s.stamps for s in scans]).reshape(-1, POINTS),
        scan_truth=np.array([lab for lab, _ in world.scan_truth], dtype=np.int8).reshape(-1, POINTS),
        scan_person=np.array([p for _, p in world.scan_truth], dtype=np.int16).reshape(-1, POINTS),
        pose=np.array([(p.t, p.x, p.y, p.heading, p.v, p.omega, p.pitch) for p in world.poses]).reshape(-1, 7),
        telemetry=np.array([[r[c] for c in COLUMNS] for r in world.rows], dtype=float).reshape(-1, len(COLUMNS)),
        telemetry_columns=np.array(COLUMNS),
        people=np.array(people, dtype=float).reshape(-1, 6),
        detections=np.array(detections, dtype=float).reshape(-1, 6),
        sight=np.array(sight, dtype=float).reshape(-1, 5),
        commands=np.array([(t, c.speed_mps, c.turn_dps) for t, c in world.commands]).reshape(-1, 3),
        scene=json.dumps(dict(name=world.scene.name, about=world.scene.about,
                              parts=world.scene.parts, hit_names=HIT_NAMES,
                              hidden_codes=HIDDEN_CODES)),
    )


def load_run(path):
    """A saved run as a dict: the arrays above, plus "scans" (list of Scan),
    "poses" (list of Pose2D) and "scene" (dict)."""
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    out["scene"] = json.loads(str(out["scene"]))
    out["scans"] = [Scan(t0=t0, angles=a, ranges=r, strength=s, stamps=st) for t0, a, r, s, st in
                    zip(out["scan_t0"], out["scan_angles"], out["scan_ranges"],
                        out["scan_strength"], out["scan_stamps"])]
    out["poses"] = [Pose2D(*row) for row in out["pose"]]
    return out


def detections_at(run_log, t0, t1):
    """The logged Detections with t0 <= t < t1."""
    d = run_log["detections"]
    pick = d[(d[:, 0] >= t0) & (d[:, 0] < t1)]
    return [Detection(t=r[0], bearing=r[1], range=None if np.isnan(r[2]) else r[2],
                      range_source=None if np.isnan(r[2]) else "box",
                      track_id=int(r[3]), likeness=r[4]) for r in pick]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="scenes (default: all): " + ", ".join(SCENES))
    parser.add_argument("--log", help="save <scene>.npz in this folder")
    parser.add_argument("--controller", choices=("default", "follow", "still"), default="default")
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    unknown = [n for n in a.names if n not in SCENES]
    if unknown:
        parser.error(f"no scene {', '.join(unknown)}; there are {', '.join(SCENES)}")
    bad = False
    for name in a.names or SCENES:
        scene = SCENES[name]
        controller = {"follow": DirectFollow(), "still": Still()}.get(a.controller)
        s, _ = run(scene, controller=controller, seed=a.seed, log=a.log)
        ok = s["scans"] >= int(s["seconds"] * 10) - 1 and 4000 < s["points_per_s"] <= 4500
        bad |= not ok
        floor = (f"floor hits {s['floor_hits']} ({s['floor_hits_ahead']} ahead), nearest "
                 f"{s['nearest_floor_hit']:.2f} m" if s["floor_hits"] else "no floor hits")
        print(f"{name:13s} {'OK  ' if ok else 'BAD '} {s['scans']} scans, {s['points_per_s']:.0f} pts/s, "
              f"{floor}; tilt max {s['max_tilt_deg']:.1f} deg{', FELL' if s['fell'] else ''}; "
              f"you seen {100 * s['you_seen']:.0f}% of frames; closest {s['min_gap']:.2f} m, "
              f"end {s['final_gap']:.2f} m; touched walls/obstacles {s['contact_ticks'] * 5} ms")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
