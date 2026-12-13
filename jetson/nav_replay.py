"""Replay a top-down recording through a fresh map and the navigator, and
print the command it would have sent at the times given.

The recording comes from follow_person.py --record-world
(logs/topdown_*.jsonl). Use it to check a change to the scan cleanup, the map
or the RMPs against what the robot really saw:

    python3 jetson/nav_replay.py logs/topdown_20261211_223954.jsonl 31597.92 31658.70
    python3 jetson/nav_replay.py LOG TIME... --drop-rear 0.32

--drop-rear R leaves out points within R metres in the rear sector (110 deg
or more off straight ahead). Diagnostic only: those may be real walls.

The recording keeps the cleaned scan as end points in the odometry frame.
Each one is turned back into an angle and a range from the recorded pose,
with the LiDAR on the axle (StackConfig's default lidar_offset). The robot
already ran the tilt filter and deskew. Replay uses the recorded people and
search goals. It recomputes follow goals and plans on the rebuilt map.
It starts from rest each time, before the safety gate.
"""
import argparse
import json
import math

import numpy as np

from stack import Stack, StackConfig
from world import Goal, PersonEstimate, Pose2D, Scan

REAR_FROM_DEG = 110.0      # nearby returns at Follow start, measured 2026-12-11
DT = 0.16                  # s, one control cycle on the robot while driving (measured 2026-12-11)


def pose_of(snap):
    r = snap.get("robot")
    if not r:
        return None
    return Pose2D(t=snap["t"], x=r["x"], y=r["y"], heading=r["heading"])


def scan_from_snapshot(snap, drop_rear=0.0):
    """The snapshot's scan as a world.Scan in the robot frame, or None."""
    pose, pts = pose_of(snap), snap.get("scan")
    if pose is None or not pts:
        return None
    xy = np.asarray(pts, dtype=float).reshape(-1, 2) - (pose.x, pose.y)
    angles = np.arctan2(xy[:, 1], xy[:, 0]) - pose.heading
    angles = (angles + math.pi) % (2 * math.pi) - math.pi
    ranges = np.hypot(xy[:, 0], xy[:, 1])
    keep = ~((np.abs(angles) >= math.radians(REAR_FROM_DEG)) & (ranges <= drop_rear))
    n = int(keep.sum())
    if n == 0:
        return None
    t = snap["t"]
    return Scan(t, angles[keep], ranges[keep], np.full(n, 200.0), np.full(n, t))


def command_at(snap, field, grid=None):
    """What a navigator starting from rest sends for this snapshot's goal:
    a dict, or None when the snapshot isn't following anyone."""
    pose, goal, person = pose_of(snap), snap.get("goal"), snap.get("person")
    if pose is None or not goal or not person or goal["kind"] == "stop":
        return None
    est = PersonEstimate(snap["t"], [person["x"], person["y"], person["vx"], person["vy"]],
                         np.eye(4) * 0.01, seen=person.get("seen", True))
    stack = Stack(StackConfig(use_gate=False))
    stack.estimate, stack.others = est, snap.get("people") or []
    stack._has_box = est.seen   # top-down snapshots only recorded the filter's seen flag
    stack.field, stack.grid = field, grid
    stack.goal = Goal(goal["kind"], goal["x"], goal["y"], goal.get("face"))
    px, py = pose.to_robot((person["x"], person["y"]))
    if goal["kind"] == "follow":
        stack.goal = stack.selector._follow_point(est, pose, snap["t"])
    cmd = stack._navigate(pose, DT)
    gx, gy = pose.to_robot(stack.goal.xy)
    body = point = None
    if field is not None:
        p = stack.nav.p
        body = field.query(pose.x, pose.y)[0] - p.body_radius
        point = field.query(*pose.to_odom((p.L, 0.0)))[0] - p.point_radius
    return {"t": snap["t"], "goal": goal["kind"],
            "person_deg": math.degrees(math.atan2(py, px)), "person_m": math.hypot(px, py),
            "goal_xy": (gx, gy), "speed_mps": cmd.speed_mps, "turn_dps": cmd.turn_dps,
            "body_clear_m": body, "point_clear_m": point}


def replay(snapshots, times, drop_rear=0.0):
    """[result of command_at, ...], one per time, in order: each taken from
    the first snapshot at or after that time, with the map built from the
    scans before it."""
    stack = Stack(StackConfig(condition=5, use_gate=False))
    todo, out = sorted(times), []
    for snap in snapshots:
        while todo and snap["t"] >= todo[0] - 0.02:
            todo.pop(0)
            out.append(command_at(snap, stack.field, stack.grid))
        if not todo:
            break
        scan, pose = scan_from_snapshot(snap, drop_rear), pose_of(snap)
        if scan is not None:
            stack._remember_pose(pose)
            stack.on_scan(scan, pose_at=lambda t, p=pose: p)
    return out


def read(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("log", help="logs/topdown_*.jsonl from follow_person.py --record-world")
    p.add_argument("times", type=float, nargs="+", help="snapshot times (the log's t, seconds)")
    p.add_argument("--drop-rear", type=float, default=0.0,
                   help="leave out points this close (m) in the rear sector")
    a = p.parse_args()
    for t, r in zip(sorted(a.times), replay(read(a.log), a.times, a.drop_rear)):
        if r is None:
            print(f"{t:.2f}: not following")
            continue
        print(f"{t:.2f}: {r['goal']}, person {r['person_deg']:+.0f} deg at {r['person_m']:.2f} m, "
              f"goal ({r['goal_xy'][0]:+.2f}, {r['goal_xy'][1]:+.2f}) m -> "
              f"{r['speed_mps']:.2f} m/s, turn {r['turn_dps']:+.0f} deg/s "
              f"(clear of walls: axle {_m(r['body_clear_m'])}, control point {_m(r['point_clear_m'])})")


def _m(v):
    return "-" if v is None else f"{v:.2f} m"


if __name__ == "__main__":
    main()
