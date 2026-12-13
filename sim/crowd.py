"""Crowded follow checks. Person zero is the clicked target."""
import csv
import math
import sys
from dataclasses import replace

import sim_world as sw
from sim_world import Route, Scene, chair, pillar, room, stand
from stack import make_controller


FPS = 6.25
DELAY = 0.20


def scenes():
    furniture = (chair(2.0, 1.15) + chair(4.35, -1.45)
                 + [pillar(3.55, 1.1), pillar(5.6, -1.0)])
    room_parts = room(-2, -3, 8, 3) + furniture
    others = [Route([(5.1, -2.3), (5.1, 2.3)], speed=0.6, start=1),
              Route([(6.6, 2.3), (1.6, 2.3)], speed=0.4),
              stand(3, -1.35), stand(6.9, 0.4)]
    return [
        Scene("crowd-wall", "start by a rear wall with the target on the right", 12,
              [Route([(1.73, -0.53), (5.4, 0.1)], speed=0.4, start=2), *others],
              room(-0.19, -3, 8, 3) + furniture),
        Scene("crowd-near", "hold a close target until they walk away", 10,
              [Route([(0.65, -0.2), (4, 0)], speed=0.42, start=3), *others],
              room_parts),
        Scene("crowd-cross", "a lookalike cuts between the robot and the target", 14,
              [Route([(2, 0), (6.5, 0)], speed=0.4, start=1),
               Route([(2.55, -2.3), (2.55, 2.3)], speed=0.76, start=2), *others],
              room_parts, looks=("Male_Adult_01", "Male_Adult_01")),
        Scene("crowd-block", "a low post blocks the drive but leaves the target visible", 15,
              [Route([(3.2, 0), (5.6, 0)], speed=0.35, start=3), *others],
              room_parts + [pillar(1.4, 0.10, radius=0.20, height=0.50)]),
    ]


PASS_SPEED = 1.0    # m/s: 0.35 m off, that is 160 deg/s past a robot that turns at 60


def pass_scene(side=-1):
    """The target walks briskly past the robot's side (-1 right, +1 left),
    0.35 m off, and stops behind it: the robot's close loss of 2026-12-13."""
    path = [(1.0, 0.1 * side), (0.2, 0.35 * side), (-1.6, 0.6 * side), (-2.4, 0.2 * side)]
    return Scene("pass-right" if side < 0 else "pass-left",
                 "the target walks close past its side and stops behind it", 14,
                 [Route(path, speed=PASS_SPEED, start=2)], room(-4, -3, 4, 3))


def drive(scene, seed, ctrl, delay=DELAY):
    """Delayed detections with simulated IDs. Use run_app for real vision."""
    world = sw.SimWorld(scene, seed=seed)
    dt = 1 / sw.CAMERA_FPS
    detours = 0

    def pose_at(t):
        return world.poses[max(0, round(t / 0.005) - 1)]

    world.advance(delay)
    while world.t < scene.seconds - 1e-6 and not world.fallen():
        pose = world.poses[-1]
        taken, boxes, _ = next(f for f in reversed(world.frames) if f[0] <= world.t - delay + 1e-6)
        turned = pose.heading - pose_at(taken).heading
        detections = [replace(d, bearing=d.bearing - turned) for d in boxes]
        ctrl.stack.on_scan(world.scans[-1], pose_at=pose_at)
        cmd = ctrl.step(world.t, pose, None, detections, dt)
        world.drive(cmd)
        if ctrl.stack.goal is not None and ctrl.stack.goal.kind == "follow" and "goal" in ctrl.stack.nav.last:
            detours += 1
        world.advance(min(dt, round(scene.seconds - world.t, 4)))
    return world, detours


def trial(scene, seed):
    world, _ = drive(scene, seed, make_controller(5))
    turns = [cmd.turn_dps for _, cmd in world.commands]
    speeds = [cmd.speed_mps for t, cmd in world.commands if 2 <= t < 6]
    strong = [x for x in turns if abs(x) >= 20]
    closest = min(math.dist((p.x, p.y), person[:2])
                  for p, (_, people) in zip(world.poses, world.people_log) for person in people[1:])
    end = world.poses[-1]
    return dict(case=scene.name, seed=seed, first_turn=turns[0],
                end_gap=math.dist((end.x, end.y), scene.people[0].state(world.t)[:2]),
                peak_deg=max(abs(math.degrees(p.heading)) for p in world.poses),
                reversals=sum(a * b < 0 for a, b in zip(strong, strong[1:])),
                touch_ticks=world.contacts, closest_other=closest, falls=int(world.fallen()),
                max_forward_2_to_6=max(speeds, default=0))


if __name__ == "__main__":
    sw.CAMERA_FPS = FPS
    cases = scenes()
    near = next(s for s in cases if s.name == "crowd-near")
    cases.append(replace(near, name="crowd-loss", seconds=6, dropouts=((1.5, 7),)))
    writer = None
    for case in cases:
        for seed in range(10):
            result = trial(replace(case, range_noise=0.05, bearing_noise=math.radians(1)), seed)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=result)
                writer.writeheader()
            writer.writerow(result)
