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


WALK_AWAY_SPEED = 0.55   # m/s: more than the robot held at its 0.5 m/s limit (0.48), less than
                         #   it holds at 0.6 (0.58). A slow walk; people stroll at 1.0 to 1.4


def walk_away_scene(speed=WALK_AWAY_SPEED, seconds=30):
    """The target walks straight away down an open hall at a steady pace: can
    the robot keep up? (The robot, 2026-12-13: asking for its limit in 23 to 43%
    of frames, with the person 1.3 to 2.5 m ahead.)"""
    return Scene("walk-away", "the target walks straight away at a steady pace", seconds,
                 [Route([(1.5, 0.0), (1.5 + speed * seconds, 0.0)], speed=speed, start=1)],
                 room(-2, -3, 3 + speed * seconds, 3), range_noise=0.05, bearing_noise=math.radians(1))


def aisle_pass(side=1, stop=False):
    """Dec 14, 14:07. Approximate track in the aisle frame from the last
    camera fixes and the moving returns behind the robot. Beyond 3.3 m
    the path is unknown. Continue around a cabinet to test a short view."""
    path = [(2.9, 0), (2.35, 0), (1.65, 0.22), (1.15, 0.36),
            (0.45, 0.29), (-0.55, 0.05), (-1.95, -0.8), (-2.35, -2.1)]
    if stop:
        path.pop()
    target = Route([(x, side * y) for x, y in path], speed=1.38, start=2)
    others = [stand(4.6, -0.45), stand(-3.4, 1.6),
              Route([(5.2, 2.2), (5.2, -2.2)], speed=0.45, start=1),
              Route([(-3.8, -2.5), (-3.8, 0.9)], speed=0.48)]
    parts = room(-5, -3, 6, 3) + chair(2.5, 1.34) + chair(1.6, -1.3)
    parts += [sw.wall(0.4, y, 4, y, height=0.9, thickness=0.55) for y in (-2, 2)]
    parts += [sw.wall(-1.25, -side * 1.02, -1.25, -side * 2.2, thickness=0.38),
              pillar(-0.6, side * 1.4, radius=0.19, height=0.95)]
    name = ("stop-" if stop else "aisle-") + ("left" if side > 0 else "right")
    return Scene(name, "pass the robot in a busy aisle", 14, [target, *others], parts)


def clutter_pass(side=1, stop=False):
    """The aisle pass with shin-sized obstacles on both sides of the walk.
    The paired posts and thick chair legs sit in the LD19 scan plane."""
    scene = aisle_pass(side, stop)
    parts = chair(2.08, side * 0.88, leg=0.05) + chair(-1.85, side * 0.62, leg=0.05)
    for x, y, dx, dy in [(0.60, 0.71, 0.14, 0), (-0.35, 0.49, 0.10, 0.10),
                         (0.93, -0.58, 0.16, 0), (-1.50, 0.03, 0, 0.14)]:
        for sign in (-1, 1):
            parts.append(pillar(x + sign * dx, side * (y + sign * dy), radius=0.06, height=0.55))
    return replace(scene, name="clutter-" + scene.name, parts=scene.parts + parts)


def pass_variants(side):
    """Change what happens just as the target leaves the camera in the aisle."""
    scene = aisle_pass(side, stop=True)
    target, *others = scene.people
    suffix = "-left" if side > 0 else "-right"
    approach = target.points[:5] + [(0.1, side * 0.26)]
    for name, path in (("halt", approach), ("reverse", approach + approach[-2::-1])):
        route = Route(path, speed=target.speed, start=target.start)
        yield replace(scene, name=name + suffix, about=name + " beside the robot",
                      people=[route, *others])
    # Cross just after the target goes by. A different walker can still be
    # moving near the last fix when the camera turns back toward the aisle.
    crossing = Route([(-0.55, -1.4 * side), (-0.55, 0.94 * side)], speed=0.9, start=3.65)
    yield replace(scene, name="pass-cross" + suffix, about="a bystander crosses behind the target",
                  people=[target, crossing, *others[1:]])


def can_scene(side=-1, can_height=0.45, near=False):
    """Robot, 2026-12-14: a trash can 0.3 m across set 0.5 m in front of the
    robot, on the line to the target 1.6 m away. It hides their legs from the
    LiDAR and their lower body from the camera. They then walk off forward
    and to one side."""
    start = 1.15 if near else 1.6               # near: their feet at the picture's bottom edge
    path = [(start, 0.0), (2.8, side * 1.2), (5.5, side * 1.5)]
    parts = room(-2, -3.5, 8, 3.5) + [pillar(0.5 if near else 0.55, 0.0, radius=0.15, height=can_height)]
    return Scene("trash-can-near" if near else "trash-can", "a trash can between the robot and the target", 20,
                 [Route(path, speed=0.8, start=4)], parts)


def turn_scene():
    """Reconstruction of the Dec 13 U-turn. The camera loses the target
    behind shelving while the scanner can still see underneath it."""
    parts = (room(-2, -4.5, 7, 3.5) + chair(3.9, 1.6) + chair(4.7, -3.45)
             + [sw.wall(0.3, -1, 2.7, -1, thickness=0.35),
                ("slab", 3.45, -1, 0.67, 0.18, 0.58, 1.6),  # 0.44 m above the floor
                pillar(4.0, -1, 0.11), pillar(3.4, -1, 0.06)])
    people = [Route([(1.6, 0), (4.9, 0), (4.9, -2), (3.35, -2)], speed=0.85, start=1),
              stand(2.2, 1.7), stand(5.8, -2.95), stand(1, -3.3),
              Route([(5.9, 2.5), (2, 2.5)], speed=0.42, start=2)]
    return Scene("u-turn", "walk round the end of a bench and back behind it", 22,
                 people, parts, range_noise=0.05, bearing_noise=math.radians(1))


def drive(scene, seed, ctrl, delay=DELAY, world=None):
    """Delayed detections with simulated IDs. Use run_app for real vision."""
    if world is None:
        world = sw.SimWorld(scene, seed=seed)
    dt = 1 / sw.CAMERA_FPS
    detours = 0

    def pose_at(t):
        return world.poses[max(0, round(t / 0.005) - 1)]

    last_scan = None
    due = delay
    world.advance(max(1, math.ceil(delay / 0.005 - 1e-6)) * 0.005)
    while world.t < scene.seconds - 1e-6 and not world.fallen():
        pose = world.poses[-1]
        taken, boxes, _ = next(f for f in reversed(world.frames) if f[0] <= world.t - delay + 1e-6)
        turned = pose.heading - pose_at(taken).heading
        detections = [replace(d, bearing=d.bearing - turned) for d in boxes]
        # At 15 Hz the first frame precedes the 10 Hz scanner's first turn.
        if world.scans and world.scans[-1] is not last_scan:
            last_scan = world.scans[-1]
            ctrl.stack.on_scan(last_scan, pose_at=pose_at)
        cmd = ctrl.step(world.t, pose, None, detections, dt)
        world.drive(cmd)
        if ctrl.stack.goal is not None and ctrl.stack.goal.kind == "follow" and "goal" in ctrl.stack.nav.last:
            detours += 1
        # Deliver each picture on the first 5 ms tick after its full delay.
        due += dt
        tick = math.ceil(min(due, scene.seconds) / 0.005 - 1e-6)
        world.advance((tick - len(world.poses)) * 0.005)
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
