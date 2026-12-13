"""Compare RMP settings on delayed MuJoCo detours. No hardware or model files."""
import argparse
import csv
import itertools
import math
import multiprocessing
import random
import statistics
import sys
from dataclasses import replace

import numpy as np

import crowd
import evaluate
import sim_world as sw
from stack import make_controller

# Fix goal_weight at 1. Only the relative weights affect the blend.
KEYS = ("obs_weight", "ped_weight", "detour_face_weight", "damp_weight")
BASE = (4, 3, 0.5, 0.02)
WEIGHTS = [BASE] + [w for w in itertools.product(
    (2, 4, 8), (1.5, 3, 6), (0.125, 0.5, 1.25, 3), (0.02, 0.15)) if w != BASE]
WEIGHTS.extend(itertools.product((2, 4), (3,), (0.0625, 0.125, 0.25, 0.375), (0.3, 0.6)))
WEIGHTS.extend(itertools.product((2, 4), (3,), (0.25, 0.375), (0.02, 0.075, 0.15)))
WEIGHTS.extend([(2, 3, 0.5, 0.075), (4, 3, 0.5, 0.075)])
TRAIN = (1, 3, 4, 9, 14, 15, 16, 18)


def case(seed):
    """The same layout, noise and timing for every candidate at this seed."""
    rng = random.Random(seed)
    scene = next(s for s in crowd.scenes() if s.name == "crowd-block")
    people, parts = list(scene.people), scene.parts[:-1]
    x = rng.uniform(1.25, 1.65)
    side = rng.choice((-1, 1))
    y = side * rng.uniform(0.06, 0.18)
    kind = ("post", "chair", "barrier", "pedestrian")[seed % 4]
    if kind == "post":
        parts.append(sw.pillar(x, y, radius=0.20, height=0.5))
    elif kind == "chair":
        parts.extend(sw.chair(x, y))
    elif kind == "barrier":
        parts.append(sw.wall(x, y - 0.32, x, y + 0.32, height=0.5))
    else:
        people.append(sw.stand(x, side * rng.uniform(0.25, 0.35)))
    people[0] = sw.Route([(3.2, 0), (5.2, rng.uniform(-0.4, 0.4))], speed=0.35, start=3)
    return replace(scene, name=kind, seconds=14, people=people, parts=parts,
                   range_noise=rng.uniform(0.03, 0.08), bearing_noise=math.radians(rng.uniform(0.5, 2)))


def trial(job):
    index, seed, step_ms = job
    scene = case(seed)
    ctrl = make_controller(5)
    weights = dict(zip(KEYS, WEIGHTS[index]))
    ctrl.stack.detour_params = replace(ctrl.stack.nav.p, **weights)
    sw.CAMERA_FPS = 1000 / step_ms
    delay = (0.16, 0.20, 0.24, 0.28)[(seed + seed // 4) % 4]
    world, detours = crowd.drive(scene, seed, ctrl, delay)
    xy = np.array([(p.x, p.y) for p in world.poses])
    people = np.array([people for _, people in world.people_log])[:, :, :2]
    gaps = np.linalg.norm(xy[:, None] - people, axis=2)
    clearance = evaluate.clearance(scene.parts, xy)
    turns = np.array([c.turn_dps for _, c in world.commands])
    strong = turns[abs(turns) >= 20]
    hidden = sum(not truth[0][1] for _, _, truth in world.frames) / len(world.frames)
    return dict(index=index, seed=seed, case=scene.name, step_ms=step_ms, delay=delay, **weights,
                detours=detours, touch=world.contacts, fell=int(world.fallen()),
                clearance=clearance, other=gaps[:, 1:].min(), hidden=hidden,
                end_gap=gaps[-1, 0], gap_error=np.mean(abs(gaps[:, 0] - ctrl.stack.selector.FOLLOW_DISTANCE)),
                pass_s=next((p.t for p in world.poses if p.x >= 2.2), scene.seconds),
                reversals=np.sum(strong[1:] * strong[:-1] < 0),
                yaw=sum(abs(math.degrees(p.omega)) * 0.005 for p in world.poses),
                accel=np.sqrt(np.mean(np.diff(turns, prepend=0)**2)) * sw.CAMERA_FPS)


def rank(rows):
    """Minimize close passes and failures first, then the mean tracking cost."""
    def cost(r):
        return (r["gap_error"] + r["pass_s"] / 7 + r["reversals"] / 4
                + r["accel"] / 100 + r["yaw"] / 100 + 5 * r["hidden"]
                + 10 * max(0, 0.22 - r["clearance"]) + 10 * max(0, 0.57 - r["other"]))

    hazards = sum(bool(r["touch"] or r["fell"] or r["clearance"] < 0.12 or r["other"] < 0.50)
                  for r in rows)
    misses = sum(r["end_gap"] > 2.5 for r in rows)
    return hazards, misses, statistics.mean(map(cost, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--indices", type=int, nargs="+", default=range(len(WEIGHTS)))
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN)
    parser.add_argument("--step-ms", type=int, default=round(1000 / crowd.FPS),
                        help="camera and control interval in 5 ms ticks, expressed in ms")
    args = parser.parse_args()
    if args.step_ms <= 0 or args.step_ms % 5:
        parser.error("--step-ms must be a positive multiple of 5")
    trials = {i: [] for i in args.indices}
    with multiprocessing.Pool(args.jobs) as pool:
        writer = None
        for row in pool.imap(trial, itertools.product(args.indices, args.seeds, [args.step_ms])):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            trials[row["index"]].append(row)
            sys.stdout.flush()
    print("index  hazards  misses   cost ", *KEYS, file=sys.stderr)
    for (hazards, misses, cost), i in sorted((rank(rows), i) for i, rows in trials.items()):
        print(f"{i:5}  {hazards:7}  {misses:6}  {cost:5.3f} ", *WEIGHTS[i], file=sys.stderr)


if __name__ == "__main__":
    main()
