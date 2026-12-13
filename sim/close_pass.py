"""Paired MuJoCo checks for PR 30's close loss and a stationary search experiment."""
import argparse
import csv
import math
import multiprocessing
import sys
from dataclasses import replace

import crowd
import sim_world as sw
from stack import make_controller

CASES = ("pass-right", "pass-left", "door", "fast-right", "fast-left", "jump", "door-hidden")


def scene_for(name):
    side = 1 if name.endswith("left") else -1
    scene = crowd.pass_scene(side)
    route = scene.people[0]
    parts = scene.parts
    people = []
    seconds = scene.seconds
    drops = ()
    if name.startswith("door"):
        # Reconstruction. Only the two stop-behind paths are in PR 30.
        parts = sw.room(-5, -3, 4, 3) + [sw.wall(-1.8, -3, -1.8, -1.1),
                                       sw.wall(-1.8, 0, -1.8, 3)]
        speed = 1.0 if name == "door" else 1.7
        route = sw.Route(route.points[:3] + [(-2.4, -0.55), (-2.7, -2.0)], speed, start=2)
        seconds = 35
    elif name.startswith("fast") or name == "jump":
        parts = parts + sw.chair(1.9, 1.25) + sw.chair(-1.7, -1.7) + [sw.pillar(-1.8, 1.6)]
        people = [sw.stand(2.6, -1), sw.stand(-2.8, 1.15),
                  sw.Route([(1.5, -2.4), (-2.9, -2.4)], speed=0.6, start=1),
                  sw.Route([(-0.9, 2.1), (2.5, 2.1)], speed=0.5)]
        route = sw.Route(route.points, 2.5, start=2)
        if name == "jump":
            route = sw.Route([(1.2, 0), (-2.4, 0)], 3, start=2)
            drops = ((2.08, 2.72),)
    return replace(scene, name=name, seconds=seconds, people=[route, *people], parts=parts,
                   dropouts=drops, range_noise=0.05, bearing_noise=math.radians(1))


class JumpWorld(sw.SimWorld):
    """Lift the target's ray geometry on a 0.7 s arc. People are non-solid."""
    def _place_people(self, t):
        super()._place_people(t)
        elapsed = t - 2.05
        if 0 < elapsed < 0.7:
            for part in ("left", "right", "torso"):
                self.data.mocap_pos[self.mocap[0, part], 2] += 4.905 * elapsed * (0.7 - elapsed)


def trial(job):
    name, seed, policy, fps, delay = job
    sw.CAMERA_FPS = fps
    scene = scene_for(name)
    world = (JumpWorld if name == "jump" else sw.SimWorld)(scene, seed=seed)
    ctrl = make_controller(5)
    if policy != "ty":
        from pass_search import PassStack
        ctrl.stack = PassStack(ctrl.stack.cfg, lidar_hints=policy != "camera",
                               allow_frontier=policy == "frontier")
    s = ctrl.stack
    history = []
    step = ctrl.step

    def observe(t, pose, scan, detections, dt):
        cmd = step(t, pose, scan, detections, dt)
        history.append((t, s._has_box, s.selector.mode, cmd.speed_mps, pose.x, pose.y, getattr(s, "cue", None)))
        return cmd

    ctrl.step = observe
    crowd.drive(scene, seed, ctrl, delay, world)
    # Ignore isolated detector misses. Score the first sustained loss during the pass.
    n = math.ceil(0.3 * fps)
    start = next((i for i, row in enumerate(history) if 2 <= row[0] < 4
                  and not any(r[1] for r in history[i:i+n])), None)
    if start is None:
        raise ValueError(f"No sustained loss in {name} seed {seed}")
    lost = history[start]
    found = next((i for i in range(start, len(history))
                  if history[i][1] and history[i][2] == "follow"), None)
    search = history[start:found]
    end = world.poses[-1]
    return dict(scene=name, seed=seed, policy=policy, fps=fps, delay=delay,
                recovery_s=round(history[found][0] - lost[0], 3) if found else None,
                cue=next((r[6] for r in search if r[6]), None),
                travel_m=round(max(math.hypot(r[4] - lost[4], r[5] - lost[5]) for r in search), 3),
                peak_mps=round(max(abs(r[3]) for r in search), 3),
                end_gap=round(math.dist((end.x, end.y), scene.people[0].state(world.t)[:2]), 3),
                end_follow=int(s.selector.mode == "follow" and s.estimate.seen),
                contact_ticks=world.contacts, fell=int(world.fallen()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--policy", nargs="+", choices=["ty", "camera", "stationary", "frontier"],
                        default=["ty", "stationary"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--render", action="store_true", help="use the actual vision models on the four walking passes")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--delay", type=float, default=0.08)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.render:
        import run_app
        sw.CAMERA_FPS, run_app.LATENCY = args.fps, args.delay
        osnet = run_app.OSNet(device="cpu")
        out = run_app.OUT
        for p in args.policy:
            if p not in ("ty", "stationary"):
                parser.error("render supports ty and stationary")
            run_app.OUT = out / p
            run_app.OUT.mkdir(parents=True, exist_ok=True)
            for name in args.cases:
                if name.startswith(("pass-", "fast-")):
                    run_app.EXTRA[name] = scene_for(name)
                    result = run_app.run(name, osnet=osnet, pass_search=p == "stationary")
                    print(p, run_app.line(result), flush=True)
        return
    jobs = [(case, seed, p, args.fps, args.delay)
            for case in args.cases for seed in range(args.seeds) for p in args.policy]
    with multiprocessing.Pool(args.jobs) as pool:
        for i, row in enumerate(pool.imap(trial, jobs)):
            if i == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
