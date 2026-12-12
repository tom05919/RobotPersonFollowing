#!/usr/bin/env python3
"""The sim ablation table: every scenario x condition, 10 trials each, scored
from the sim's truth (W13 of the beacon-free plan).

    python3 sim/evaluate.py                         the whole table (all CPUs)
    python3 sim/evaluate.py --trials 3 --scenes blind-corner chair
    python3 sim/evaluate.py --conditions 1 1+beacon
    python3 sim/evaluate.py --out logs/eval.json    ... and save every trial

Conditions (the plan's Evaluation section):
  1         direct following, today's app (W2's DirectFollow on FollowController)
  2..6      the new stack: jetson/stack.py make_controller(n) from W12
            (2 predictive, 3 + obstacle-aware navigation, 4 + simple search,
            5 + frontier search, 6 + keep-in-view). Skipped, with a note, until
            stack.py exists.
  N+beacon  condition N, plus the simulated beacon (sim/sim_beacon.py): a noisy
            direction to the person through walls at 10 Hz. "5+beacon" vs "5"
            is what the beacon is worth. "1+beacon" turns to the beacon while
            the camera has lost you, with no map: the beacon alone.

A controller is anything with step(t, pose, scan, detections, dt) -> Command
(sim/run_scenes.py's interface). Optional extras the harness uses:
  estimate() -> (x, y) in odom of the person it is following, or None
  beacon(reading)   a sim_beacon.BeaconReading, in "+beacon" conditions only

Metrics, per trial, from truth:
  success     still on the right person at the end: its estimate (or, without
              estimate(), the camera's view) is on person 0, within END_GAP
  id-sw       identity switches: the estimate moves from one person to another
  lost        times person 0 went out of the camera's sight for LOSS_S or more
  found       of those, how many were seen again, and the median time it took
  gap-err     mean |distance - 0.5 m| while person 0 is in sight
  clear       closest approach of the robot's edge to a wall or obstacle
  touch       seconds the robot was touching a wall or obstacle
  loop        controller step time, 95th percentile (this machine, not the Jetson)
Jetson CPU/GPU load and fps are robot-only and are not in the sim table.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jetson"))
from follow import FollowController, Target       # noqa: E402
from run_scenes import CONTROL_DT, DirectFollow, run  # noqa: E402
from sim_beacon import SimBeacon                   # noqa: E402
from eval_scenes import EXTRA_SCENES               # noqa: E402
from sim_world import SCENES as SIM_SCENES          # noqa: E402
from world import Command                          # noqa: E402

SCENES = {**SIM_SCENES, **EXTRA_SCENES}
# The plan's scenarios (the scripted braking scene isn't one), then the ones
# where the person is really gone (eval_scenes.py), which measure search.
SCENARIOS = ["hallway", "pillar", "crossing", "blind-corner", "t-junction", "chair", "bystander",
             "side-room", "two-doors", "through-room", "branch-room"]
DEFAULT_CONDITIONS = ["1", "1+beacon", "2", "3", "4", "5", "5+beacon"]
TRIALS = 10

ROBOT_HALF_WIDTH = 0.10   # m, axle centre to the wheel's outside edge. MEASURE on the robot
ID_RADIUS = 0.8           # m, an estimate this close to a person is "on" them
END_GAP = 2.5             # m, success needs the robot this close to person 0 at the end
END_WINDOW = 1.0          # s, the "end" for success
LOSS_S = 1.0              # s out of sight that counts as losing them
SET_GAP = FollowController.FOLLOW_DISTANCE     # condition 1 (direct following)


def set_gap(inner):
    """The gap a trial's controller keeps: the direct controller's (condition 1)
    or the stack's goal distance (everything else, run_app's stack too)."""
    from goals import GoalSelector
    stack = getattr(inner, "stack", inner)              # SimController wraps a Stack
    condition = getattr(getattr(stack, "cfg", None), "condition", None)
    return SET_GAP if condition == 1 else GoalSelector.FOLLOW_DISTANCE


# ---- Controllers ------------------------------------------------------------

class Direct(DirectFollow):
    """Condition 1 (W2's DirectFollow), plus estimate(): where its last detection
    put the person, for up to a second."""

    HOLD = 1.0

    def __init__(self):
        super().__init__()
        self._est = None

    def step(self, t, pose, scan, detections, dt):
        """DirectFollow.step, with a hook for what to steer at when it has no one."""
        if detections is not None:
            mine = [d for d in detections if d.track_id == self.track]
            if not mine:
                alike = [d for d in detections if d.likeness >= self.LOCK_LIKENESS]
                mine = sorted(alike, key=lambda d: -d.likeness)[:1]
            if mine and mine[0].range is not None:
                d = mine[0]
                self.track = d.track_id
                self.target = Target(math.degrees(d.bearing), d.range)
                self._est = (t, pose.to_odom((d.range * math.cos(d.bearing),
                                              d.range * math.sin(d.bearing))))
            else:
                self.target = None
            step_dt = t - self.last_t if self.last_t is not None else dt
            self.last_t = t
            self.cmd = self.ctrl.update(self.target or self.fallback(t), step_dt)
        return Command(*getattr(self, "cmd", (0.0, 0.0)))

    def fallback(self, t):
        """What to steer at while the camera has no one (None: stop)."""
        return None

    def estimate(self):
        if self._est is None or self.last_t is None or self.last_t - self._est[0] > self.HOLD:
            return None
        return self._est[1]


class DirectBeacon(Direct):
    """Condition 1 with the beacon: while the camera has nothing, turn toward the
    beacon's (smoothed) direction and drive on as if they were BEACON_GAP off.
    No map, so it will steer into a wall that hides them."""

    BEACON_GAP = 1.5     # m, the pretend distance it follows the beacon at
    FRESH = 0.5          # s, a reading older than this is ignored
    SMOOTH = 0.3         # weight of a new reading

    def __init__(self):
        super().__init__()
        self._beacon = None          # (t, smoothed bearing, rad)

    def beacon(self, reading):
        if self._beacon is None or reading.t - self._beacon[0] > self.FRESH:
            b = reading.bearing
        else:
            prev = self._beacon[1]
            b = prev + self.SMOOTH * math.atan2(math.sin(reading.bearing - prev),
                                                math.cos(reading.bearing - prev))
        self._beacon = (reading.t, b)

    def fallback(self, t):
        if self._beacon is None or t - self._beacon[0] > self.FRESH:
            return None
        return Target(math.degrees(self._beacon[1]), self.BEACON_GAP)


def stack_factory():
    """W12's jetson/stack.py make_controller, or None (with why) if it isn't there."""
    try:
        import stack                                  # noqa: PLC0415
        return stack.make_controller, None
    except Exception as e:                            # noqa: BLE001
        return None, f"jetson/stack.py not available ({type(e).__name__}: {e})"


def split_condition(name):
    """'5+beacon' -> (5, True)."""
    base, _, extra = name.partition("+")
    if extra not in ("", "beacon") or not base.isdigit():
        raise ValueError(f"unknown condition {name!r}")
    return int(base), extra == "beacon"


def make_controller(condition):
    n, beacon = split_condition(condition)
    if n == 1:
        return DirectBeacon() if beacon else Direct()
    factory, why = stack_factory()
    if factory is None:
        raise RuntimeError(why)
    return factory(n)


def available(conditions):
    """{condition: None if it can run, else why not}."""
    out = {}
    for c in conditions:
        n, _ = split_condition(c)
        out[c] = None if n == 1 else stack_factory()[1]
    return out


class Probe:
    """Wraps a controller for one trial: times each step, feeds it the beacon,
    and records what it thinks it is following."""

    def __init__(self, controller, scene, beacon=None):
        self.inner, self.scene, self.sim_beacon = controller, scene, beacon
        self.step_s = []
        self.estimates = []          # (t, x, y) or (t, nan, nan)
        self.beacon_readings = 0

    def step(self, t, pose, scan, detections, dt):
        if self.sim_beacon is not None and hasattr(self.inner, "beacon"):
            x, y, _, _ = self.scene.people[0].state(t)
            reading = self.sim_beacon.poll(t, pose, (x, y))
            if reading is not None:
                self.inner.beacon(reading)
                self.beacon_readings += 1
        t0 = time.perf_counter()
        cmd = self.inner.step(t, pose, scan, detections, dt)
        self.step_s.append(time.perf_counter() - t0)
        est = self.inner.estimate() if hasattr(self.inner, "estimate") else None
        self.estimates.append((t, *(est if est is not None else (math.nan, math.nan))))
        return cmd


# ---- Metrics (pure functions of logged arrays, so they are unit-tested) -------

def part_distance(part, xy):
    """Distance (m) from points xy (N x 2) to one scene part's footprint (0 inside)."""
    xy = np.atleast_2d(np.asarray(xy, dtype=float))
    kind = part[0]
    if kind == "cylinder":
        _, cx, cy, r, _ = part
        return np.maximum(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r, 0.0)
    if kind == "box":
        _, cx, cy, hx, hy, yaw, _ = part
    elif kind == "slab":
        _, cx, cy, hx, hy, _, _ = part
        yaw = 0.0
    else:
        raise ValueError(kind)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ox, oy = np.maximum(np.abs(lx) - hx, 0.0), np.maximum(np.abs(ly) - hy, 0.0)
    return np.hypot(ox, oy)


def clearance(parts, xy):
    """Closest approach of the robot's edge to any part over the path xy (m; < 0 is overlap)."""
    if not parts or len(xy) == 0:
        return math.inf
    return float(min(part_distance(p, xy).min() for p in parts)) - ROBOT_HALF_WIDTH


def losses(times, seen, min_gap=LOSS_S):
    """Times out of sight: [(t_lost, t_found or None)] for each gap of min_gap s
    or more after person 0 was first seen. times/seen: per camera frame."""
    out, lost_at, ever = [], None, False
    for t, s in zip(times, seen):
        if s:
            if lost_at is not None and t - lost_at >= min_gap:
                out.append((lost_at, t))
            lost_at, ever = None, True
        elif ever and lost_at is None:
            lost_at = t
    if lost_at is not None and times is not None and len(times) and times[-1] - lost_at >= min_gap:
        out.append((lost_at, None))
    return out


def identity_labels(est_xy, people_xy, radius=ID_RADIUS):
    """Which person each estimate is on: index, -1 for nobody, -2 for no estimate.
    est_xy: N x 2 (nan = none); people_xy: N x P x 2."""
    est_xy = np.asarray(est_xy, dtype=float)
    d = np.hypot(people_xy[:, :, 0] - est_xy[:, None, 0], people_xy[:, :, 1] - est_xy[:, None, 1])
    nearest = np.argmin(np.where(np.isnan(d), np.inf, d), axis=1)
    close = np.take_along_axis(d, nearest[:, None], axis=1)[:, 0] <= radius
    labels = np.where(close, nearest, -1)
    return np.where(np.isnan(est_xy[:, 0]), -2, labels)


def identity_switches(labels):
    """How many times the estimate moved from one person onto another."""
    on = [int(x) for x in labels if x >= 0]
    return sum(1 for a, b in zip(on, on[1:]) if a != b)


def score(scene, world, probe):
    """One trial's metrics (a dict of plain numbers)."""
    poses = np.array([(p.t, p.x, p.y) for p in world.poses])
    frames_t = np.array([f[0] for f in world.frames])
    seen0 = np.array([any(i == 0 and s for i, s, _, _ in f[2]) for f in world.frames])

    def people_at(ts):
        return np.array([[r.state(t)[:2] for r in scene.people] for t in ts])

    # identity, from the controller's estimate, or from the camera's truth without one
    est = np.array(probe.estimates).reshape(-1, 3)
    has_estimate = bool(np.isfinite(est[:, 1]).any()) or hasattr(probe.inner, "estimate")
    end_t = world.t
    if has_estimate and len(est):
        labels = identity_labels(est[:, 1:], people_at(est[:, 0]))
        tail = labels[est[:, 0] >= end_t - END_WINDOW]
        on_right = len(tail) > 0 and np.mean(tail == 0) >= 0.5
        switches = identity_switches(labels)
        wrong_s = float(np.sum(labels >= 1) * CONTROL_DT)
    else:
        tail = seen0[frames_t >= end_t - END_WINDOW]
        on_right = len(tail) > 0 and tail.mean() >= 0.5
        switches, wrong_s = 0, 0.0
    robot_end = poses[-1, 1:]
    p0_end = np.array(scene.people[0].state(end_t)[:2])
    end_gap = float(np.hypot(*(p0_end - robot_end)))
    success = bool(on_right and end_gap <= END_GAP and not world.fallen())

    # lost and found again
    lost = losses(frames_t, seen0)
    found = [b - a for a, b in lost if b is not None]

    # following distance while in sight
    idx = np.clip(np.searchsorted(poses[:, 0], frames_t[seen0]), 0, len(poses) - 1)
    gaps = np.hypot(*(people_at(frames_t[seen0])[:, 0, :] - poses[idx, 1:]).T) if seen0.any() else []
    gap_err = float(np.mean(np.abs(np.asarray(gaps) - set_gap(probe.inner)))) if len(gaps) else math.nan

    step_ms = np.array(probe.step_s) * 1e3
    return dict(
        success=success, end_gap=end_gap, fell=bool(world.fallen()),
        id_switches=switches, wrong_person_s=wrong_s, estimate=has_estimate,
        lost=len(lost), found=len(found), refind_s=found,
        gap_err=gap_err, clearance=clearance(scene.parts, poses[::10, 1:]),
        touch_s=world.contacts * 0.005,
        loop_ms_mean=float(step_ms.mean()) if len(step_ms) else math.nan,
        loop_ms_p95=float(np.percentile(step_ms, 95)) if len(step_ms) else math.nan,
        beacon_readings=probe.beacon_readings, seconds=world.t)


# ---- Runner ---------------------------------------------------------------------

def trial(job):
    """Run one (scene, condition, seed). Top level so worker processes can run it."""
    scene_name, condition, seed = job
    scene = SCENES[scene_name]
    _, beacon = split_condition(condition)
    probe = Probe(make_controller(condition), scene, SimBeacon(seed=seed) if beacon else None)
    t0 = time.perf_counter()
    _, world = run(scene, controller=probe, seed=seed)
    out = score(scene, world, probe)
    out.update(scene=scene_name, condition=condition, seed=seed, wall_s=time.perf_counter() - t0)
    return out


def run_all(scenes, conditions, trials, jobs=None, progress=None):
    work = [(s, c, k) for s in scenes for c in conditions for k in range(trials)]
    jobs = jobs or os.cpu_count() or 1
    results = []
    if jobs == 1:
        for w in work:
            results.append(trial(w))
            progress and progress(len(results), len(work))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for r in pool.map(trial, work, chunksize=1):
                results.append(r)
                progress and progress(len(results), len(work))
    return results


def _fmt(v, spec, none="-"):
    return none if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, spec)


def aggregate(rows):
    n = len(rows)
    found = [s for r in rows for s in r["refind_s"]]
    lost = sum(r["lost"] for r in rows)
    return dict(
        n=n, success=sum(r["success"] for r in rows),
        id_switches=sum(r["id_switches"] for r in rows) / n,
        lost=lost / n, found=sum(r["found"] for r in rows), lost_total=lost,
        refind_s=statistics.median(found) if found else math.nan,
        gap_err=float(np.nanmean([r["gap_err"] for r in rows])) if any(
            math.isfinite(r["gap_err"]) for r in rows) else math.nan,
        clearance=min(r["clearance"] for r in rows),
        touch_s=sum(r["touch_s"] for r in rows) / n,
        loop_ms_p95=max(r["loop_ms_p95"] for r in rows),
        fell=sum(r["fell"] for r in rows))


HEADER = (f"{'scene':13s} {'condition':10s} {'success':>8s} {'id-sw':>6s} {'lost':>5s} "
          f"{'found':>7s} {'refind':>7s} {'gap-err':>8s} {'clear':>7s} {'touch':>6s} {'loop':>7s}")
UNITS = (f"{'':13s} {'':10s} {'':>8s} {'/trial':>6s} {'/trial':>5s} "
         f"{'':>7s} {'s, med':>7s} {'m':>8s} {'cm, min':>7s} {'s':>6s} {'ms p95':>7s}")


def row(scene, condition, a):
    found = f"{a['found']}/{a['lost_total']}" if a["lost_total"] else "-"
    fell = f"  FELL {a['fell']}x" if a["fell"] else ""
    return (f"{scene:13s} {condition:10s} {a['success']:>4d}/{a['n']:<3d} {a['id_switches']:6.1f} "
            f"{a['lost']:5.1f} {found:>7s} {_fmt(a['refind_s'], '7.1f'):>7s} "
            f"{_fmt(a['gap_err'], '8.2f'):>8s} {_fmt(a['clearance'] * 100, '7.0f'):>7s} "
            f"{a['touch_s']:6.1f} {_fmt(a['loop_ms_p95'], '7.2f'):>7s}{fell}")


def table(results, scenes, conditions):
    by = defaultdict(list)
    for r in results:
        by[r["scene"], r["condition"]].append(r)
    lines = [HEADER, UNITS]
    for s in scenes:
        for c in conditions:
            if by[s, c]:
                lines.append(row(s, c, aggregate(by[s, c])))
        lines.append("")
    for c in conditions:
        rows = [r for r in results if r["condition"] == c]
        if rows:
            lines.append(row("ALL", c, aggregate(rows)))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenes", nargs="*", default=SCENARIOS, help="default: " + " ".join(SCENARIOS))
    p.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS,
                   help="default: " + " ".join(DEFAULT_CONDITIONS))
    p.add_argument("--trials", type=int, default=TRIALS)
    p.add_argument("--jobs", type=int, default=None, help="worker processes (default: all CPUs)")
    p.add_argument("--out", help="save every trial's metrics here (JSON)")
    a = p.parse_args(argv)
    bad = [s for s in a.scenes if s not in SCENES]
    if bad:
        p.error(f"no scene {', '.join(bad)}; there are {', '.join(SCENES)}")
    try:
        avail = available(a.conditions)
    except ValueError as e:
        p.error(str(e))
    skipped = {c: why for c, why in avail.items() if why}
    conditions = [c for c in a.conditions if c not in skipped]
    for c, why in skipped.items():
        print(f"skipping condition {c}: {why}", file=sys.stderr)
    if not conditions:
        print("nothing to run", file=sys.stderr)
        return 1

    def progress(done, total):
        if not sys.stderr.isatty():
            return
        print(f"\r{done}/{total} trials", end="" if done < total else "\n", file=sys.stderr, flush=True)

    t0 = time.time()
    results = run_all(a.scenes, conditions, a.trials, a.jobs, progress)
    print(f"{len(results)} trials in {time.time() - t0:.0f} s; {a.trials} per scene and condition")
    print(table(results, a.scenes, conditions))
    if skipped:
        print("\nnot run: " + ", ".join(skipped))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
