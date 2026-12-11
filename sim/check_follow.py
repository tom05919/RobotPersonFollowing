#!/usr/bin/env python3
"""Follow a person in the sim with the follow app's own logic: Follower from
jetson/follow_person.py (target lock, distance from the box, controller),
driving the sim robot through SimLink, seeing through a camera on the robot.

    python3 sim/check_follow.py                    every scenario: PASS/FAIL
    python3 sim/check_follow.py legs far           just those
    mjpython sim/check_follow.py --view legs       watch one (red: you, blue: someone else)

The camera is a pinhole fixed to the chassis, so it tilts with the robot: the
lean while speeding up or braking tips the picture. CAMERA (below) is what it
really is; APP_CAMERA is what the app is told (the same, unless a scenario
says otherwise). Each frame projects the people into it and hands the app the
boxes a detector would, clipped to the picture: FPS frames a second, each one
DELAY late, with the robot's tilt from the telemetry when it was taken.

The scenarios replay what the tracker did on the robot (YOLO + BoT-SORT):
renumbering, legs taken for two people close up, extra boxes inside the
person, stepping out of view and back, someone else nearby (in jeans like
yours), someone nearer hiding you (you come back with a new number). The
looks are made-up OSNet vectors, mixed from what's in each box: head, shirt
and trousers each have their own vector, so a box on your legs alone looks
like your jeans, which are the same as theirs.
You're clicked once; Follow turning itself off after that is a failure.
"""
import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jetson"))
for name in ("cv2", "ultralytics"):          # follow_person imports them; the sim needs neither
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            import types
            sys.modules[name] = types.SimpleNamespace(YOLO=None)
import follow_person                          # noqa: E402
from sim_link import SimLink                  # noqa: E402

W, H = 1280, 720
FPS = 11.0                  # what the Jetson managed on test day
DELAY = 0.1                 # s from the picture to the command
# Aimed 10 deg down, as the test-day checklist asks for the 0.5 m gap: your
# shoes stay in the picture down to about 0.45 m (0.55 m with the robot leaning
# back 5 deg as it brakes). The distance then comes from where your feet meet
# the floor, so it needs the right --pitch. Your head is cut off inside about
# 3 m; further off, all of you is in view and the page's "aim seen" works.
# Aimed 10 deg up (the old setting for 1.5 m), your feet leave the picture
# inside about 0.9 m and it can only stop short and start again.
CAMERA = dict(hfov=100.0, height=0.40, pitch=-10.0)  # MEASURE: placeholder lens and height
APP_CAMERA = CAMERA
LEVEL = dict(CAMERA, pitch=0.0)
WALK = 0.4                  # m/s
HEIGHT, HALF_WIDTH = 1.7, 0.225               # the person
HIP, SHOULDER = 0.85, 1.5
AXLE_HEIGHT = 0.0335        # the chassis origin (sim/balance_car.xml)

# Made-up OSNet vectors (unit length, 512 numbers) for each part of each person.
# Set to what real OSNet-AIN measured on the realistic sim's rendered people
# (2026-12-11, reid_compare.py): two different people about 0.40 alike, the same
# person about 0.95. Their jeans are 0.7 alike to yours, not the same: OSNet
# sees the cut, shade and shoes. Whole boxes then come out about 0.37 alike.
_PARTS = np.random.default_rng(64)
_YOUR_HEAD, _THEIR_HEAD, RED_SHIRT, GREEN_SHIRT, JEANS, _OTHER = (
    v / np.linalg.norm(v) for v in _PARTS.normal(size=(6, 512)))
THEIR_JEANS = 0.7 * JEANS + np.sqrt(1 - 0.7 ** 2) * _OTHER
YOU = dict(head=_YOUR_HEAD, shirt=RED_SHIRT, trousers=JEANS)
SOMEONE = dict(head=_THEIR_HEAD, shirt=GREEN_SHIRT, trousers=THEIR_JEANS)   # jeans like yours


# ---- People ------------------------------------------------------------------

def stand(x, y):
    return lambda t: (x, y)


def path(start, legs):
    """start (x, y); legs [(start s, end s, heading deg), ...] walked at WALK."""
    def where(t):
        x, y = start
        for t0, t1, heading in legs:
            d = max(0.0, min(t, t1) - t0) * WALK
            x += d * math.cos(math.radians(heading))
            y += d * math.sin(math.radians(heading))
        return x, y
    return where


@dataclass
class Scenario:
    name: str
    about: str
    you: object                              # t -> (x, y), robot starts at (0, 0) facing +x
    seconds: float
    detector: str = "plain"                  # how the tracker numbers the boxes, see detect()
    someone: object = None                   # a second person, t -> (x, y)
    hidden: tuple = ()                       # (start, end) s: you're out of sight
    camera: dict = field(default_factory=lambda: CAMERA)          # the real one
    app_camera: dict = field(default_factory=lambda: APP_CAMERA)  # what the app is told
    settle_after: float = 3.0                # gap checks start this long in
    gap_tolerance: float = 0.4               # ... within this of the follow distance
    # Never closer than this. The wheels' front edge is ~0.1 m ahead of the axle
    # and shoes ~0.15 m ahead of the ankles, so they touch at ~0.25 m.
    min_gap: float = 0.35
    stall_limit: float = 0.5                 # s standing still with you over 2.2 m away
    aim_seen: float = None                   # the page's "aim seen" should end near this (deg)


WALK_TURN = [(2.0, 7.0, 0.0), (7.0, 11.0, 90.0)]
# Behind someone walking at WALK it lags by WALK / SPEED_GAIN = 0.44 m on top of
# the gap (SPEED_GAIN went from 1.2 to 0.9 with the 0.5 m gap), a little more
# as it slows for the turn: the gap is 0.95-1.15 m while you walk.
WALK_GAP = 0.7
SCENARIOS = [
    Scenario("walk", "you walk ahead, turn left, stop", path((1.5, 0.0), WALK_TURN), 16.0,
             settle_after=5.0, gap_tolerance=WALK_GAP),
    Scenario("far", "you stand 3.5 m away: it comes to you and stops at the gap",
             stand(3.5, 0.0), 12.0, settle_after=8.0, gap_tolerance=0.3),
    # Walking straight at it while it drives at you: it brakes ahead for how
    # fast the gap is shrinking (BRAKE_LOOKAHEAD_S) and stops at ~0.45 m.
    Scenario("come-closer", "you walk up to it from 3 m while it comes to you",
             path((3.0, 0.0), [(1.0, 4.0, 180.0)]), 12.0, settle_after=8.0),
    Scenario("renumbered", "the tracker gives you a new number every 2 s",
             path((1.5, 0.0), WALK_TURN), 16.0, detector="renumber", settle_after=5.0,
             gap_tolerance=WALK_GAP),
    Scenario("legs", "close up (head cut off) your legs become two new people, as on test day",
             path((3.0, 0.0), [(1.0, 4.0, 180.0), (7.0, 13.0, 0.0)]), 16.0, detector="legs",
             settle_after=15.0),
    # Level, the distance comes from the feet, and the leg boxes end a little
    # above them (see detect()): it reads you 10-15% too far close up.
    # Level, your shoes leave the picture inside ~0.6 m, so it holds a little
    # further back; it gets to 0.36 m once, braking from your walking at it.
    Scenario("legs-level", "the same with the camera level, as on test day",
             path((3.0, 0.0), [(1.0, 4.0, 180.0), (7.0, 13.0, 0.0)]), 16.0, detector="legs",
             camera=LEVEL, app_camera=LEVEL, settle_after=15.0, gap_tolerance=0.75),
    Scenario("boxes-inside", "extra boxes on your legs inside your box; now and then only them",
             path((1.5, 0.0), WALK_TURN), 16.0, detector="nested", settle_after=5.0,
             gap_tolerance=WALK_GAP),
    Scenario("step-out", "you stop, are hidden for 3 s and come back with a new number",
             path((1.5, 0.0), WALK_TURN), 20.0, hidden=(12.0, 15.0), settle_after=5.0,
             gap_tolerance=WALK_GAP),
    # Hidden behind someone it stops (it can't see what it would drive into),
    # so you're further off when you come back out: 1.5 m at 11 s.
    Scenario("someone-else", "someone in jeans stands in your path; you walk past them",
             path((1.5, 0.0), WALK_TURN), 16.0, someone=stand(3.5, 0.7), settle_after=5.0,
             gap_tolerance=1.1),
    Scenario("crossing", "someone in jeans walks across 1 m in front, hiding you a while",
             path((2.0, 0.0), [(2.0, 9.0, 0.0)]), 12.0,
             someone=path((3.0, 1.2), [(3.0, 12.0, -90.0)]), settle_after=10.5),
    Scenario("level-camera", "camera left level (as on test day): looser gap, still safe",
             path((1.5, 0.0), WALK_TURN), 16.0, camera=LEVEL, app_camera=LEVEL,
             settle_after=5.0, gap_tolerance=0.75),
    # A wrong --pitch. The distance comes from your feet close up, so the
    # error matters most there. Told it's aimed higher than it is, it thinks
    # you're further and comes in closer: 5 deg off, to 0.38 m. (Not told at
    # all, i.e. left at the default 0 with the camera 10 deg down, it gets to
    # 0.25 m: too close. Pass --pitch.) Told lower, it hangs back. You start
    # 3.5 m off, all of you in view, so the page's "aim seen" shows the right one.
    Scenario("aim-off", "camera aimed 10 deg down, app told 5 down: a bit close, aim seen -10",
             path((3.5, 0.0), WALK_TURN), 18.0, app_camera=dict(CAMERA, pitch=-5.0),
             settle_after=13.0, aim_seen=-10.0),
    Scenario("level-told-down", "camera level, app told 10 deg down: hangs back, aim seen 0",
             path((3.5, 0.0), WALK_TURN), 18.0, camera=LEVEL, settle_after=13.0,
             gap_tolerance=0.75, aim_seen=0.0),
]


# ---- Camera ------------------------------------------------------------------

def camera_pose(robot, cam, rest_pitch):
    """Lens position and rotation (columns: forward, left, up). Fixed to the
    chassis, aimed cam["pitch"] above level when the robot stands still."""
    chassis = robot.data.body("chassis")
    rot = chassis.xmat.reshape(3, 3)
    centre = chassis.xpos + rot @ np.array([0.0, 0.0, cam["height"] - AXLE_HEIGHT])
    a = math.radians(rest_pitch + cam["pitch"])                # nose up for positive a
    up = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
    return centre, rot @ up


def project_box(xy, z0, z1, half_width, offset, pose, f):
    """Picture box of an upright slab at xy (z0..z1 high, half_width wide, offset
    sideways), clipped to the picture; (box, unclipped height) or None."""
    centre, rot = pose
    dx, dy = xy[0] - centre[0], xy[1] - centre[1]
    n = math.hypot(dx, dy)
    sx, sy = -dy / n, dx / n                                   # sideways, square to the view
    pts = []
    for side in (offset - half_width, offset + half_width):
        for z in (z0, z1):
            c = rot.T @ (np.array([xy[0] + side * sx, xy[1] + side * sy, z]) - centre)
            if c[0] < 0.2:
                return None
            pts.append((W / 2 - f * c[1] / c[0], H / 2 - f * c[2] / c[0]))
    x1, x2 = min(p[0] for p in pts), max(p[0] for p in pts)
    y1, y2 = min(p[1] for p in pts), max(p[1] for p in pts)
    box = (max(x1, 0.0), max(y1, 0.0), min(x2, float(W)), min(y2, float(H)))
    if box[2] - box[0] < 8 or box[3] - box[1] < 0.2 * (y2 - y1):
        return None
    return box, y2 - y1


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


class Person:
    def __init__(self, where, clothes, rng):
        self.where, self.clothes, self.rng = where, clothes, rng

    def boxes(self, t, pose, f):
        """{part: box} in the picture: whole, head, shirt, trousers, left/right leg."""
        xy = self.where(t)
        parts = {"whole": (0.0, HEIGHT, HALF_WIDTH, 0.0), "head": (SHOULDER, HEIGHT, 0.1, 0.0),
                 "shirt": (HIP, SHOULDER, HALF_WIDTH, 0.0), "trousers": (0.0, HIP, 0.2, 0.0),
                 "left": (0.0, HIP, 0.11, 0.11), "right": (0.0, HIP, 0.11, -0.11)}  # 0.22 m legs
        out = {}
        for name, (z0, z1, hw, off) in parts.items():
            got = project_box(xy, z0, z1, hw, off, pose, f)
            if got:
                out[name] = got[0]
        return out

    def look(self, box, parts):
        """A made-up OSNet vector of what's in box: each part's vector by how much
        of it is inside, plus noise (light, pose); None if no part is inside."""
        v = sum(overlap(box, parts[name]) * self.clothes[name]
                for name in ("head", "shirt", "trousers") if name in parts)
        if not isinstance(v, np.ndarray) or not np.any(v):
            return None
        v = v / np.linalg.norm(v)
        noise = self.rng.normal(size=v.shape)
        v = v + 0.3 * noise / np.linalg.norm(noise)
        return v / np.linalg.norm(v)


def detect(scenario, t, you, someone, numbers, someone_nearer):
    """What YOLO + the tracker give the app: ([(track_id, box, look), ...], you
    in sight). numbers: the scenario's numbering state. Someone nearer covering
    most of you hides you, and the tracker gives you a new number after."""
    out = []
    hidden = bool(scenario.hidden) and scenario.hidden[0] <= t < scenario.hidden[1]
    if you and "whole" in you and someone and "whole" in someone and someone_nearer \
            and overlap(someone["whole"], you["whole"]) >= 0.6 * area(you["whole"]):
        hidden = True
    if hidden:
        numbers["hidden"] = True
    elif numbers.pop("hidden", False):
        numbers["base"] += 1000                                # back in sight: new numbers
    if you and "whole" in you and not hidden:
        whole, base = you["whole"], numbers["base"]
        d = scenario.detector
        if d == "renumber":
            out.append((1 + int(t // 2.0), whole))
        elif d == "legs" and whole[1] <= 40:
            # Coming closer, extra boxes on the legs (ending a little above the
            # feet); once the head is cut off, the whole box goes and only they're left.
            if whole[1] > 4:
                out.append((1, whole))
            for i, side in enumerate(("left", "right")):
                if side in you:
                    x1, y1, x2, y2 = you[side]
                    out.append((100 + i, (x1, y1, x2, y2 - 0.03 * (whole[3] - whole[1]))))
        elif d == "nested":
            # Leg boxes ending well above the feet (9% of you: too far up to pass
            # for part of you), and every 10th frame only them.
            frame = int(t * FPS)
            if frame % 10:
                out.append((1, whole))
            for i, side in enumerate(("left", "right")):
                if side in you:
                    x1, y1, x2, y2 = you[side]
                    out.append((2 + i, (x1, y1, x2, y2 - 0.09 * (whole[3] - whole[1]))))
        else:
            out.append((1, whole))
        out = [(i + base, b, numbers["you"].look(b, you)) for i, b in out]
    if someone and "whole" in someone:
        out.append((900, someone["whole"], numbers["someone"].look(someone["whole"], someone)))
    return out, you is not None and "whole" in you and not hidden


# ---- Run ---------------------------------------------------------------------

def make_app(cam):
    import argparse as ap
    args = ap.Namespace(dry_run=False, port=None, hfov=cam["hfov"], cam_height=cam["height"],
                        pitch=cam["pitch"])
    return follow_person.Follower(args)


def run(scenario, view=None, verbose=False):
    sim = SimLink()
    sim.advance(4.0)                                           # stand still first (settled by ~3 s)
    robot = sim.robot
    rest_pitch = robot.pitch_deg()
    origin = robot.data.qpos[0:2].copy()
    rng = np.random.default_rng(1)
    you = Person(lambda t: tuple(np.add(scenario.you(t), origin)), YOU, rng)
    someone = (Person(lambda t: tuple(np.add(scenario.someone(t), origin)), SOMEONE, rng)
               if scenario.someone else None)
    cam = scenario.camera
    f = (W / 2) / math.tan(math.radians(cam["hfov"]) / 2)
    app = make_app(scenario.app_camera)
    app.link = sim
    clock = [0.0]
    app.clock = lambda: clock[0]
    numbers = {"you": you, "someone": someone, "base": 0}

    out = dict(max_tilt=0.0, gap=[], wrong_person=0, unseen=0, frames=0, stalled=0.0,
               worst_gap_error=0.0, worst_gap_time=0.0, min_gap=99.0, min_gap_time=0.0,
               dropped_at=None)
    dt, pending, frame_id = 1 / FPS, [], 0
    followed = False
    out_of_sight_until = -1.0
    t = 0.0
    while t < scenario.seconds:
        pose = camera_pose(robot, cam, rest_pitch)
        yours = you.boxes(t, pose, f)
        theirs = someone.boxes(t, pose, f) if someone else None
        lens = pose[0][0:2]
        nearer = bool(someone) and (np.hypot(*(np.array(someone.where(t)) - lens))
                                    < np.hypot(*(np.array(you.where(t)) - lens)))
        people, in_view = detect(scenario, t, yours, theirs, numbers, nearer)
        if not in_view:
            out_of_sight_until = t + 0.5
        pending.append((t, people, sim.latest["angle_x100"] / 100, yours.get("whole"),
                        theirs.get("whole") if theirs else None, in_view))
        while pending and pending[0][0] <= t - DELAY + 1e-9:
            taken, ppl, tilt, true_box, other_box, seen = pending.pop(0)
            frame_id += 1
            clock[0] = t
            app.status()                                       # the page polls
            app.step(frame_id, t, ppl, W, H, dt, FPS, tilt)
            if not followed and true_box:                      # click you once (again if missed)
                app.select(frame_id, (true_box[0] + true_box[2]) / 2, (true_box[1] + true_box[3]) / 2)
                app.start_follow()
            if followed and not app.follow and out["dropped_at"] is None:
                out["dropped_at"] = t                          # it let go of you
            followed = followed or app.follow
            box = app.view["box"]
            if app.follow and box is not None and other_box \
                    and overlap(box, other_box) > (overlap(box, true_box) if true_box else 0.0):
                out["wrong_person"] += 1                       # hidden or not
            if app.follow and true_box and seen:
                out["frames"] += 1
                if box is None:
                    out["unseen"] += 1
        sim.advance(dt)
        t += dt
        gap = float(np.hypot(*(np.array(you.where(t)) - robot.data.qpos[0:2])))
        out["max_tilt"] = max(out["max_tilt"], abs(robot.pitch_deg() - rest_pitch))
        out["gap"].append((t, gap))
        cmd = app.view["command"]
        in_sight = t >= out_of_sight_until
        if gap > 2.2 and t > 1.5 and in_sight and cmd is not None and cmd[0] < 0.05:
            out["stalled"] += dt                               # you're far, it isn't coming
        if t >= scenario.settle_after:
            err = abs(gap - follow_person.FollowController.FOLLOW_DISTANCE)
            if err > out["worst_gap_error"]:
                out.update(worst_gap_error=err, worst_gap_time=t)
        if gap < out["min_gap"]:
            out.update(min_gap=gap, min_gap_time=t)
        if verbose and round(t * FPS) % round(FPS) == 0:
            d = app.view["distance_m"]
            print(f"{t:5.1f} s  gap {gap:4.2f} m  app thinks {d if d is None else round(d, 2)!s:>5}"
                  f"  cmd {cmd[0] if cmd else 0:+.2f} m/s {cmd[1] if cmd else 0:+5.0f} deg/s"
                  f"  tilt {robot.pitch_deg() - rest_pitch:+5.1f}  following #{app.selected}")
        if view:
            view(sim, you.where(t), someone.where(t) if someone else None)
    out["final_gap"] = gap
    out["aim_seen"] = app.aim_seen()
    return out


def failures(scenario, r):
    """What went wrong, in words; [] = pass."""
    bad = []
    if r["max_tilt"] > 30:
        bad.append(f"fell over ({r['max_tilt']:.0f} deg)")
    if r["dropped_at"] is not None:
        bad.append(f"Follow turned itself off at {r['dropped_at']:.1f} s")
    if r["frames"] and r["unseen"] > 0.03 * r["frames"]:
        bad.append(f"lost you in {r['unseen']} of {r['frames']} frames you were in view")
    if r["wrong_person"]:
        bad.append(f"followed the other person in {r['wrong_person']} frames")
    if r["stalled"] > scenario.stall_limit:
        bad.append(f"stood still {r['stalled']:.1f} s with you over 2.2 m away")
    if r["worst_gap_error"] > scenario.gap_tolerance:
        bad.append(f"gap off by {r['worst_gap_error']:.2f} m at {r['worst_gap_time']:.1f} s")
    if r["min_gap"] < scenario.min_gap:
        bad.append(f"came within {r['min_gap']:.2f} m of you at {r['min_gap_time']:.1f} s")
    if scenario.aim_seen is not None and (r["aim_seen"] is None
                                          or abs(r["aim_seen"] - scenario.aim_seen) > 1.5):
        bad.append(f"aim seen {r['aim_seen']}, not about {scenario.aim_seen}")
    return bad


def run_viewer(scenario):
    import mujoco
    import mujoco.viewer

    viewer = None

    def view(sim, you_xy, other_xy):
        nonlocal viewer
        if viewer is None:
            viewer = mujoco.viewer.launch_passive(sim.robot.model, sim.robot.data,
                                                  show_left_ui=False, show_right_ui=False)
            viewer.cam.distance, viewer.cam.elevation = 5.0, -35
        if not viewer.is_running():
            sys.exit(0)
        with viewer.lock():
            people = [(you_xy, [0.9, 0.2, 0.2, 1])] + ([(other_xy, [0.2, 0.3, 0.9, 1])] if other_xy else [])
            viewer.user_scn.ngeom = len(people)
            for i, (xy, rgba) in enumerate(people):
                mujoco.mjv_initGeom(viewer.user_scn.geoms[i], mujoco.mjtGeom.mjGEOM_CAPSULE,
                                    [0.15, 0.7, 0], [xy[0], xy[1], 0.85],
                                    [1, 0, 0, 0, 1, 0, 0, 0, 1], rgba)
            viewer.cam.lookat[:] = [sim.robot.data.qpos[0], sim.robot.data.qpos[1], 0.3]
        viewer.sync()
        time.sleep(1 / FPS)                                    # about real time

    r = run(scenario, view=view, verbose=True)
    print("; ".join(failures(scenario, r)) or "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="scenarios (default: all): "
                        + ", ".join(s.name for s in SCENARIOS))
    parser.add_argument("--view", action="store_true", help="watch it (mjpython on macOS)")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every second")
    a = parser.parse_args()
    chosen = [s for s in SCENARIOS if not a.names or s.name in a.names]
    if a.view:
        return run_viewer(chosen[0])
    bad_any = False
    for s in chosen:
        r = run(s, verbose=a.verbose)
        bad = failures(s, r)
        bad_any |= bool(bad)
        print(f"{s.name:15s} {'FAIL: ' + '; '.join(bad) if bad else 'PASS'}"
              f"   (closest {r['min_gap']:.2f} m, final gap {r['final_gap']:.2f} m)  {s.about}")
    return 1 if bad_any else 0


if __name__ == "__main__":
    sys.exit(main())
