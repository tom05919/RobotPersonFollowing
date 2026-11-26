#!/usr/bin/env python3
"""Follow a walking stand-in in the sim, with the Jetson's follow controller
(jetson/follow.py) seeing it through a camera model.

    python3 sim/check_follow.py           no window: prints the run, PASS/FAIL
    mjpython sim/check_follow.py --view   watch it (the stand-in is the red pole)

The stand-in starts 1.5 m ahead, waits 2 s, walks straight at 0.4 m/s for 5 s,
turns 90 deg left and walks 4 s, then stands. The camera model gives the
controller its bearing and distance 15 times a second, 0.1 s late, and nothing
when it is more than 45 deg off-centre. CAMERA_* are placeholders until the
real camera is measured.

Pass: upright, the stand-in always in view, and from 3 s after it starts
walking the gap within 0.4 m of the follow distance (1.5 m).
"""
import math
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jetson"))
from sim_link import SimLink                  # noqa: E402
from follow import FollowController, Target   # noqa: E402

CAMERA_RATE = 15            # frames per second the Jetson processes
CAMERA_DELAY = 0.1          # s from the photo to the command
CAMERA_HALF_FOV = 45.0      # deg: unseen beyond this
WALK_SPEED = 0.4            # m/s
# (start s, end s, heading deg) of each walking stretch; stands otherwise
LEGS = [(2.0, 7.0, 0.0), (7.0, 11.0, 90.0)]
DURATION = 16.0


def stand_in(t):
    """Where the stand-in is at time t (x, y in m)."""
    x, y = 1.5, 0.0
    for start, end, heading in LEGS:
        walked = max(0.0, min(t, end) - start) * WALK_SPEED
        x += walked * math.cos(math.radians(heading))
        y += walked * math.sin(math.radians(heading))
    return x, y


def observe(sim, t):
    """What the camera sees now: Target(bearing left +, distance) or None."""
    robot = sim.robot
    px, py = robot.data.qpos[0], robot.data.qpos[1]
    tx, ty = stand_in(t)
    bearing = math.degrees(math.atan2(ty - py, tx - px)) - robot.heading_deg()
    bearing = (bearing + 180) % 360 - 180
    if abs(bearing) > CAMERA_HALF_FOV:
        return None
    return Target(bearing, math.hypot(tx - px, ty - py))


def run(view=None, verbose=False):
    sim = SimLink()
    ctrl = FollowController()
    dt = 1 / CAMERA_RATE
    seen = deque()                         # (time taken, observation): the camera's lag
    out = dict(max_tilt=0.0, always_seen=True, first_unseen=None, worst_gap_error=0.0,
               worst_gap_time=0.0)
    t = 0.0
    for frame in range(round(DURATION * CAMERA_RATE)):
        t = frame * dt
        seen.append((t, observe(sim, t)))
        while len(seen) > 1 and seen[1][0] <= t - CAMERA_DELAY:
            seen.popleft()
        obs = seen[0][1] if seen[0][0] <= t - CAMERA_DELAY else None
        if seen[-1][1] is None and out["always_seen"]:
            out.update(always_seen=False, first_unseen=t)
        speed, turn = ctrl.update(obs, dt)
        sim.drive(speed, turn)
        sim.advance(dt)
        robot = sim.robot
        out["max_tilt"] = max(out["max_tilt"], abs(robot.pitch_deg()))
        tx, ty = stand_in(t + dt)
        gap = math.hypot(tx - robot.data.qpos[0], ty - robot.data.qpos[1])
        if t >= LEGS[0][0] + 3.0 and abs(gap - ctrl.FOLLOW_DISTANCE) > out["worst_gap_error"]:
            out.update(worst_gap_error=abs(gap - ctrl.FOLLOW_DISTANCE), worst_gap_time=t)
        if verbose and frame % CAMERA_RATE == 0:
            print(f"{t:5.1f} s  gap {gap:4.2f} m  bearing "
                  f"{obs.bearing_deg if obs else float('nan'):6.1f}  cmd {speed:5.2f} m/s "
                  f"{turn:6.1f} deg/s  tilt {robot.pitch_deg():5.1f}")
        if view:
            view(sim, stand_in(t + dt))
    out["final_gap"] = gap
    return out


def report(r):
    ok = (r["max_tilt"] < 30 and r["always_seen"] and r["worst_gap_error"] < 0.4)
    print(f"\nmax tilt {r['max_tilt']:.1f} deg, stand-in always in view: {r['always_seen']}, "
          f"worst gap error {r['worst_gap_error']:.2f} m at {r['worst_gap_time']:.1f} s, "
          f"final gap {r['final_gap']:.2f} m")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def run_viewer():
    import mujoco
    import mujoco.viewer

    viewer = None

    def view(sim, target_xy):
        nonlocal viewer
        if viewer is None:
            viewer = mujoco.viewer.launch_passive(sim.robot.model, sim.robot.data,
                                                  show_left_ui=False, show_right_ui=False)
            viewer.cam.distance, viewer.cam.elevation = 4.0, -35
        if not viewer.is_running():
            sys.exit(0)
        with viewer.lock():
            viewer.user_scn.ngeom = 1
            mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_CAPSULE,
                                [0.08, 0.8, 0], [target_xy[0], target_xy[1], 0.85],
                                [1, 0, 0, 0, 1, 0, 0, 0, 1], [0.9, 0.2, 0.2, 1])
            viewer.cam.lookat[:] = [sim.robot.data.qpos[0], sim.robot.data.qpos[1], 0.3]
        viewer.sync()
        time.sleep(1 / CAMERA_RATE)        # roughly real time

    return report(run(view=view, verbose=True))


if __name__ == "__main__":
    sys.exit(run_viewer() if "--view" in sys.argv else report(run(verbose=True)))
