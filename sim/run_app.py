#!/usr/bin/env python3
"""Run the follow app itself in the sim, as it runs on the robot, and record it.

    ~/.venvs/carlab-sim/bin/python sim/run_app.py                  four following scenes
    ~/.venvs/carlab-sim/bin/python sim/run_app.py crossing --seed 2

The app gets only what it gets on the robot:
- camera: sim_camera.py's rendered pictures (1280 x 720, JPEG) at the camera's
  rate, each one LATENCY s old by the time the app has it;
- YOLO and BoT-SORT: models/yolo26n.pt with jetson/botsort_reid.yaml, the same
  ultralytics (8.4.218) as the Jetson. Run it in ~/.venvs/carlab-sim;
- then its own code: jetson/follow_person.py's Follower.step() with
  --controller stack --condition 5 (TargetLock, distance_m(), the stack),
  sim_lidar.py's scans in place of the LD19's, and SimLink's telemetry for
  its odometry and the robot it drives;
- a click on the person being followed, once, the first frame they're in
  sight, as you'd click on the page.
No position, number or identity from the sim goes in. The sim's truth only
scores the run, as sim/evaluate.py scores its trials.

The app tells people apart by OSNet looks, as on the robot (on the CPU here).
--record-run also saves runs/sim_<scene>_s<seed>/ in run_files.py's
format, with labels.csv from the truth (where the person being followed is,
while in sight), for reid_compare.py and run_video.py.

Writes logs/sim_app/<scene>_s<seed>.mp4: the camera view as the web page
draws it, beside a top-down view of what the app believes (its map, scan,
estimate, goal and route) over the truth (walls in teal, people as rings:
red the one being followed). And one result line per run.
"""
import argparse
import base64
import math
import subprocess
import sys
import time
import types
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "jetson"))
import crowd                         # noqa: E402
import evaluate as ev                 # noqa: E402
import follow_person as fp            # noqa: E402
import sim_camera as sc               # noqa: E402
import sim_world as sw                # noqa: E402
import target_lock                    # noqa: E402
from appearance import OSNet  # noqa: E402
from record_run import tracked_boxes  # noqa: E402
from run_files import RunWriter, frame_path, write_labels  # noqa: E402
from stack import SIM_LIDAR_HEIGHT    # noqa: E402

SCENES = ("hallway", "crossing", "bystander", "blind-corner", "lookalike")
# Scenes only this runner has: they need the rendered camera to mean anything.
EXTRA = {s.name: s for s in [
    # Someone dressed exactly like you crosses just beyond you (you hide them
    # for a moment), then walks back past the robot's left while you go on.
    sw.Scene("lookalike", "someone in the same clothes crosses just beyond you, then walks back past", 16.0,
             [sw.Route([(1.5, 0.0), (9.0, 0.0)], speed=0.5, start=1.0),
              sw.Route([(6.5, -2.5), (3.5, 2.5), (1.0, 3.5)], speed=0.6, start=2.0)],
             sw.OPEN_ROOM, looks=("Male_Adult_01", "Male_Adult_01")),
]}
EXTRA.update((s.name, s) for s in crowd.scenes())
EXTRA["u-turn"] = crowd.turn_scene()
EXTRA["trash-can"] = crowd.can_scene()
EXTRA["trash-can-near"] = crowd.can_scene(near=True)
for side in (-1, 1):
    EXTRA.update((s.name, s) for s in crowd.pass_variants(side))
    for make_scene in (crowd.aisle_pass, crowd.clutter_pass):
        for stop in (False, True):
            scene = make_scene(side, stop)
            EXTRA[scene.name] = scene
block = EXTRA["crowd-block"]
EXTRA["slalom"] = replace(block, name="slalom", about="a second obstacle just beyond the post",
                          seconds=17, parts=block.parts + sw.chair(2.9, -0.28))
EXTRA["queue"] = replace(block, name="queue", about="a bystander in the approach to the target",
                         parts=block.parts[:-1], people=[*block.people, sw.stand(1.45, -0.32)])
LATENCY = 0.09        # s from a picture being taken to the app acting on it (Jetson: ~35 ms YOLO,
                      # plus capture, decode and the step). ESTIMATE
CONTROL_DT = 0.02     # s per sim step between frames
MODEL = ROOT / "models" / "yolo26n.pt"
TRACKER = ROOT / "jetson" / "botsort_reid.yaml"
OUT = ROOT / "logs" / "sim_app"
VIEW = 540            # px, the video's height


class LidarFeed:
    """The LD19's interface to the app (scans, latest), from the sim's LiDAR."""

    def __init__(self, world):
        self.world = world

    @property
    def scans(self):
        return len(self.world.scans)

    @property
    def latest(self):
        return self.world.scans[-1] if self.world.scans else None


def make_app(world, appearance=None):
    """A Follower set up as on the robot with --controller stack --condition 5,
    telling people apart by appearance (an appearance.OSNet)."""
    world.advance(0.2)                             # a few telemetry rows and a scan first
    row = world.rows[-1]
    # The firmware's angle when the chassis (and the LiDAR on it) is level:
    # what --level-pitch is measured as on the robot.
    level = row["angle_x100"] / 100 - world.robot.pitch_deg()
    args = types.SimpleNamespace(
        dry_run=False, port=None, hfov=sc.HFOV_DEG, cam_height=sc.HEIGHT, pitch=sc.PITCH_DEG,
        controller="stack", condition=5, lidar=LidarFeed(world), lidar_height=SIM_LIDAR_HEIGHT,
        lidar_x=0.0, level_pitch=level, calib=None, topdown_log=None, appearance=appearance)
    target_lock.LOST_S = fp.STACK_LOST_S           # as main() does with the stack
    app = fp.Follower(args)
    app.clock = lambda: world.t
    app.link = world.link
    world.row_listeners.append(app._on_row)
    return app


def run(scene_name, seed=0, record=True, device="mps", run_dir=None, osnet=None, pass_search=False):
    """One scene with the app. run_dir: also save the run there (frames, boxes,
    lock.csv, labels.csv). osnet: an appearance.OSNet to reuse (else one on the CPU)."""
    from ultralytics import YOLO
    scene = EXTRA.get(scene_name) or sw.SCENES[scene_name]
    world = sw.SimWorld(scene, seed=seed, camera="render")
    app = make_app(world, osnet or OSNet(device="cpu"))
    if pass_search:
        from pass_search import PassStack
        app.stack = PassStack(app.stack.cfg, lock=app.target)
    saved = RunWriter(run_dir, {"frame_size": [sc.W, sc.H], "scene": scene_name, "seed": seed,
                                "look": "osnet", "recorded_by": "sim/run_app.py --record-run"}) \
        if run_dir is not None else None
    labels = {}
    model = YOLO(str(MODEL))
    pending = deque()
    estimates, step_s = [], []
    clicked, frame_id, tries = False, 0, 0
    dropped_at = None
    video = Video(OUT / f"{scene_name}_s{seed}.mp4") if record else None
    log = FrameLog(OUT / f"{scene_name}_s{seed}.csv", scene) if record else None
    truth_of = {}
    while world.t < scene.seconds - 1e-9:
        world.advance(CONTROL_DT)
        t = world.t
        for f in world.frames[len(truth_of):]:
            truth_of[round(f[0], 6)] = f[2]
        while world.images:
            pending.append(world.images.popleft())
        while pending and pending[0][0] <= t - LATENCY + 1e-9:
            # Score and click in the captured picture, even if the robot has turned since.
            taken, image, lens = pending.popleft()
            t0 = time.perf_counter()
            tilt = app.tilt()                       # the lean as the picture was taken, near enough
            result = model.track(image, persist=True, classes=[fp.PERSON], tracker=str(TRACKER),
                                 device=device, verbose=False)[0]
            frame_id += 1
            boxes = fp.track_boxes(result)
            looks = app.appearance.looks(image, [b for _, b in boxes])
            people = [(i, b, lk) for (i, b), lk in zip(boxes, looks)]
            app.status()                            # the page polls
            app.step(frame_id, t, people, sc.W, sc.H, 1 / sw.CAMERA_FPS, sw.CAMERA_FPS, tilt, taken=taken)
            step_s.append(time.perf_counter() - t0)
            in_sight = any(i == 0 and s for i, s, _, _ in truth_of.get(round(taken, 6), ()))
            if not clicked and in_sight and tries < 50:
                tries += 1
                x, y, _, _ = scene.people[0].state(taken)
                u, v = world.camera.project([[x, y, 1.1]], lens)
                if np.isfinite(u[0]):
                    app.select(frame_id, float(u[0]), float(v[0]))
                    if app.selected is not None and app.start_follow().get("follow"):
                        clicked = True
            if clicked and not app.follow and dropped_at is None:
                dropped_at = t
            app.publish_world(t)
            if log:
                log.add(app, world, t, taken, people, lens)
            if saved is not None:
                cv2.imwrite(str(frame_path(saved.run, frame_id)), image)
                saved.frame(frame_id, taken, tracked_boxes(result))
                saved.lock(frame_id, app.view["box"])
                labels[frame_id] = None
                if any(i == 0 and s for i, s, _, _ in truth_of.get(round(taken, 6), ())):
                    x, y, _, _ = scene.people[0].state(taken)
                    u, v = world.camera.project([[x, y, 1.0]], lens)
                    if np.isfinite(u[0]) and 0 <= u[0] < sc.W and 0 <= v[0] < sc.H:
                        labels[frame_id] = (float(u[0]), float(v[0]))
            if video:
                video.add(fp.draw(image.copy(), app.shown, app.view, app.follow),
                          topdown(app.feed.latest(), scene, world, t, app))
        est = app.stack.estimate
        estimates.append((t, *(est.xy if est is not None else (math.nan, math.nan))))
        if world.fallen():
            break
    if video:
        video.close()
    if log:
        log.close()
    if saved is not None:
        saved.update_meta(frames=saved.frames)
        saved.close()
        write_labels(saved.run, labels)
    probe = types.SimpleNamespace(estimates=estimates, step_s=step_s, beacon_readings=0, inner=app.stack)
    out = ev.score(scene, world, probe)
    out.update(scene=scene_name, seed=seed, clicked=clicked, dropped_at=dropped_at, frames=frame_id,
               video=str(video.path) if video else None)
    return out


# ---- recording ------------------------------------------------------------------

class FrameLog:
    """The app's own per-frame log (follow_person.LOG_COLUMNS, as on the robot),
    plus the truth: where each person and the robot really are, which person
    the app's box is on, and every tracked box."""

    def __init__(self, path, scene):
        import csv
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", newline="")
        self.csv = csv.writer(self.file)
        n = len(scene.people)
        self.csv.writerow(fp.LOG_COLUMNS + ["taken", "range_source", "det_range", "lock_members",
                                            "box_on_person", "true_x", "true_y", "true_heading_deg"]
                          + [f"p{i}_{c}" for i in range(n) for c in ("x", "y")] + ["tracks", "steering"])

    def add(self, app, world, t, taken, people, lens):
        st, cam = app.stack, world.camera
        det = st.tracker.detection if st is not None else None
        box = app.view["box"]
        on = None
        if box is not None:                     # which person the app's box covers most of
            best = 0.0
            for i, r in enumerate(world.scene.people):
                x, y, _, _ = r.state(taken)
                u, v = cam.project([[x, y, 0.0], [x, y, 1.75]], lens)
                if not np.all(np.isfinite(u)):
                    continue
                half = 0.25 * abs(v[0] - v[1]) / 1.75
                tb = (min(u) - half, min(v), max(u) + half, max(v))
                w = min(box[2], tb[2]) - max(box[0], tb[0])
                h = min(box[3], tb[3]) - max(box[1], tb[1])
                cover = w * h / max((box[2] - box[0]) * (box[3] - box[1]), 1.0) if w > 0 and h > 0 else 0.0
                if cover > best:
                    best, on = cover, i
        pose = world.pose()
        truth = [f"{c:.3f}" for r in world.scene.people for c in r.state(t)[:2]]
        tracks = ";".join(f"{i}:{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}" for i, b, _ in people)
        terms = st.nav.last if st is not None else {}
        steering = next((k for k in ("direct", "holding", "stopped") if k in terms), "rmp" if terms else "")
        self.csv.writerow(app.log_row(t) + [f"{taken:.3f}", det.range_source if det else None,
                          f"{det.range:.2f}" if det is not None and det.range is not None else None,
                          ",".join(map(str, sorted(app.target.members))), on,
                          f"{pose.x:.3f}", f"{pose.y:.3f}", f"{math.degrees(pose.heading):.1f}"]
                          + truth + [tracks, steering])

    def close(self):
        self.file.close()


class Video:
    """H.264 through ffmpeg (QuickTime plays it); frames at the camera's rate."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = None

    def add(self, camera_bgr, topdown_bgr):
        h = VIEW
        cam = cv2.resize(camera_bgr, (round(camera_bgr.shape[1] * h / camera_bgr.shape[0]), h))
        frame = np.hstack([cam, topdown_bgr])
        if self.proc is None:
            self.proc = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{frame.shape[1]}x{frame.shape[0]}", "-r", f"{sw.CAMERA_FPS:g}", "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(self.path)],
                stdin=subprocess.PIPE)
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()


GRID_COLOURS = np.array([(22, 22, 22), (56, 47, 42), (232, 232, 232)], np.uint8)   # BGR: unknown, free, occupied


def _bounds(scene):
    pts = [p for r in scene.people for p in r.points]
    for part in scene.parts:
        if part[0] == "box":
            _, cx, cy, hx, hy, yaw, _ = part
            c, s = math.cos(yaw), math.sin(yaw)
            pts += [(cx + a * hx * c - b * hy * s, cy + a * hx * s + b * hy * c) for a in (-1, 1) for b in (-1, 1)]
        else:
            pts.append((part[1], part[2]))
    pts.append((0.0, 0.0))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs) - 0.5, max(xs) + 0.5, min(ys) - 0.5, max(ys) + 0.5


def topdown(snap, scene, world, t, app, size=VIEW):
    """What the app believes (as the web page's top-down view) over the truth. +x up, +y left."""
    x0, x1, y0, y1 = _bounds(scene)
    k = (size - 20) / max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    def px(x, y):
        return int(round(size / 2 - (y - cy) * k)), int(round(size / 2 - (x - cx) * k))

    img = np.full((size, size, 3), 17, np.uint8)
    g = snap.get("grid") if snap else None
    if g and "cells" in g:
        cells = np.frombuffer(base64.b64decode(g["cells"]), np.uint8).reshape(g["h"], g["w"])
        colour = GRID_COLOURS[np.minimum(cells, 2)]
        res, (ox, oy) = g["res"], g["origin"]
        m = np.array([[0, -res * k, size / 2 - (oy - cy) * k],
                      [-res * k, 0, size / 2 - (ox - cx) * k]], np.float32)
        img = cv2.warpAffine(colour, m, (size, size), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(17, 17, 17))
    for part in scene.parts:                                   # truth: walls and furniture
        if part[0] == "box":
            _, bx, by, hx, hy, yaw, _ = part
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [px(bx + a * hx * c - b * hy * s, by + a * hx * s + b * hy * c)
                       for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            cv2.polylines(img, [np.array(corners)], True, (160, 160, 40), 1, cv2.LINE_AA)
        elif part[0] == "cylinder":
            cv2.circle(img, px(part[1], part[2]), max(2, int(part[3] * k)), (160, 160, 40), 1, cv2.LINE_AA)
        elif part[0] == "slab":
            _, bx, by, hx, hy, _, _ = part
            cv2.rectangle(img, px(bx + hx, by + hy), px(bx - hx, by - hy), (160, 160, 40), 1)
    if snap:
        scan = snap.get("scan") or []
        for i in range(0, len(scan), 2):
            cv2.circle(img, px(scan[i], scan[i + 1]), 1, (54, 90, 255), -1)
        route = snap.get("route")
        if route and len(route) >= 4:
            pts = np.array([px(route[i], route[i + 1]) for i in range(0, len(route), 2)])
            cv2.polylines(img, [pts], False, (255, 184, 61), 2, cv2.LINE_AA)
        for ox_, oy_ in snap.get("people") or []:
            cv2.circle(img, px(ox_, oy_), max(3, int(0.12 * k)), (154, 154, 154), 1, cv2.LINE_AA)
    for i, r in enumerate(scene.people):                       # truth: where everyone really is
        x, y, _, _ = r.state(t)
        cv2.circle(img, px(x, y), max(4, int(0.25 * k)), (60, 60, 230) if i == 0 else (230, 140, 60), 2, cv2.LINE_AA)
    if snap and snap.get("person"):
        p = snap["person"]
        colour = (132, 220, 61) if p["seen"] else (0, 180, 240)
        if p.get("ellipse"):
            a, b, ang = p["ellipse"]
            centre = px(p["x"], p["y"])
            cv2.ellipse(img, centre, (max(1, int(a * k)), max(1, int(b * k))),
                        -math.degrees(ang) - 90, 0, 360, colour, 1, cv2.LINE_AA)
        cv2.circle(img, px(p["x"], p["y"]), max(3, int(0.12 * k)), colour, -1, cv2.LINE_AA)
    if snap and snap.get("goal"):
        gx, gy = px(snap["goal"]["x"], snap["goal"]["y"])
        cv2.drawMarker(img, (gx, gy), (255, 92, 224), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, snap["goal"]["kind"], (gx + 8, gy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 92, 224), 1, cv2.LINE_AA)
    pose = world.pose()                                        # the robot, truth
    c, s = math.cos(pose.heading), math.sin(pose.heading)
    tri = [px(pose.x + 0.25 * c, pose.y + 0.25 * s), px(pose.x - 0.12 * c - 0.12 * s, pose.y - 0.12 * s + 0.12 * c),
           px(pose.x - 0.12 * c + 0.12 * s, pose.y - 0.12 * s - 0.12 * c)]
    cv2.fillPoly(img, [np.array(tri)], (240, 240, 240), cv2.LINE_AA)
    status = (snap or {}).get("status") or ""
    for colour, thick in (((0, 0, 0), 3), ((230, 230, 230), 1)):
        cv2.putText(img, f"{scene.name}  t {t:4.1f} s", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, thick, cv2.LINE_AA)
        cv2.putText(img, status[:60], (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, thick, cv2.LINE_AA)
    return img


def line(r):
    refind = ",".join(f"{x:.1f}" for x in r["refind_s"]) or "-"
    return (f"{r['scene']:13s} seed {r['seed']}  {'SUCCESS' if r['success'] else 'fail   '}  "
            f"id-switches {r['id_switches']}  wrong-person {r['wrong_person_s']:.1f} s  "
            f"lost {r['lost']} found {r['found']} (s: {refind})  gap-err {r['gap_err']:.2f} m  "
            f"end-gap {r['end_gap']:.1f} m  clearance {r['clearance'] * 100:.0f} cm  touch {r['touch_s']:.3f} s  "
            f"{'FELL ' if r['fell'] else ''}{'never clicked ' if not r['clicked'] else ''}"
            f"{'follow dropped at %.1f s ' % r['dropped_at'] if r['dropped_at'] is not None else ''}"
            f"frames {r['frames']}, YOLO+app {r['loop_ms_mean']:.0f} ms a frame")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("scenes", nargs="*", default=list(SCENES))
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--dec11", action="store_true", help="6.25 Hz camera with 200 ms delay")
    timing.add_argument("--dec14", action="store_true", help="16 Hz, 60-80 ms picture age at control")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--device", default="mps", help="YOLO device: mps (the Mac's GPU) or cpu")
    p.add_argument("--record-run", action="store_true",
                   help="also save runs/sim_<scene>_s<seed>/ with labels from the truth")
    a = p.parse_args()
    global LATENCY
    if a.dec11:
        sw.CAMERA_FPS, LATENCY = crowd.FPS, crowd.DELAY
    elif a.dec14:
        sw.CAMERA_FPS, LATENCY = 16, 0.06  # 20 ms ticks, median picture age 70 ms on Dec 14
    osnet = OSNet(device="cpu")
    for name in a.scenes:
        t0 = time.time()
        run_dir = ROOT / "runs" / f"sim_{name}_s{a.seed}" if a.record_run else None
        r = run(name, a.seed, record=not a.no_video, device=a.device, run_dir=run_dir, osnet=osnet)
        print(line(r) + f"  [{time.time() - t0:.0f} s]" + (f"\n    {r['video']}" if r["video"] else ""), flush=True)


if __name__ == "__main__":
    main()
