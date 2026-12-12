"""Click a person in the browser and the robot follows them.

Runs on the Jetson:
    ~/carlab/.venv/bin/python ~/carlab/jetson/follow_person.py [--dry-run]
then open http://<jetson tailscale ip>:8000 on the laptop, click a person,
press Follow. Stop (or the space bar) stops the robot at once. --dry-run
opens no robot and prints the commands it would send.

Every processed frame gets a number. The page fetches one frame at a time
from /frame (X-Frame-Id header) and sends clicks with the number of the frame
it was showing; the last few seconds of track boxes are kept, so a click lands
on the person who was under the mouse even after the tracker has moved on.
The click locks onto that person (target_lock.py), not the tracker's number
for them, which changes when they come close, split into two legs, or step
out of view and back.

Only the main loop sends drive commands, once per processed frame. While
Follow is on it keeps sending, (0, 0) once the speed has ramped down with the
person out of view, so a key press on the remote always latches the robot
and turns Follow off. Follow also turns off when the robot's link drops or
the page stops polling /status. With Follow off nothing is sent (the firmware
holds still 0.3 s after the last command).

Two controllers:
    --controller direct     today's FollowController on the camera's box (default)
    --controller stack      the following-and-search stack (stack.py): the LD19's
                            legs give the distance, a Kalman filter keeps the
                            person while hidden, the map, A* and RMPs drive round
                            obstacles, and frontier search looks for them when
                            lost. --condition 2-5 picks how much of it runs (the
                            plan's evaluation conditions); without the LD19 it
                            falls back to condition 2.
Either way the LD19 (if plugged in) and the wheel odometry feed the top-down
view on the page (/world, /topdown), and the camera's bearing is corrected by
the camera-to-LiDAR calibration (camera_lidar_calib.py) when it's saved.

--voice lets voice.py pick people by shirt colour and ask what's going on
(/voice/follow, /voice/facts). The page's rules stay: it must be open, and
its Stop works as before.
"""
import argparse
import csv
import json
import signal
import statistics
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import math

import cv2
import numpy as np
from ultralytics import YOLO

import geometry
import target_lock
import topdown
from camera import Camera, frame_stats, set_exposure, tailscale_ip
from camera_lidar_calib import CameraLidarCalib
from follow import FollowController, Target
from goals import GoalSelector
from link import COLUMNS as LINK_COLUMNS, RobotLink
from odometry import TICK, Odometry
from person import Sighting
from platform_info import platform_info
from record_run import tracked_boxes
from rmp import limit_speed
from robot_client import LATCHED, NO_MATCH, NO_ROBOT, NOBODY, PAGE_CLOSED, SEVERAL, STOPPED_SINCE, UNCLEAR
from run_files import FrameSaver, RunWriter
from shirts import COLOURS, ShirtVotes
from stack import Stack, StackConfig
from appearance import OSNet
from target_lock import TargetLock, whole_people
from world import Pose2D, wrap_angle

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"            # ~/carlab/models on the Jetson
LOGS = HERE.parent / "logs"                # ~/carlab/logs: one CSV row per processed frame
PAGE = HERE / "follow_page.html"
PERSON = 0                                 # COCO class id
CAMERA, WIDTH, HEIGHT = 0, 1280, 720       # /dev/video0, MJPEG 1280x720 @ 30 fps
HISTORY_S = 3.0                            # how long a shown frame stays clickable
MAX_DT = 0.2                               # s: longest step fed to the controller
RECONNECT_S = 2.0                          # how often to look for the robot when it's missing
PAGE_TIMEOUT_S = 3.0                       # Follow turns off this long after the page's last poll
DISTANCE_HOLD_S = 1.0                      # an unknown distance keeps the last known one this long
SHRUNK = 0.7                               # their box this much shorter than in the last second: a
                                           # part of them (no one moves that fast), keep the distance
SHRUNK_HOLD_S = 0.5                        # ... this long at most
AIM_SAMPLES, AIM_MIN_SAMPLES = 60, 15      # aim seen: median of the last 60 readings, once 15
WHOLE_PERSON_ASPECT = (2.8, 4.6)           # height / width of a box round a whole standing person
REST_TILT_S = 10.0                         # the tilt it stands at: average over about this long
STOP_REPEATS = 3
WHEEL_M_S_PER_COUNT = 1 / 62.7             # encoder counts per 5 ms tick, both wheels -> m/s (DRIVE_MM_S_TO_COUNTS)
# Per-frame log: the app's side, then the robot's newest telemetry.
LOG_COLUMNS = ["t", "frame", "people", "target", "x1", "y1", "x2", "y2", "bearing_deg",
               "distance_m", "distance_held", "tilt_deg", "lean_deg", "aim_seen_deg", "cmd_speed",
               "cmd_turn", "follow",
               "robot_state", "angle_x100", "encoder_left", "encoder_right", "velocity_pwm",
               "robot_cmd_speed", "latched", "battery_mv",
               # the stack's side (empty with --controller direct, except the pose)
               "pose_x", "pose_y", "pose_heading_deg", "goal", "goal_x", "goal_y",
               "est_x", "est_y", "est_seen", "hidden_by", "gate"]
# How long this frame's steps took (ms), and how old the picture was when its
# boxes came out (age_ms). ms_after: recording, drawing, the page's JPEG and
# the top-down view, all in the same loop.
TIMING_COLUMNS = ["ms_track", "ms_looks", "ms_scan", "ms_lock", "ms_stack", "ms_after", "age_ms"]
LOG_COLUMNS += TIMING_COLUMNS
STACK_LOST_S = 40.0                        # with the stack, TargetLock keeps their looks this long:
                                           # past the search's 30 s, so a person found again is known

VOICE_FOLLOW_DISTANCE = 1.0                # m, the gap with --voice: at 0.5 m the camera sees only legs
SIDES = ("left", "middle", "right")        # of the picture: as the robot sees it

GREEN, ORANGE, WHITE, BLACK = (0, 200, 0), (0, 140, 255), (255, 255, 255), (0, 0, 0)


def _plain(v):
    """v with numpy numbers and tuples made JSON's own (floats and lists)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (bool, str)) or v is None:
        return v
    return float(v)


def set_follow_distance(m):
    """The gap the stack keeps from the person, m (--follow-distance). The
    direct controller keeps FollowController.FOLLOW_DISTANCE: it judges distance
    from the camera alone, which a wrong --pitch throws off more further away."""
    GoalSelector.FOLLOW_DISTANCE = m


def set_voice_distance():
    """With --voice the direct controller keeps VOICE_FOLLOW_DISTANCE, so the
    camera still sees who it's talking to. --follow-distance stays the stack's."""
    FollowController.FOLLOW_DISTANCE = VOICE_FOLLOW_DISTANCE


class TickClock:
    """The robot's 5 ms tick count -> this computer's time.monotonic(), so the
    odometry's poses line up with the LiDAR's and the camera's times. Rows
    arrive in bursts, so the offset follows the earliest arrival (least
    delay), creeping up slowly to follow the two clocks' drift."""
    CREEP = 0.001

    def __init__(self):
        self.offset, self.last_tick = None, None

    def __call__(self, tick, now):
        o = now - tick * TICK
        if self.offset is None or o < self.offset or (self.last_tick is not None and tick < self.last_tick):
            self.offset = o
        else:
            self.offset += self.CREEP * (o - self.offset)
        self.last_tick = tick
        return tick * TICK + self.offset


class SessionRecorder:
    """--record: each follow session (Follow on to Follow off) saved as a run
    folder in run_files.py's format, as record_run.py writes them plus lock.csv
    (the box the app chose), so a slip can be watched (run_video.py) and
    scored (label_run.py, reid_compare.py). Only while following, so the
    always-on service doesn't fill the disk (about 60 MB a minute at 10 fps)."""

    def __init__(self, runs_dir, meta, telemetry_columns, quality=85):
        self.runs_dir, self.meta = Path(runs_dir), dict(meta)
        self.telemetry_columns, self.quality = list(telemetry_columns), quality
        self.writer = self.saver = None
        self.lock = threading.Lock()       # telemetry comes in on the link's thread

    @property
    def path(self):
        """The run being recorded, or None."""
        return self.writer.run if self.writer is not None else None

    def frame(self, frame_id, t, image, boxes, inference_ms, chosen_box, following):
        """One processed frame. boxes: [(track_id or None, box, conf), ...] as the
        tracker gave them; chosen_box: the app's box for the person, or None."""
        if following and self.writer is None:
            self._open(frame_id)
        elif not following and self.writer is not None:
            self.close()
        if self.writer is not None and self.saver.put(frame_id, image):
            self.writer.frame(frame_id, t, boxes, inference_ms)
            self.writer.lock(frame_id, chosen_box)

    def telemetry(self, t, row):
        with self.lock:
            if self.writer is not None:
                self.writer.telemetry(t, row)

    def _open(self, frame_id):
        # The frame number keeps two sessions started in the same second apart.
        name = f"follow_{time.strftime('%Y%m%d_%H%M%S')}_{frame_id}"
        meta = dict(self.meta, started=time.strftime("%Y-%m-%d %H:%M:%S"))
        with self.lock:
            self.writer = RunWriter(self.runs_dir / name, meta, telemetry_columns=self.telemetry_columns)
            self.saver = FrameSaver(self.writer.run, self.quality)
        print(f"Recording to {self.writer.run}", flush=True)

    def close(self):
        """Finish the run being recorded, if any: frames on disk, counts in meta.json."""
        with self.lock:
            writer, saver = self.writer, self.saver
            self.writer = self.saver = None
        if writer is None:
            return
        saver.close()
        writer.update_meta(frames=writer.frames, dropped_frames=saver.dropped,
                           telemetry_rows=writer.telemetry_rows)
        writer.close()
        print(f"Saved {writer.frames} frames ({saver.dropped} dropped) to {writer.run}", flush=True)


class Follower:
    """Selection, follow state and the robot link. One lock guards all of it,
    including every command sent, so commands never interleave."""

    def __init__(self, args):
        self.args = args
        self.lock = threading.RLock()      # voice_follow() picks and sets off in one go
        self.clock = time.monotonic        # the main loop's clock (its `now`); tests replace it
        self.controller = FollowController()
        self.follow = False
        # What tells people apart: OSNet looks of every box (appearance.OSNet;
        # main() makes it, tests may leave it out and pass looks themselves).
        self.appearance = getattr(args, "appearance", None)
        self.target = TargetLock()         # the person clicked, kept by how they look
        self.last_distance, self.last_distance_at = None, float("-inf")
        self.driven = 0.0                  # m the robot drove towards them since last_distance
        self.heights = deque()             # (time, height) of their box over the last second
        self.aim_samples = deque(maxlen=AIM_SAMPLES)   # camera tilt at rest, from whole people
        self.rest_tilt = None              # the firmware's angle standing still (its IMU sits crooked)
        self.history = deque()             # (frame_id, time, [(track_id, box, look), ...])
        self.shown = []                    # boxes to draw: (track_id, box, is_target)
        self.frame_w, self.frame_h = WIDTH, HEIGHT
        self.view = {"frame_id": 0, "people": 0, "seen": False, "box": None, "bearing_deg": None,
                     "distance_m": None, "distance_held": False, "command": None, "fps": 0.0,
                     "tilt_deg": 0.0, "lean_deg": 0.0, "aim_seen_deg": None}
        self.note = ""                     # last thing worth telling the page
        self.frame_id = 0                  # id of the frame being processed now
        self.link = None
        self.row_sink = None               # --record: SessionRecorder.telemetry(t, row)
        self.timing = {}                   # TIMING_COLUMNS of the frame being processed (ms)
        self.last_poll = 0.0               # when the page last asked for /status
        self.next_connect = 0.0
        self.link_error = None
        # Newest annotated JPEG, for /frame.
        self.jpeg, self.jpeg_id = None, 0
        self.jpeg_ready = threading.Condition()
        # The stack (--controller stack), odometry, LiDAR and top-down view.
        self.calib = getattr(args, "calib", None)          # CameraLidarCalib or None
        self.odo = Odometry()
        self.odo_lock = threading.Lock()                   # rows come in on the link's thread
        self.tick_clock = TickClock()
        self.lidar = getattr(args, "lidar", None)          # ld19.LD19 or None
        self.lidar_count = 0
        self.stack = None
        if getattr(args, "controller", "direct") == "stack":
            self.stack = Stack(StackConfig(
                condition=args.condition if self.lidar is not None else 2,
                lidar_height=args.lidar_height, level_pitch=math.radians(args.level_pitch),
                lidar_offset=(args.lidar_x, 0.0),
                gate_limits={"scan": 0.35, "telemetry": 0.10}))
        self.feed = topdown.Feed(record_to=getattr(args, "topdown_log", None))
        # --voice: everyone's shirt colour, to pick someone by; None without it.
        self.shirts = ShirtVotes() if getattr(args, "voice", False) else None
        self.shirt = None                  # the followed person's, as last seen
        self.follow_since = None
        self.stops = 0                     # times someone pressed Stop or Clear, or said stop

    # --- robot link -----------------------------------------------------

    def maybe_connect(self):
        """Look for the robot every RECONNECT_S while it's missing (main loop)."""
        if self.args.dry_run or self.link is not None or time.monotonic() < self.next_connect:
            return
        self.next_connect = time.monotonic() + RECONNECT_S
        try:
            link = RobotLink(port=self.args.port, on_row=self._on_row)
        except Exception as e:             # no robot, no driver, port busy
            if str(e) != self.link_error:
                print(f"No robot: {e}", flush=True)
                self.link_error = str(e)
            return
        with self.lock:
            self.link, self.link_error = link, None
            self.rest_tilt = None          # a new KEY1 start can stand at another angle
        print(f"Robot connected on {link.port.port}", flush=True)

    def _on_row(self, row):
        """Every telemetry row (the link's reader thread): odometry, and the
        stack's telemetry watchdog."""
        now = self.clock()
        with self.odo_lock:
            self.odo.update(row, self.tick_clock(row["tick"], now))
        stack = self.stack
        if stack is not None and stack.gate is not None and "telemetry" in stack.gate.watchdog.limits:
            stack.gate.on_telemetry(row, now)
        sink = self.row_sink
        if sink is not None:
            sink(now, row)

    def pose(self, now):
        """The robot's pose now (odometry; standing at the origin without a robot)."""
        with self.odo_lock:
            if self.odo.history:
                p = self.odo.pose
                return Pose2D(t=now, x=p.x, y=p.y, heading=p.heading, v=p.v, omega=p.omega,
                              pitch=p.pitch)
        return Pose2D(t=now)

    def _pose_at(self, t):
        with self.odo_lock:
            return self.odo.pose_at(t)

    def _drop_link(self, error):
        print(f"Robot link lost: {error}", flush=True)
        try:
            self.link.close()
        except Exception:
            pass
        self.link, self.link_error = None, str(error)
        if self.follow:                    # never drive off by itself on reconnect
            self.follow = False
            self.controller.reset()
            self.note = "robot link lost: follow off"

    def _drive(self, speed, turn):
        """Send one command (caller holds the lock)."""
        if self.args.dry_run:
            print(f"dry-run frame {self.frame_id}: drive {speed:+.3f} m/s {turn:+.1f} deg/s",
                  flush=True)
        elif self.link is not None:
            try:
                self.link.drive(speed, turn)
            except OSError as e:
                self._drop_link(e)

    def _stop_robot(self):
        """Send stop a few times (caller holds the lock)."""
        if self.args.dry_run:
            print(f"dry-run frame {self.frame_id}: stop x{STOP_REPEATS}", flush=True)
            return
        for _ in range(STOP_REPEATS):
            if self.link is None:
                return
            try:
                self.link.stop()
            except OSError as e:
                self._drop_link(e)
                return
            time.sleep(0.02)

    def _telemetry(self):
        return self.link.latest if self.link is not None else None

    def _latched(self):
        return self.link is not None and self.link.locked_out

    def tilt(self):
        """The firmware's angle now, degrees, forward +; None unless it's balancing
        (no telemetry, motors not started yet, picked up, fallen over)."""
        with self.lock:
            row = self._telemetry()
            if not row or row.get("motors_off", 1):
                return None
            return row["angle_x100"] / 100

    @property
    def selected(self):
        return self.target.track_id

    # --- buttons (HTTP threads) -----------------------------------------

    def select(self, frame_id, x, y):
        with self.lock:
            entry = next((e for e in self.history if e[0] == frame_id), None)
            if entry is None:
                return {"track_id": self.selected,
                        "error": f"frame {frame_id} is not in the last {HISTORY_S:.0f} s"}
            people = whole_people(entry[2])        # not a leg inside someone's box
            track_id = geometry.pick_track([p[:2] for p in people], x, y, self.frame_w)
            if track_id is None:
                return {"track_id": self.selected, "error": "no person there"}
            self._lock_onto(people, track_id, entry[1])
            return {"track_id": track_id}

    def _lock_onto(self, people, track_id, seen_at):
        """Make track_id, one of people, the person to follow (caller holds the lock)."""
        if track_id == self.selected:
            return
        self.target.lock(next(p for p in people if p[0] == track_id), seen_at,
                         others=[p for p in people if p[0] != track_id])
        self.last_distance, self.last_distance_at = None, float("-inf")
        self.heights.clear()
        self.shirt = None
        if self.stack is not None:
            self.stack.reset()             # a new person: a fresh filter (and map)
        self.note = f"selected #{track_id}"

    def start_follow(self):
        with self.lock:
            if not self.target.locked:
                return {"follow": False, "error": "click a person first"}
            if not self.args.dry_run and self.link is None:
                return {"follow": False, "error": "no robot connected", "code": NO_ROBOT}
            if self._latched():
                return {"follow": False, "code": LATCHED,
                        "error": "robot latched by a key press: let go and try again"}
            if not self.follow:
                self.follow_since = self.clock()
                self.controller.reset()
                if self.stack is not None:
                    self.stack.nav.reset()
                    self.sent_speed = 0.0
                self.follow = True
                self.last_poll = self.clock()
                self.note = f"following #{self.selected}"
            return {"follow": True}

    def stop(self):
        with self.lock:
            self.follow = False
            self.controller.reset()
            if self.stack is not None:
                self.stack.nav.reset()
                self.sent_speed = 0.0
            self._stop_robot()
            self.view["command"] = None
            self.note = "stopped"
            self.stops += 1
            return {"follow": False, "stops": self.stops}

    def clear(self):
        """Forget the selection; a robot still moving ramps down (next frames)."""
        with self.lock:
            self.target.clear()
            self.follow = False
            self.stops += 1
            self.note = "selection cleared"
            return {"follow": False, "track_id": None}

    def clear_map(self):
        with self.lock:
            if self.follow or self.sent_speed != 0:
                return {"error": "Stop following before clearing the map."}
            if self.stack is None or self.stack.grid is None:
                return {"error": "No map is available yet."}
            self.stack.clear_map()
            self._publish_world(self.clock())
            return {"message": "Map cleared. Rebuilding from live scans."}

    # --- voice.py (HTTP threads, only with --voice) ---------------------

    def see_shirts(self, image, people, now):
        """One frame's shirt colours (main loop). people: as step()'s."""
        if self.shirts is None:
            return
        with self.lock:
            view = (self.args.hfov, self.args.cam_height, self.args.pitch - self.view["lean_deg"])
            self.shirts.update(image, whole_people(people), now, view)

    def pick(self, colour=None, side=None):
        """Lock onto the person in a colour shirt, or on a side of the picture, or
        both; with neither, the nearest. {"track_id": ...}, or {"code": why not}."""
        with self.lock:
            people, seen_at = [], None
            if self.history:
                _, seen_at, boxes = self.history[-1]
                people = sorted(whole_people(boxes), key=lambda p: p[1][0] + p[1][2])   # left to right
            if not people:
                return {"code": NOBODY}
            ids = [p[0] for p in people]
            if colour is not None:
                match = self.shirts.wearing(colour, ids)
                if not match:
                    unread = any(self.shirts.shares(i) is None for i in ids)
                    return {"code": UNCLEAR if unread else NO_MATCH}
                ids = [i for i in ids if i in match]
            if side is not None:
                ids = [ids[{"left": 0, "middle": len(ids) // 2, "right": -1}[side]]]
            elif colour is None:
                ids = [max(people, key=lambda p: p[1][3] - p[1][1])[0]]        # the tallest box: the nearest
            if len(ids) > 1:
                return {"code": SEVERAL, "matches": len(ids)}
            self._lock_onto(people, ids[0], seen_at)
            return {"track_id": ids[0]}

    def voice_follow(self, colour=None, side=None, stops=None):
        """pick(), then Follow, with no stop in between. Only while the page is open:
        it has the Stop button. stops: voice_facts()'s count when they said it. If
        there's been one since, the order is off: voice.py may have been trying for
        seconds, or a slow request may come in after the stop."""
        with self.lock:
            if stops is not None and stops != self.stops:
                return {"follow": False, "code": STOPPED_SINCE}
            if not self._page_open():
                return {"follow": False, "code": PAGE_CLOSED}
            picked = self.pick(colour, side)
            if "code" in picked:
                return {"follow": False, **picked}
            started = self.start_follow()
            started.pop("error", None)     # voice.py goes by the code
            return {**started, **picked}

    def _page_open(self):
        return self.clock() - self.last_poll <= PAGE_TIMEOUT_S

    def voice_facts(self):
        """What the robot sees and does, for voice.py to talk about. Unlike
        status(), asking doesn't count as the page being open."""
        with self.lock:
            now, v = self.clock(), self.view
            return {"following": self.follow, "locked": self.target.locked, "seen": v["seen"],
                    "people": len(whole_people(self.history[-1][2])) if self.history else 0,
                    "shirt": self.shirt, "distance_m": v["distance_m"], "bearing_deg": v["bearing_deg"],
                    "speed_m_s": v["command"][0] if v["command"] else 0.0,
                    "following_s": now - self.follow_since if self.follow else 0.0,
                    "unseen_s": now - self.target.seen_at if self.target.locked else None,
                    "page_open": self._page_open(), "stops": self.stops}

    # --- main loop ------------------------------------------------------

    def step(self, frame_id, now, people, frame_w, frame_h, dt, fps, tilt_deg=None, taken=None):
        """One processed frame: remember its boxes, work out the target, send a command.
        people: [(track_id, box, look), ...]. tilt_deg: the firmware's angle
        (forward +) when the picture was taken, or None; the lean is that minus
        the angle it stands at. taken: when the picture was taken (this clock),
        or None for now: the stack turns its bearings by how far the robot has
        turned since."""
        a = self.args
        with self.lock:
            self.frame_id, self.frame_w, self.frame_h = frame_id, frame_w, frame_h
            self.history.append((frame_id, now, people))
            while now - self.history[0][1] > HISTORY_S:
                self.history.popleft()

            t0 = time.perf_counter()
            if self.stack is not None:
                self._take_scan()
            t1 = time.perf_counter()
            was = self.target.track_id
            box = self.target.update(people, now)
            t2 = time.perf_counter()
            self.timing.update(ms_scan=1000 * (t1 - t0), ms_lock=1000 * (t2 - t1))
            if was is not None and not self.target.locked:
                self.note = f"lost #{was} for too long: click them again"
                self.follow = False
            if box is not None and self.shirts is not None:
                self.shirt = self.shirts.name(self.target.track_id) or self.shirt
            self.shown = ([(self.target.track_id, box, True)] if box is not None else []) + [
                (p[0], p[1], False) for p in whole_people(people) if p[0] not in self.target.members]
            bearing = distance = target = None
            held = False
            lean = self._lean(tilt_deg, dt)
            if box is not None:
                self._sample_aim(box, frame_w, frame_h, lean)
            pitch = a.pitch
            if box is not None:
                bearing = geometry.bearing_deg((box[0] + box[2]) / 2, frame_w, a.hfov)
                # Leaning forward tips the camera down by as much.
                distance = geometry.distance_m(box, frame_w, frame_h, a.hfov, a.cam_height,
                                               pitch - lean)
                closer = geometry.closer_than(box, frame_w, frame_h, a.hfov, a.cam_height,
                                              pitch - lean)
                age = now - self.last_distance_at
                kept = None if self.last_distance is None else self.last_distance - self.driven
                if closer is not None:
                    # Feet below the picture give only an upper bound. Brake
                    # unless even that bound puts the person inside the gap.
                    self.last_distance = None
                    self.last_distance_at = float("-inf")
                    if closer < FollowController.FOLLOW_DISTANCE:
                        distance = closer
                elif self._shrunk(box, now) and age <= SHRUNK_HOLD_S:
                    distance, held = kept, True   # only part of them boxed
                elif distance is not None:
                    self.last_distance, self.last_distance_at, self.driven = distance, now, 0.0
                elif age <= DISTANCE_HOLD_S:
                    distance, held = kept, True   # a moment without one: carry on
                # Distance unknown for longer: turn towards them without driving.
                target = Target(bearing, distance if distance is not None
                                else FollowController.FOLLOW_DISTANCE)

            if self.follow and self._latched():
                self.follow = False        # a person on the remote wins; go quiet so the latch clears
                self.controller.reset()
                self.note = "key press on the remote: follow off"
            if self.follow and now - self.last_poll > PAGE_TIMEOUT_S:
                self.follow = False        # page closed or unreachable: its Stop button is gone
                self.note = "page stopped polling: follow off"

            t3 = time.perf_counter()
            if self.stack is not None:
                command = self._stack_step(now, dt, box, distance, people, frame_w, taken)
                self.timing["ms_stack"] = 1000 * (time.perf_counter() - t3)
            else:
                if not self.follow:
                    target = None          # ramp down whatever is left (after Clear)
                command = None
                if self.follow or self.controller.speed != 0:
                    command = self.controller.update(target, dt)
                    self._drive(*command)
            self.driven += (self.controller.speed if self.stack is None else self.sent_speed) * dt
            self.view = {"frame_id": frame_id, "people": len(self.shown), "seen": box is not None,
                         "box": box, "bearing_deg": bearing, "distance_m": distance,
                         "distance_held": held, "command": command, "fps": fps,
                         "tilt_deg": tilt_deg, "lean_deg": lean, "aim_seen_deg": self.aim_seen(),
                         "controller": "direct" if self.stack is None else f"stack {self.stack.cfg.condition}",
                         "stack_status": None if self.stack is None else self.stack.status}

    # --- the stack (--controller stack) ----------------------------------

    sent_speed = 0.0                       # m/s last sent by the stack path

    def _take_scan(self):
        """Hand a new LD19 turn to the stack (main loop, lock held)."""
        lidar = self.lidar
        if lidar is None or lidar.scans == self.lidar_count or lidar.latest is None:
            return
        self.lidar_count = lidar.scans
        self.stack.on_scan(lidar.latest, pose_at=self._pose_at)

    def _robot_bearing(self, box, distance, frame_w):
        """Box -> direction from the axle (rad, robot frame), through the
        camera-to-LiDAR calibration when there is one."""
        cx = (box[0] + box[2]) / 2
        if self.calib is not None:
            return self.calib.robot_bearing(self.calib.camera_bearing(cx, frame_w), distance)
        return math.radians(geometry.bearing_deg(cx, frame_w, self.args.hfov))

    def _turned_since(self, taken, now):
        """How far (rad, left +) the robot has turned between taken and now, by
        odometry; 0 without a time or a pose history."""
        if taken is None or taken >= now:
            return 0.0
        then = self._pose_at(taken)
        if then is None:
            return 0.0
        return wrap_angle(self.pose(now).heading - then.heading)

    def _stack_step(self, now, dt, box, distance, people, frame_w, taken=None):
        """One frame through the stack (caller holds the lock). Returns the
        command sent, or None.

        Bearings are measured in the picture, taken a moment ago; the stack
        places them with the robot's pose now. While the robot turns, that
        drags their estimate along with the turn (at 120 deg/s and 0.1 s, 12
        deg), the goal follows, and it spins away from them (seen on the robot
        2026-12-11). So each bearing is turned back by the turn since."""
        a = self.args
        turned = self._turned_since(taken, now)
        target = None
        if box is not None:
            # The direction to the box carrying them, not to the union of
            # their parts, which can take in someone stepping out from behind.
            target = Sighting(self._robot_bearing(self.target.carrier or box, distance, frame_w) - turned,
                              distance, self.target.track_id, None)
        others = []
        for tid, obox, _ in whole_people(people):
            if tid in self.target.members:
                continue
            d = geometry.distance_m(obox, frame_w, self.frame_h, a.hfov, a.cam_height, a.pitch)
            others.append(Sighting(self._robot_bearing(obox, d, frame_w) - turned, d, tid, None))
        if not self.target.locked:
            target = None
        cmd = self.stack.update(now, self.pose(now), dt, frame=True, target=target, others=others)
        if self.stack.selector.mode == "stop" and self.follow:
            self.note = "searched too long: stopped. Click them again"
        if self.follow:
            self.sent_speed = cmd.speed_mps
            self._drive(cmd.speed_mps, cmd.turn_dps)
            return cmd.speed_mps, cmd.turn_dps
        # Follow off: ramp down whatever speed is left, as the direct path does.
        self.stack.nav.speed = self.sent_speed
        if self.sent_speed == 0:
            return None
        self.sent_speed = limit_speed(self.sent_speed, 0.0, dt, FollowController.ACCEL,
                                      FollowController.BRAKE)
        self.stack.nav.speed = self.sent_speed
        self._drive(self.sent_speed, 0.0)
        return self.sent_speed, 0.0

    def publish_world(self, now):
        """The top-down view's snapshot for this frame (main loop)."""
        with self.lock:
            self._publish_world(now)

    def _publish_world(self, now):
        """Publish in the same order as map updates (caller holds the lock)."""
        st = self.stack
        pose = self.pose(now)
        if st is not None:
            snap = topdown.snapshot(t=now, pose=pose, scan=st.scan, grid=st.grid,
                                    person=st.estimate, goal=st.goal, route=st.route,
                                    people=st.others, status=st.status)
            snap["nav"] = _plain(st.nav.last)  # what pushed the robot: goal, walls, people, facing
        else:
            scan = self.lidar.latest if self.lidar is not None else None
            snap = topdown.snapshot(t=now, pose=pose, scan=scan,
                                    status="direct following" + (" (no LiDAR)" if scan is None else ""))
        self.feed.publish(snap)

    def _shrunk(self, box, now):
        """Their box is much shorter than at any time in the last second."""
        while self.heights and now - self.heights[0][0] > DISTANCE_HOLD_S:
            self.heights.popleft()
        h = box[3] - box[1]
        tallest = max((height for _, height in self.heights), default=h)
        self.heights.append((now, h))
        return h < SHRUNK * tallest

    def _lean(self, tilt_deg, dt):
        """How far the robot leans forward from how it stands (degrees); the
        angle it stands at is learnt afresh each time it starts balancing."""
        if tilt_deg is None:
            self.rest_tilt = None
            return 0.0
        if abs(tilt_deg) < 20:
            if self.rest_tilt is None:
                self.rest_tilt = tilt_deg
            else:
                self.rest_tilt += (tilt_deg - self.rest_tilt) * min(dt / REST_TILT_S, 1.0)
        return tilt_deg - (self.rest_tilt or 0.0)

    def _sample_aim(self, box, frame_w, frame_h, lean):
        """The camera's aim at rest, from a box round a whole standing person,
        for the page (aim_seen()). Only a guide: a box round one leg is shaped
        like a person twice as far away."""
        w, h = box[2] - box[0], box[3] - box[1]
        if w <= 0 or not WHOLE_PERSON_ASPECT[0] <= h / w <= WHOLE_PERSON_ASPECT[1]:
            return
        now_aim = geometry.implied_pitch(box, frame_w, frame_h, self.args.hfov, self.args.cam_height)
        if now_aim is not None:
            self.aim_samples.append(now_aim + lean)         # leaning forward tipped it down

    def aim_seen(self):
        """The camera's tilt at rest (degrees, nose up +) the person's box says,
        once there are enough readings: stand 2-3 m away, all of you in view,
        and pass it as --pitch."""
        if len(self.aim_samples) < AIM_MIN_SAMPLES:
            return None
        return statistics.median(self.aim_samples)

    def log_row(self, now):
        """This frame for the CSV log (LOG_COLUMNS)."""
        with self.lock:
            v, row = self.view, self._telemetry() or {}
            box = v["box"] or (None,) * 4
            cmd = v["command"] or (None, None)
            return [f"{now:.3f}", v["frame_id"], v["people"], self.selected, *box,
                    v["bearing_deg"], v["distance_m"], int(v["distance_held"]), v["tilt_deg"],
                    v["lean_deg"], v["aim_seen_deg"], *cmd, int(self.follow), row.get("state"), row.get("angle_x100"),
                    row.get("encoder_left"), row.get("encoder_right"), row.get("velocity_pwm"),
                    row.get("cmd_speed"), row.get("latched"), row.get("battery_mv"),
                    *self._stack_log(now),
                    *(None if self.timing.get(k) is None else f"{self.timing[k]:.1f}"
                      for k in TIMING_COLUMNS)]

    def _stack_log(self, now):
        """The stack's columns of the log (caller holds the lock)."""
        p = self.pose(now)
        out = [f"{p.x:.3f}", f"{p.y:.3f}", f"{math.degrees(p.heading):.1f}"]
        st = self.stack
        if st is None:
            return out + [None] * 8
        g, e = st.goal, st.estimate
        out += [g.kind if g else None, f"{g.x:.3f}" if g else None, f"{g.y:.3f}" if g else None]
        out += [f"{e.xy[0]:.3f}" if e else None, f"{e.xy[1]:.3f}" if e else None,
                int(e.seen) if e else None, e.hidden_by if e else None, ";".join(st.reasons) or None]
        return out

    def status(self):
        with self.lock:
            self.last_poll = self.clock()
            row = self._telemetry()
            if self.args.dry_run:
                link = "dry-run"
            elif self.link is not None:
                link = "connected"
            else:
                link = "no robot"
            out = dict(self.view)
            out.update(selected=self.selected, follow=self.follow, link=link,
                       link_error=self.link_error, note=self.note,
                       battery_v=row["battery_mv"] / 1000 if row else None,
                       latched=bool(row["latched"]) if row and "latched" in row else None,
                       robot_state=row["state"] if row else None,
                       wheels_m_s=(row["encoder_left"] + row["encoder_right"]) * WHEEL_M_S_PER_COUNT
                       if row else None)
            return out

    def shutdown(self):
        with self.lock:
            self.follow = False
            self._stop_robot()
            if self.link is not None:
                self.link.close()
                self.link = None
            if self.lidar is not None:
                self.lidar.close()
                self.lidar = None
            self.feed.close()

    # --- pictures -------------------------------------------------------

    def publish(self, frame_id, jpeg):
        with self.jpeg_ready:
            self.jpeg, self.jpeg_id = jpeg, frame_id
            self.jpeg_ready.notify_all()

    def frame_after(self, after):
        """Newest JPEG; with after set, wait up to 1 s for one newer than that id."""
        with self.jpeg_ready:
            if after is not None:
                self.jpeg_ready.wait_for(lambda: self.jpeg_id > after, timeout=1.0)
            return self.jpeg, self.jpeg_id


def draw(image, shown, view, follow):
    """shown: (track_id, box, is_target) from Follower.step()."""
    for track_id, (x1, y1, x2, y2), chosen in shown:
        colour = ORANGE if chosen else GREEN
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, colour, 5 if chosen else 2)
        label = f"#{track_id}" + (" FOLLOW" if chosen and follow else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        top = max(p1[1], th + 10)
        cv2.rectangle(image, (p1[0], top - th - 10), (p1[0] + tw + 10, top), colour, -1)
        cv2.putText(image, label, (p1[0] + 5, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    BLACK, 2, cv2.LINE_AA)
    text = f"{view['fps']:4.1f} fps  {len(shown)} people  follow {'ON' if follow else 'off'}"
    if view["command"] is not None:
        text += "  cmd {:+.2f} m/s {:+.0f} deg/s".format(*view["command"])
    for colour, thickness in ((BLACK, 4), (WHITE, 2)):          # outlined, readable anywhere
        cv2.putText(image, text, (10, image.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    colour, thickness, cv2.LINE_AA)
    return image


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, content_type, headers=()):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                served = topdown.serve(url.path, url.query, app.feed, can_save_map=True)
                if served:
                    self._send(*served)
                elif url.path == "/":
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/frame":
                    after = parse_qs(url.query).get("after")
                    jpeg, frame_id = app.frame_after(int(after[0]) if after else None)
                    if jpeg is None:
                        self._json({"error": "no picture yet"}, 503)
                    elif after and frame_id <= int(after[0]):
                        self.send_response(204)          # nothing newer yet: ask again
                        self.send_header("X-Frame-Id", str(frame_id))
                        self.end_headers()
                    else:
                        self._send(200, jpeg, "image/jpeg", [("X-Frame-Id", str(frame_id))])
                elif url.path == "/status":
                    self._json(app.status())
                elif url.path == "/voice/facts" and app.shirts is not None:
                    self._json(app.voice_facts())
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass                                     # browser tab closed
            except ValueError:
                self._json({"error": "bad request"}, 400)

        def do_POST(self):
            path = urlsplit(self.path).path
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if path == "/select":
                    req = json.loads(body)
                    self._json(app.select(int(req["frame_id"]), float(req["x"]), float(req["y"])))
                elif path == "/follow":
                    self._json(app.start_follow())
                elif path == "/stop":
                    self._json(app.stop())
                elif path == "/clear":
                    self._json(app.clear())
                elif path == "/voice/follow" and app.shirts is not None:
                    if self.headers.get_content_type() != "application/json":
                        self._json({"error": "Expected a JSON request."}, 415)
                        return
                    req = json.loads(body)
                    colour, side, stops = req.get("colour"), req.get("side"), req.get("stops")
                    if colour not in (None, *COLOURS) or side not in (None, *SIDES):
                        self._json({"error": f"colour: one of {COLOURS}; side: one of {SIDES}"}, 400)
                        return
                    self._json(app.voice_follow(colour, side, stops))
                elif path == "/clear-map":
                    if self.headers.get_content_type() != "application/json":
                        self._json({"error": "Expected a JSON request."}, 415)
                        return
                    result = app.clear_map()
                    self._json(result, 409 if "error" in result else 200)
                elif path == "/save-map":
                    if self.headers.get_content_type() != "application/json":
                        self._json({"error": "Expected a JSON request."}, 415)
                        return
                    try:
                        saved = app.feed.save_map(app.args.map_dir)
                    except OSError as e:
                        self._json({"error": f"Could not save the map. {e.strerror}"}, 500)
                    else:
                        if saved is None:
                            self._json({"error": "No map is available yet."}, 409)
                        else:
                            self._json({"path": str(saved)}, 201)
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, KeyError, TypeError):
                self._json({"error": "send JSON {frame_id, x, y}"}, 400)

        def log_message(self, *args):                    # keep the log for commands
            pass

    return Handler


def track_boxes(result):
    """[(track_id, (x1, y1, x2, y2)), ...] for the tracked people in one result."""
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    return [(int(i), tuple(float(v) for v in box))
            for i, box in zip(boxes.id.tolist(), boxes.xyxy.tolist())]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="no robot: print the commands instead of sending them")
    parser.add_argument("--port", default=None, help="robot serial port (default: find it)")
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--host", default=None, help="address to serve on (default: Tailscale IP)")
    parser.add_argument("--model", default=str(MODELS / "yolo26n.pt"))
    parser.add_argument("--tracker", default=str(HERE / "botsort_reid.yaml"),
                        help="tracker config; botsort.yaml = ultralytics' own, without ReID")
    parser.add_argument("--hfov", type=float, default=geometry.HFOV_DEG,
                        help="camera horizontal field of view, degrees")
    parser.add_argument("--cam-height", type=float, default=geometry.CAM_HEIGHT_M,
                        help="lens height above the floor, metres")
    parser.add_argument("--pitch", type=float, default=geometry.CAM_PITCH_DEG,
                        help="camera tilt standing still, degrees, nose up positive (the page's "
                             "'aim seen' with you 2-3 m away, all of you in view)")
    parser.add_argument("--controller", choices=("direct", "stack"), default="direct",
                        help="direct: today's FollowController; stack: the following-and-search stack")
    parser.add_argument("--condition", type=int, choices=(2, 3, 4, 5), default=5,
                        help="with --controller stack: 2 predictive, 3 + obstacles, 4 + simple search, "
                             "5 + frontier search (the plan's evaluation conditions)")
    parser.add_argument("--no-lidar", action="store_true", help="don't look for the LD19")
    parser.add_argument("--lidar-port", default=None, help="LD19 serial port (default: find it)")
    parser.add_argument("--lidar-mount", type=float, default=-90.0,
                        help="where the LD19's arrow points, degrees left of straight ahead "
                             "(-90, the arrow points right: seen on the robot, 2026-12-06)")
    parser.add_argument("--lidar-height", type=float, default=0.30,
                        help="MEASURE: LD19 scan plane above the floor, metres")
    parser.add_argument("--lidar-x", type=float, default=0.0,
                        help="MEASURE: LD19 ahead of the axle centre, metres")
    parser.add_argument("--level-pitch", type=float, default=0.0,
                        help="MEASURE: the firmware's angle (deg) at which the scan plane is level")
    parser.add_argument("--calib", default=str(HERE.parent / "calib" / "camera_lidar.json"),
                        help="camera-to-LiDAR calibration (camera_lidar_calib.py); used if it exists")
    parser.add_argument("--follow-distance", type=float, default=GoalSelector.FOLLOW_DISTANCE,
                        help="m, the gap the stack keeps from the person (closer than ~0.8 m only legs show)")
    parser.add_argument("--exposure-ms", type=float, default=6.0,
                        help="fixed camera exposure, ms, against motion blur (0: the camera's auto "
                             "exposure, which blurs when the robot moves). GUESS: tune by the logged brightness")
    parser.add_argument("--gain", type=int, default=50,
                        help="camera gain (0-100) with a fixed exposure. GUESS: tune by the logged brightness")
    parser.add_argument("--mains-hz", type=int, choices=(50, 60), default=60,
                        help="mains frequency, so lights don't flicker in the picture (US: 60)")
    parser.add_argument("--record", action="store_true",
                        help="save each follow session (pictures, every box, the chosen box, "
                             "telemetry) under --runs; run_video.py draws one")
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs",
                        help="where --record saves its runs")
    parser.add_argument("--record-world", action="store_true",
                        help="save every top-down snapshot to logs/topdown_*.jsonl")
    parser.add_argument("--voice", action="store_true",
                        help="let voice.py pick people by shirt colour; the direct controller "
                             f"then keeps {VOICE_FOLLOW_DISTANCE:g} m, not {FollowController.FOLLOW_DISTANCE:g}")
    parser.add_argument("--map-dir", type=Path, default=LOGS / "maps",
                        help="where the web viewer saves individual maps")
    args = parser.parse_args()
    set_follow_distance(args.follow_distance)
    if args.voice:
        set_voice_distance()
    try:
        args.appearance = OSNet()
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    print(f"Looks: OSNet-AIN x1.0 on {args.appearance.device}", flush=True)
    args.calib = CameraLidarCalib.load(args.calib)
    if args.calib is not None:
        print(f"Camera-to-LiDAR calibration: yaw {math.degrees(args.calib.cam_yaw):+.1f} deg, "
              f"field of view {args.calib.hfov_deg:.0f} deg", flush=True)
    args.lidar = None
    if not args.no_lidar:
        try:
            from ld19 import LD19
            args.lidar = LD19(port=args.lidar_port, mount_angle=math.radians(args.lidar_mount))
            print(f"LD19 on {args.lidar.port.port}", flush=True)
        except Exception as e:             # not plugged in, no driver, no pyserial
            print(f"No LiDAR: {e}", flush=True)
    if args.controller == "stack":
        target_lock.LOST_S = STACK_LOST_S
        if args.lidar is None and args.condition > 2:
            print("No LiDAR: the stack runs as condition 2 (predictive following, no map)", flush=True)
    args.topdown_log = None
    if args.record_world:
        LOGS.mkdir(exist_ok=True)
        args.topdown_log = LOGS / time.strftime("topdown_%Y%m%d_%H%M%S.jsonl")
        print(f"Recording the top-down view to {args.topdown_log} (topdown_replay.py plays it)", flush=True)

    # Started in the background, SIGINT may be ignored: make both it and SIGTERM
    # end the loop through the same path as Ctrl-C, which stops the robot.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    model = YOLO(args.model)
    app = Follower(args)
    app.maybe_connect()
    camera = Camera(CAMERA, WIDTH, HEIGHT)
    set_exposure(CAMERA, args.exposure_ms or None, args.gain, args.mains_hz)
    print(f"Camera: exposure {f'{args.exposure_ms:g} ms, gain {args.gain}' if args.exposure_ms else 'auto'}, "
          f"mains {args.mains_hz} Hz", flush=True)
    rec = None
    if args.record:
        rec = SessionRecorder(args.runs, {
            "recorded_by": "follow_person.py --record", "frame_size": [WIDTH, HEIGHT],
            "camera": CAMERA, "model": args.model, "tracker": args.tracker, "look": "osnet",
            "controller": args.controller, "condition": args.condition,
            "platform": platform_info()}, LINK_COLUMNS)
        app.row_sink = rec.telemetry
        print(f"Recording each follow session under {args.runs}", flush=True)
    host = args.host or tailscale_ip()
    server = ThreadingHTTPServer((host, args.http_port), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Open http://{host}:{args.http_port} (Ctrl-C to stop)"
          + ("  [dry run: no robot]" if args.dry_run else ""), flush=True)
    LOGS.mkdir(exist_ok=True)
    log_path = LOGS / time.strftime("follow_%Y%m%d_%H%M%S.csv")
    log_file = open(log_path, "w", newline="", buffering=1)
    log = csv.writer(log_file)
    log.writerow(LOG_COLUMNS)
    print(f"Logging every frame to {log_path}", flush=True)

    try:
        last_count, frame_id, fps = 0, 0, 0.0
        last_t = last_print = time.monotonic()
        while True:
            app.maybe_connect()
            frame, count, taken = camera.latest_taken()
            if frame is None or count == last_count:
                time.sleep(0.002)
                continue
            last_count = count
            tilt = app.tilt()                  # the lean as the picture was taken, near enough
            t0 = time.perf_counter()
            result = model.track(frame, persist=True, classes=[PERSON], tracker=args.tracker,
                                 device=0, verbose=False)[0]
            t1 = time.perf_counter()
            now = time.monotonic()
            dt = min(now - last_t, MAX_DT)
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-3)
            last_t = now
            frame_id += 1
            boxes = track_boxes(result)
            looks = app.appearance.looks(frame, [b for _, b in boxes])
            people = [(i, b, lk) for (i, b), lk in zip(boxes, looks)]
            app.see_shirts(frame, people, now)         # in ms_looks; does nothing without --voice
            t2 = time.perf_counter()
            app.step(frame_id, now, people, frame.shape[1], frame.shape[0], dt, fps, tilt, taken=taken)
            t3 = time.perf_counter()

            with app.lock:
                selected, follow, view, shown = app.selected, app.follow, dict(app.view), app.shown
            if rec is not None:
                rec.frame(frame_id, now, frame, tracked_boxes(result), result.speed["inference"],
                          view["box"], follow)
            image = draw(frame.copy(), shown, view, follow)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                app.publish(frame_id, jpeg.tobytes())
            app.publish_world(now)
            app.timing.update(ms_track=1000 * (t1 - t0), ms_looks=1000 * (t2 - t1),
                              ms_after=1000 * (time.perf_counter() - t3),
                              age_ms=None if taken is None else 1000 * (now - taken))
            log.writerow(app.log_row(now))
            if now - last_print > 5:
                brightness, sharpness = frame_stats(frame)
                print(f"{fps:.1f} fps, {len(shown)} people, inference "
                      f"{result.speed['inference']:.0f} ms, selected {selected}, "
                      f"follow {'on' if follow else 'off'}, brightness {brightness:.0f}, "
                      f"sharpness {sharpness:.0f}", flush=True)
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            rec.close()
        app.shutdown()
        log_file.close()
        print("Stopped", flush=True)


if __name__ == "__main__":
    main()
