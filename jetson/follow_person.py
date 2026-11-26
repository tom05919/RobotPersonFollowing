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

Only the main loop sends drive commands, once per processed frame. While
Follow is on it keeps sending, (0, 0) once the speed has ramped down with the
person out of view, so a key press on the remote always latches the robot
and turns Follow off. Follow also turns off when the robot's link drops or
the page stops polling /status. With Follow off nothing is sent (the firmware
holds still 0.3 s after the last command).
"""
import argparse
import json
import signal
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
from ultralytics import YOLO

import geometry
from camera import Camera, tailscale_ip
from follow import FollowController, Target
from link import RobotLink

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"            # ~/carlab/models on the Jetson
PAGE = HERE / "follow_page.html"
PERSON = 0                                 # COCO class id
CAMERA, WIDTH, HEIGHT = 0, 1280, 720       # /dev/video0, MJPEG 1280x720 @ 30 fps
HISTORY_S = 3.0                            # how long a shown frame stays clickable
MAX_DT = 0.2                               # s: longest step fed to the controller
RECONNECT_S = 2.0                          # how often to look for the robot when it's missing
PAGE_TIMEOUT_S = 3.0                       # Follow turns off this long after the page's last poll
STOP_REPEATS = 3

GREEN, ORANGE, WHITE, BLACK = (0, 200, 0), (0, 140, 255), (255, 255, 255), (0, 0, 0)


class Follower:
    """Selection, follow state and the robot link. One lock guards all of it,
    including every command sent, so commands never interleave."""

    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.controller = FollowController()
        self.follow = False
        self.selected = None               # track id
        self.history = deque()             # (frame_id, time, [(track_id, box), ...])
        self.frame_w, self.frame_h = WIDTH, HEIGHT
        self.view = {"frame_id": 0, "people": 0, "seen": False, "bearing_deg": None,
                     "distance_m": None, "command": None, "fps": 0.0}
        self.note = ""                     # last thing worth telling the page
        self.frame_id = 0                  # id of the frame being processed now
        self.link = None
        self.last_poll = 0.0               # when the page last asked for /status
        self.next_connect = 0.0
        self.link_error = None
        # Newest annotated JPEG, for /frame.
        self.jpeg, self.jpeg_id = None, 0
        self.jpeg_ready = threading.Condition()

    # --- robot link -----------------------------------------------------

    def maybe_connect(self):
        """Look for the robot every RECONNECT_S while it's missing (main loop)."""
        if self.args.dry_run or self.link is not None or time.monotonic() < self.next_connect:
            return
        self.next_connect = time.monotonic() + RECONNECT_S
        try:
            link = RobotLink(port=self.args.port)
        except Exception as e:             # no robot, no driver, port busy
            if str(e) != self.link_error:
                print(f"No robot: {e}", flush=True)
                self.link_error = str(e)
            return
        with self.lock:
            self.link, self.link_error = link, None
        print(f"Robot connected on {link.port.port}", flush=True)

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

    # --- buttons (HTTP threads) -----------------------------------------

    def select(self, frame_id, x, y):
        with self.lock:
            entry = next((e for e in self.history if e[0] == frame_id), None)
            if entry is None:
                return {"track_id": self.selected,
                        "error": f"frame {frame_id} is not in the last {HISTORY_S:.0f} s"}
            track_id = geometry.pick_track(entry[2], x, y, self.frame_w)
            if track_id is None:
                return {"track_id": self.selected, "error": "no person there"}
            if track_id != self.selected:
                self.selected = track_id
                self.note = f"selected #{track_id}"
            return {"track_id": track_id}

    def start_follow(self):
        with self.lock:
            if self.selected is None:
                return {"follow": False, "error": "click a person first"}
            if not self.args.dry_run and self.link is None:
                return {"follow": False, "error": "no robot connected"}
            if self._latched():
                return {"follow": False,
                        "error": "robot latched by a key press: let go and try again"}
            if not self.follow:
                self.controller.reset()
                self.follow = True
                self.last_poll = time.monotonic()
                self.note = f"following #{self.selected}"
            return {"follow": True}

    def stop(self):
        with self.lock:
            self.follow = False
            self.controller.reset()
            self._stop_robot()
            self.view["command"] = None
            self.note = "stopped"
            return {"follow": False}

    def clear(self):
        """Forget the selection; a robot still moving ramps down (next frames)."""
        with self.lock:
            self.selected = None
            self.follow = False
            self.note = "selection cleared"
            return {"follow": False, "track_id": None}

    # --- main loop ------------------------------------------------------

    def step(self, frame_id, now, tracks, frame_w, frame_h, dt, fps):
        """One processed frame: remember its boxes, work out the target, send a command."""
        a = self.args
        with self.lock:
            self.frame_id, self.frame_w, self.frame_h = frame_id, frame_w, frame_h
            self.history.append((frame_id, now, tracks))
            while now - self.history[0][1] > HISTORY_S:
                self.history.popleft()

            box = dict(tracks).get(self.selected) if self.selected is not None else None
            bearing = distance = target = None
            if box is not None:
                bearing = geometry.bearing_deg((box[0] + box[2]) / 2, frame_w, a.hfov)
                distance = geometry.distance_m(box, frame_w, frame_h, a.hfov, a.cam_height,
                                               a.pitch)
                # Distance unknown (feet out of frame): turn towards them without driving.
                target = Target(bearing, distance if distance is not None
                                else FollowController.FOLLOW_DISTANCE)

            if self.follow and self._latched():
                self.follow = False        # a person on the remote wins; go quiet so the latch clears
                self.controller.reset()
                self.note = "key press on the remote: follow off"
            if self.follow and now - self.last_poll > PAGE_TIMEOUT_S:
                self.follow = False        # page closed or unreachable: its Stop button is gone
                self.note = "page stopped polling: follow off"

            if not self.follow:
                target = None              # ramp down whatever is left (after Clear)
            command = None
            if self.follow or self.controller.speed != 0:
                command = self.controller.update(target, dt)
                self._drive(*command)
            self.view = {"frame_id": frame_id, "people": len(tracks), "seen": box is not None,
                         "bearing_deg": bearing, "distance_m": distance,
                         "command": command, "fps": fps}

    def status(self):
        with self.lock:
            self.last_poll = time.monotonic()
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
                       robot_state=row["state"] if row else None)
            return out

    def shutdown(self):
        with self.lock:
            self.follow = False
            self._stop_robot()
            if self.link is not None:
                self.link.close()
                self.link = None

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


def draw(image, tracks, selected, view, follow):
    for track_id, (x1, y1, x2, y2) in tracks:
        chosen = track_id == selected
        colour = ORANGE if chosen else GREEN
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(image, p1, p2, colour, 5 if chosen else 2)
        label = f"#{track_id}" + (" FOLLOW" if chosen and follow else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        top = max(p1[1], th + 10)
        cv2.rectangle(image, (p1[0], top - th - 10), (p1[0] + tw + 10, top), colour, -1)
        cv2.putText(image, label, (p1[0] + 5, top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    BLACK, 2, cv2.LINE_AA)
    text = f"{view['fps']:4.1f} fps  {len(tracks)} people  follow {'ON' if follow else 'off'}"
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
                if url.path == "/":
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
                        help="camera tilt, degrees, nose up positive")
    args = parser.parse_args()

    # Started in the background, SIGINT may be ignored: make both it and SIGTERM
    # end the loop through the same path as Ctrl-C, which stops the robot.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    model = YOLO(args.model)
    app = Follower(args)
    app.maybe_connect()
    camera = Camera(CAMERA, WIDTH, HEIGHT)
    host = args.host or tailscale_ip()
    server = ThreadingHTTPServer((host, args.http_port), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Open http://{host}:{args.http_port} (Ctrl-C to stop)"
          + ("  [dry run: no robot]" if args.dry_run else ""), flush=True)

    try:
        last_count, frame_id, fps = 0, 0, 0.0
        last_t = last_print = time.monotonic()
        while True:
            app.maybe_connect()
            frame, count = camera.latest()
            if frame is None or count == last_count:
                time.sleep(0.002)
                continue
            last_count = count
            result = model.track(frame, persist=True, classes=[PERSON], tracker=args.tracker,
                                 device=0, verbose=False)[0]
            now = time.monotonic()
            dt = min(now - last_t, MAX_DT)
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-3)
            last_t = now
            frame_id += 1
            tracks = track_boxes(result)
            app.step(frame_id, now, tracks, frame.shape[1], frame.shape[0], dt, fps)

            with app.lock:
                selected, follow, view = app.selected, app.follow, dict(app.view)
            image = draw(frame.copy(), tracks, selected, view, follow)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                app.publish(frame_id, jpeg.tobytes())
            if now - last_print > 5:
                print(f"{fps:.1f} fps, {len(tracks)} people, inference "
                      f"{result.speed['inference']:.0f} ms, selected {selected}, "
                      f"follow {'on' if follow else 'off'}", flush=True)
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        print("Stopped", flush=True)


if __name__ == "__main__":
    main()
