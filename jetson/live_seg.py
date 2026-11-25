"""Live person segmentation from the robot's camera, viewed in a browser.

Runs on the Jetson:
    ~/carlab/.venv/bin/python ~/carlab/jetson/live_seg.py
then open http://<jetson tailscale ip>:8000 on the laptop. With --window it
shows the video in a window on the Jetson's own monitor instead (q quits).

The camera thread keeps only the newest frame, so the picture stays live
when the model is slower than the camera (old frames are dropped, not queued).
"""
import argparse
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
from ultralytics import YOLO

MODELS = Path(__file__).resolve().parent.parent / "models"   # ~/carlab/models on the Jetson
PERSON = 0                                                    # COCO class id

PAGE = b"""<!doctype html><title>Robot camera</title>
<style>body{margin:0;background:#111;display:grid;place-items:center;height:100vh}
img{max-width:100vw;max-height:100vh}</style><img src="/stream">"""


def tailscale_ip():
    """Serve on the Tailscale address only, so the camera isn't open to the whole Wi-Fi."""
    try:
        return subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True,
                              check=True).stdout.split()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "127.0.0.1"


class Camera:
    """Reads the USB camera in a thread and keeps the newest frame."""

    def __init__(self, index, width, height):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise SystemExit(f"Can't open camera /dev/video{index}")
        self.frame, self.count = None, 0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.count = frame, self.count + 1

    def latest(self):
        with self.lock:
            return self.frame, self.count


class Stream:
    """The newest annotated JPEG, handed to every browser that's watching."""

    def __init__(self):
        self.jpeg = None
        self.ready = threading.Condition()

    def publish(self, jpeg):
        with self.ready:
            self.jpeg = jpeg
            self.ready.notify_all()

    def wait(self):
        with self.ready:
            self.ready.wait(timeout=1.0)
            return self.jpeg


def make_handler(stream):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        jpeg = stream.wait()
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass                                  # browser tab closed
            else:
                self.send_error(404)

        def log_message(self, *args):                    # keep the terminal quiet
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=str(MODELS / "yolo26n-seg.pt"))
    parser.add_argument("--camera", type=int, default=0, help="N in /dev/videoN")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--all", action="store_true", help="show every class, not just people")
    parser.add_argument("--window", action="store_true",
                        help="show on the Jetson's monitor instead of serving to a browser")
    parser.add_argument("--host", default=None, help="address to serve on (default: Tailscale IP)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    model = YOLO(args.model)
    camera = Camera(args.camera, args.width, args.height)
    stream = Stream()
    if args.window:
        cv2.namedWindow("Robot camera", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Robot camera", args.width, args.height)
        print("Showing on the monitor (q in the window or Ctrl-C to stop)", flush=True)
    else:
        host = args.host or tailscale_ip()
        server = ThreadingHTTPServer((host, args.port), make_handler(stream))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Open http://{host}:{args.port} (Ctrl-C to stop)", flush=True)

    classes = None if args.all else [PERSON]
    last_count, fps = 0, 0.0
    last_frame = last_print = time.monotonic()
    while True:
        frame, count = camera.latest()
        if frame is None or count == last_count:
            time.sleep(0.002)
            continue
        last_count = count
        result = model.predict(frame, device=0, classes=classes, verbose=False)[0]
        image = result.plot()
        now = time.monotonic()                            # fps = frames shown per second
        fps = 0.9 * fps + 0.1 / max(now - last_frame, 1e-3)
        last_frame = now
        people = len(result.boxes)
        cv2.putText(image, f"{fps:4.1f} fps  {people} detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        if args.window:
            cv2.imshow("Robot camera", image)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):   # q or Esc
                break
        else:
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                stream.publish(jpeg.tobytes())
        if time.monotonic() - last_print > 5:
            print(f"{fps:.1f} fps, {people} detected, inference "
                  f"{result.speed['inference']:.0f} ms", flush=True)
            last_print = time.monotonic()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
