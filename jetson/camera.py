"""The robot's USB camera, and the address to serve its pictures on.

Shared by live_seg.py and follow_person.py. Only one program can hold the
camera at a time.
"""
import subprocess
import threading
import time

import cv2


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
