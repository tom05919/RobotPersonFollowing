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


def exposure_command(index, exposure_ms, gain, mains_hz):
    """The v4l2-ctl command that sets the camera's exposure.

    exposure_ms None: the camera's own auto exposure. It picks long exposures
    indoors, which smears everything whenever the robot turns or rocks (seen in
    the recorded follow sessions, 2026-12-11). A number: fixed exposure that
    long (the camera counts in steps of 100 us) with gain to make up the light.
    mains_hz: 60 in the US, so fluorescent flicker doesn't band the picture.
    """
    controls = {"auto_exposure": 3} if exposure_ms is None else {
        "auto_exposure": 1, "exposure_time_absolute": max(1, round(exposure_ms * 10)), "gain": gain}
    controls["power_line_frequency"] = 2 if mains_hz == 60 else 1
    return ["v4l2-ctl", "-d", f"/dev/video{index}",
            "-c", ",".join(f"{k}={v}" for k, v in controls.items() if v is not None)]


def set_exposure(index, exposure_ms, gain, mains_hz):
    """Apply exposure_command(); says so and carries on if v4l2-ctl isn't there."""
    cmd = exposure_command(index, exposure_ms, gain, mains_hz)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Couldn't set the camera's exposure ({' '.join(cmd)}): {e}", flush=True)


def frame_stats(frame):
    """(brightness 0-255, sharpness) of a BGR frame, from every 4th pixel: what
    the follow app logs, to check the exposure and gain."""
    g = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
    return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())


# A frame is read once it has arrived over USB: it was exposed about one frame
# (33 ms at 30 fps) before that. GUESS, not measured.
CAMERA_LAG_S = 0.03


class Camera:
    """Reads the USB camera in a thread and keeps the newest frame, with when
    it was taken (time.monotonic(), less CAMERA_LAG_S)."""

    def __init__(self, index, width, height):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise SystemExit(f"Can't open camera /dev/video{index}")
        self.frame, self.count, self.taken = None, 0, None
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            taken = time.monotonic() - CAMERA_LAG_S
            with self.lock:
                self.frame, self.count, self.taken = frame, self.count + 1, taken

    def latest(self):
        with self.lock:
            return self.frame, self.count

    def latest_taken(self):
        """(frame, count, when it was taken)."""
        with self.lock:
            return self.frame, self.count, self.taken
