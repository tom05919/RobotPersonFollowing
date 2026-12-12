"""The microphone and the speaker, for voice.py (miniaudio: PulseAudio or ALSA on
the Jetson, Core Audio on a Mac).

    with Speaker(22050) as speaker, Microphone() as microphone:
        speaker.play(samples)              # returns once it has been heard
        for block in microphone: ...       # 0.1 s each, for ever

Samples are float32, -1 to 1, mono. Nothing is ever saved.
"""
import queue
import threading
import time

import miniaudio
import numpy as np

BLOCK_S = 0.1
SPEAKER_BUFFER_MS = 60
SILENT_FOR_S = 2.0                   # a microphone that sends nothing for this long is gone
LATE_S = 1.0                         # a speaker this much later than the sound is long is gone
FULL_SCALE = 32767


class AudioError(Exception):
    """No such device, or it stopped working."""


def device_names():
    """(microphones, speakers)"""
    devices = miniaudio.Devices()
    return [d["name"] for d in devices.get_captures()], [d["name"] for d in devices.get_playbacks()]


def find_device(devices, name):
    """The id of the first device with `name` in its name, or None for the default."""
    if name is None:
        return None
    for device in devices:
        if name.lower() in device["name"].lower():
            return device["id"]
    raise AudioError(f"no device called {name!r}, only: {', '.join(d['name'] for d in devices) or 'none'}")


class Microphone:
    def __init__(self, rate=16000, name=None):
        self.blocks = queue.Queue()
        self.size = int(rate * BLOCK_S)
        try:
            self.device = miniaudio.CaptureDevice(
                miniaudio.SampleFormat.SIGNED16, 1, rate, int(BLOCK_S * 1000),
                find_device(miniaudio.Devices().get_captures(), name))
            collect = self._collect()
            next(collect)
            self.device.start(collect)
        except miniaudio.MiniaudioError as e:
            raise AudioError(f"microphone: {e}") from e

    def _collect(self):
        """Runs on the sound card's thread."""
        waiting = np.zeros(0, np.float32)
        while True:
            data = yield
            waiting = np.concatenate([waiting, np.frombuffer(data, np.int16).astype(np.float32) / (FULL_SCALE + 1)])
            while len(waiting) >= self.size:
                self.blocks.put(waiting[:self.size])
                waiting = waiting[self.size:]

    def __iter__(self):
        while True:
            try:
                yield self.blocks.get(timeout=SILENT_FOR_S)
            except queue.Empty:
                raise AudioError("the microphone stopped sending: unplugged?") from None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.device.close()


class Speaker:
    def __init__(self, rate, name=None):
        self.rate, self.waiting = rate, np.zeros(0, np.int16)
        self.changed = threading.Condition()
        try:
            self.device = miniaudio.PlaybackDevice(
                miniaudio.SampleFormat.SIGNED16, 1, rate, SPEAKER_BUFFER_MS,
                find_device(miniaudio.Devices().get_playbacks(), name))
            feed = self._feed()
            next(feed)
            self.device.start(feed)
        except miniaudio.MiniaudioError as e:
            raise AudioError(f"speaker: {e}") from e

    def _feed(self):
        """Runs on the sound card's thread: what's waiting, then silence."""
        wanted = yield b""
        while True:
            with self.changed:
                out, self.waiting = self.waiting[:wanted], self.waiting[wanted:]
                if not len(self.waiting):
                    self.changed.notify_all()
            wanted = yield np.concatenate([out, np.zeros(wanted - len(out), np.int16)]).tobytes()

    def play(self, samples, still_wanted=lambda: True):
        """Returns once it's been heard, or within a moment of still_wanted() turning False."""
        with self.changed:
            self.waiting = (np.clip(samples, -1, 1) * FULL_SCALE).astype(np.int16)
            give_up = time.monotonic() + len(samples) / self.rate + LATE_S
            while len(self.waiting):
                self.changed.wait(BLOCK_S / 2)
                late = time.monotonic() > give_up
                if late or not still_wanted():
                    self.waiting = self.waiting[:0]
                if late:
                    raise AudioError("the speaker isn't playing: unplugged?")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.device.close()
