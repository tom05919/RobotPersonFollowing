"""The microphone and speaker code, with a stand-in sound card: nothing is played
or recorded.

    python3 -m unittest jetson/test_voice_audio.py
"""
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import miniaudio
    import numpy as np
    import voice_audio as va
except ImportError:
    miniaudio = None

RATE = 16000


class FakeCard:
    """Both kinds of miniaudio device: keeps the generator it's started with."""

    def __init__(self, *args):
        self.args, self.closed = args, False

    def start(self, generator):
        self.generator = generator

    def close(self):
        self.closed = True


class FakeDevices:
    def get_captures(self):
        return [{"name": "Built-in", "id": "a"}, {"name": "USB PnP Sound Device", "id": "b"}]

    get_playbacks = get_captures


@unittest.skipUnless(miniaudio, "needs miniaudio and numpy")
class AudioCase(unittest.TestCase):
    def setUp(self):
        for name, fake in (("CaptureDevice", FakeCard), ("PlaybackDevice", FakeCard), ("Devices", FakeDevices)):
            patch = mock.patch.object(miniaudio, name, fake)
            patch.start()
            self.addCleanup(patch.stop)


class TestDevices(AudioCase):
    def test_by_part_of_its_name_or_the_default(self):
        devices = FakeDevices().get_captures()
        self.assertEqual(va.find_device(devices, "usb"), "b")
        self.assertIsNone(va.find_device(devices, None))

    def test_none_called_that(self):
        with self.assertRaisesRegex(va.AudioError, "Built-in, USB PnP"):
            va.find_device(FakeDevices().get_captures(), "jabra")

    def test_the_card_refuses(self):
        with mock.patch.object(FakeCard, "start", side_effect=miniaudio.MiniaudioError("busy")):
            for part in (lambda: va.Speaker(RATE), va.Microphone):
                with self.assertRaisesRegex(va.AudioError, "busy"):
                    part()


class TestMicrophone(AudioCase):
    def test_even_blocks_out_of_uneven_ones(self):
        with va.Microphone(RATE) as microphone:
            samples = np.arange(4000, dtype=np.int16)
            for part in (samples[:700], samples[700:2500], samples[2500:]):
                microphone.device.generator.send(part.tobytes())
            blocks = iter(microphone)
            got = np.concatenate([next(blocks), next(blocks)])
        np.testing.assert_allclose(got * 32768, samples[:3200])
        self.assertTrue(microphone.device.closed)

    def test_unplugged(self):
        with mock.patch.object(va, "SILENT_FOR_S", 0.05), va.Microphone(RATE) as microphone:
            with self.assertRaisesRegex(va.AudioError, "unplugged"):
                next(iter(microphone))


class TestSpeaker(AudioCase):
    def setUp(self):
        super().setUp()
        self.speaker = va.Speaker(RATE)
        self.heard = []

    def card_plays(self, frames=160):
        self.heard.append(np.frombuffer(self.speaker.device.generator.send(frames), np.int16))

    def start(self, samples, **kw):
        thread = threading.Thread(target=self.speaker.play, args=(samples,), kwargs=kw, daemon=True)
        thread.start()
        time.sleep(0.02)
        return thread

    def test_silence_until_there_is_something(self):
        self.card_plays()
        self.assertEqual(self.heard[0].tolist(), [0] * 160)

    def test_plays_it_all_then_returns(self):
        playing = self.start(np.full(400, 0.5, np.float32))
        self.card_plays()
        self.assertTrue(playing.is_alive())
        self.card_plays()
        self.card_plays()
        playing.join(1)
        self.assertFalse(playing.is_alive())
        heard = np.concatenate(self.heard)
        self.assertEqual(heard.tolist(), [int(0.5 * va.FULL_SCALE)] * 400 + [0] * 80)

    def test_cut_off(self):
        wanted = True
        playing = self.start(np.ones(RATE, np.float32), still_wanted=lambda: wanted)
        self.card_plays()
        wanted = False
        playing.join(1)
        self.assertFalse(playing.is_alive())
        self.card_plays()
        self.assertEqual(np.abs(self.heard[-1]).max(), 0)

    def test_unplugged(self):
        """The card takes nothing more: give up, or the robot thinks it's still talking
        and doesn't listen to anyone."""
        began = time.monotonic()
        with mock.patch.object(va, "LATE_S", 0.2), self.assertRaises(va.AudioError):
            self.speaker.play(np.ones(100, np.float32))
        self.assertLess(time.monotonic() - began, 1.5)

    def test_too_loud_is_clipped_not_wrapped(self):
        self.start(np.array([2.0, -2.0] * 80, np.float32))
        self.card_plays()
        self.assertEqual(self.heard[0].tolist(), [va.FULL_SCALE, -va.FULL_SCALE] * 80)


if __name__ == "__main__":
    unittest.main()
