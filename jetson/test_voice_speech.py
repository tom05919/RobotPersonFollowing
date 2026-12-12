"""The talking robot's ears and voice. The tests that matter run the real models and
a synthetic person (Kokoro's voices); without models/voice they're skipped.

    python3 -m unittest jetson/test_voice_speech.py
"""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    import voice_speech as vs
    from voice import OWN_WORD_S
except ImportError:
    np = None
try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None
from voice_mind import EXAMPLES, LINES, MAYBE, STOP, Command, parse_command

KOKORO = "kokoro-int8-en-v0_19"
NEEDED = [KOKORO, "lexicon-en-us.txt", "silero_vad.onnx"]
HAVE_MODELS = bool(np and sherpa_onnx and all((vs.MODELS / f).exists() for f in NEEDED + [
    vs.StopWord.FOLDER, vs.Transcriber.FOLDER, vs.Voice.FOLDER]))
PEOPLE = {"man": 5, "woman": 1}      # Kokoro's speaker numbers
BLOCK = 1600                         # 0.1 s, as the microphone delivers it


class Person:
    """Someone in the room, for the robot to hear."""

    def __init__(self):
        folder = vs.MODELS / KOKORO
        self.tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(folder / "model.int8.onnx"), voices=str(folder / "voices.bin"),
                tokens=str(folder / "tokens.txt"), lexicon=str(vs.MODELS / "lexicon-en-us.txt")),
            num_threads=4)))

    def say(self, text, who="man"):
        out = self.tts.generate(text, sid=PEOPLE[who], speed=1.0)
        return vs.resample(np.array(out.samples, np.float32), out.sample_rate)


def blocks(samples):
    return [samples[i:i + BLOCK] for i in range(0, len(samples), BLOCK)]


def quiet(seconds):
    return np.random.default_rng(0).normal(scale=1e-4, size=int(seconds * vs.RATE)).astype(np.float32)


def noise(n, like, below_db):
    """Motor-like rumble and hiss, below_db quieter than the speech in `like`."""
    hiss = np.convolve(np.random.default_rng(1).normal(size=n), np.ones(8) / 8, "same")
    loud = like[np.abs(like) > 0.01].std()
    return (hiss / hiss.std() * loud * 10 ** (-below_db / 20)).astype(np.float32)


@unittest.skipUnless(np, "needs numpy")
class TestRespell(unittest.TestCase):
    KNOWN = {"ore", "hur", "seam", "i", "would", "have", "women", "year", "years", "hello", "there", "don't"}

    def check(self, text, want, unknown=()):
        self.assertEqual(vs.respell(text, self.KNOWN), (want, list(unknown)))

    def test_known_words_stay(self):
        self.check("Hello there, I don't.", "Hello there, I don't.")

    def test_gaps_get_a_word_that_sounds_the_same(self):
        self.check("Or her.", "ore hur.")

    def test_endings(self):
        self.check("I would've", "I would have")
        self.check("year's", "years")
        self.check("women's", "women")            # "womens" isn't on the list either

    def test_says_what_it_cannot_say(self):
        self.check("Hello qwzx.", "Hello qwzx.", ["qwzx"])


@unittest.skipUnless(np, "needs numpy")
class TestVolume(unittest.TestCase):
    def feed(self, *parts):
        volume = vs.Volume()
        return np.concatenate([volume.feed(b) for p in parts for b in blocks(p)])

    def test_brings_the_background_to_one_level(self):
        for level in (0.004, 0.02, 0.2):
            with self.subTest(level):
                out = self.feed(np.random.default_rng(0).normal(scale=level, size=3 * vs.RATE).astype(np.float32))
                self.assertAlmostEqual(out[vs.RATE:].std(), vs.Volume.NOISE, delta=0.005)

    def test_never_clips(self):
        t = np.arange(vs.RATE) / vs.RATE
        out = self.feed(quiet(1), (0.8 * np.sin(2 * np.pi * 200 * t)).astype(np.float32))
        self.assertLessEqual(np.abs(out).max(), vs.Volume.PEAK + 1e-6)

    def test_silence_stays_silence(self):
        self.assertEqual(np.abs(self.feed(np.zeros(vs.RATE, np.float32))).max(), 0)


@unittest.skipUnless(np, "needs numpy")
class TestEerie(unittest.TestCase):
    RATE = 22050

    def test_deeper_and_longer(self):
        t = np.arange(self.RATE) / self.RATE
        out = vs.eerie(np.sin(2 * np.pi * 200 * t).astype(np.float32), self.RATE)
        self.assertAlmostEqual(len(out) / self.RATE, 1 / vs.DEPTH + vs.TAIL_S, delta=0.01)
        loudest = np.argmax(np.abs(np.fft.rfft(out))) * self.RATE / len(out)
        self.assertAlmostEqual(loudest, 200 * vs.DEPTH, delta=4)

    def test_never_clips_and_dies_away(self):
        out = vs.eerie(np.random.default_rng(0).uniform(-1, 1, self.RATE).astype(np.float32), self.RATE)
        self.assertAlmostEqual(np.abs(out).max(), vs.PEAK, places=3)
        self.assertLess(np.abs(out[-100:]).max(), 0.02)

    def test_nothing_in_nothing_out(self):
        self.assertEqual(len(vs.eerie(np.zeros(0, np.float32), self.RATE)), 0)
        self.assertTrue(np.isfinite(vs.eerie(np.zeros(500, np.float32), self.RATE)).all())


@unittest.skipUnless(np and sherpa_onnx, "needs numpy and sherpa-onnx")
class TestMissing(unittest.TestCase):
    def test_says_how_to_get_the_models(self):
        for part in (vs.Detector, vs.StopWord, vs.Transcriber, vs.Voice):
            with self.subTest(part.__name__), self.assertRaisesRegex(vs.MissingModels, "voice_models.sh"):
                part(models="/nowhere")


@unittest.skipUnless(HAVE_MODELS, "needs sherpa-onnx and models/voice (jetson/setup/voice_models.sh --sim)")
class TestHearing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.person, cls.voice, cls.transcriber = Person(), vs.Voice(), vs.Transcriber()

    def heard(self, samples):
        """As voice.py hears it: block by block, cut into sentences, then words."""
        volume, detector = vs.Volume(), vs.Detector()
        return [self.transcriber.text(s) for block in blocks(samples) for s in detector.feed(volume.feed(block))]

    def in_room(self, *parts, below_db=15):
        speech = np.concatenate([quiet(0.5), *parts, quiet(2.0)])
        return speech + noise(len(speech), speech, below_db)

    def test_spoken_commands(self):
        """Short commands from synthetic voices come through about 19 times in 20
        (11 voices, 2026-12-12). What never may happen: one taken for another."""
        right, wrong = 0, []
        for text, want in (("Follow the person in the red shirt.", Command("follow", "red")),
                           ("Hey robot, follow the guy in the blue shirt.", Command("follow", "blue")),
                           ("Follow the one on the left.", Command("follow", side="left")),
                           ("Follow me.", Command("follow")),
                           ("Please stop.", STOP), ("Go away.", STOP),
                           ("Why are you following me?", None), ("What are you?", None)):
            for who in PEOPLE:
                heard = self.heard(self.in_room(self.person.say(text, who)))
                got = [parse_command(h) for h in heard]
                with self.subTest(text, who=who):
                    self.assertTrue(set(got) <= {want, None, MAYBE}, heard)
                right += got == [want]
                if got != [want]:
                    wrong.append((who, text, heard))
        print(f"\nspoken commands: {right} of {right + len(wrong)} understood", *wrong, sep="\n  ")
        self.assertGreaterEqual(right / (right + len(wrong)), 0.8)

    def test_quiet_and_loud_voices_over_noise(self):
        for loudness in (0.1, 1.0, 1.6):
            for who in PEOPLE:
                with self.subTest(loudness=loudness, who=who):
                    heard = self.heard(loudness * self.in_room(
                        self.person.say("Follow the guy in the blue shirt.", who), below_db=10))
                    self.assertEqual(len(heard), 1, heard)
                    self.assertIn("the guy in the blue shirt", heard[0].lower())

    def test_two_sentences_apart_are_two(self):
        heard = self.heard(self.in_room(self.person.say("Hello there."), quiet(1.2),
                                        self.person.say("What is your name?")))
        self.assertEqual(len(heard), 2, heard)

    def test_after_a_reset_it_still_cuts_in_the_right_place(self):
        volume, detector = vs.Volume(), vs.Detector()
        said = self.in_room(self.person.say("Follow the person in the red shirt."))
        for block in blocks(self.in_room(self.person.say("Half a sentence")))[:8]:
            detector.feed(volume.feed(block))
        detector.reset()
        heard = [self.transcriber.text(s) for b in blocks(said) for s in detector.feed(volume.feed(b))]
        self.assertEqual([parse_command(h) for h in heard], [Command("follow", "red")], heard)

    def test_noise_is_not_speech(self):
        like = self.person.say("Hello.")
        self.assertEqual(self.heard(noise(5 * vs.RATE, like, 6)), [])
        self.assertEqual(self.heard(quiet(5)), [])

    def test_it_can_say_every_written_line(self):
        for line in [ln for kind in LINES.values() for ln in kind] + [answer for _, answer in EXAMPLES]:
            with self.subTest(line):
                _, unknown = vs.respell(line.format(shirt="red", count="two"), self.voice.known)
                self.assertEqual(unknown, [])

    def test_the_robot_can_be_understood(self):
        for text in ("There you are. I was saving you for last.", "Would you rather stay here, or go with her?"):
            with self.subTest(text):
                got = self.transcriber.text(vs.resample(self.voice.speak(text), self.voice.rate))
                want, got = set(_words(text)), set(_words(got))
                self.assertGreaterEqual(len(want & got) / len(want), 0.8, got)

    def test_unknown_words_are_reported_not_fatal(self):
        out = io.StringIO()
        with redirect_stdout(out):
            samples = self.voice.speak("Hello qwzx.")
        self.assertIn("qwzx", out.getvalue())
        self.assertGreater(len(samples), self.voice.rate // 4)


def _words(text):
    return "".join(c for c in text.lower() if c.isalpha() or c == " ").split()


@unittest.skipUnless(np, "needs numpy")
class TestTranscriber(unittest.TestCase):
    def test_nothing_made_of_a_short_word_it_tries_without_the_quiet(self):
        class Half(vs.Transcriber):
            def __init__(self, hears):
                self.hears, self.lengths = hears, []

            def _text(self, samples):
                self.lengths.append(len(samples))
                return self.hears.pop(0)
        word, margins = np.ones(8000, np.float32), 2 * int(Half.MARGIN_S * vs.RATE)
        for hears, text, lengths in ((["Left."], "Left.", [8000 + margins]),
                                     (["", "Left."], "Left.", [8000 + margins, 8000]),
                                     (["", ""], "", [8000 + margins, 8000])):
            with self.subTest(hears):
                transcriber = Half(list(hears))
                self.assertEqual((transcriber.text(word), transcriber.lengths), (text, lengths))


@unittest.skipUnless(HAVE_MODELS, "needs sherpa-onnx and models/voice (jetson/setup/voice_models.sh --sim)")
class TestStopWord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.person, cls.voice = Person(), vs.Voice()

    def spotted(self, samples):
        """Every time "stop" was heard, s into the samples."""
        volume, spotter = vs.Volume(), vs.StopWord()
        return [(i + 1) * BLOCK / vs.RATE for i, block in enumerate(blocks(samples))
                if spotter.feed(volume.feed(block))]

    def robot(self, text):
        return vs.resample(self.voice.speak(text), self.voice.rate)

    def test_heard_as_it_is_said(self):
        for who in PEOPLE:
            for text in ("Stop following me right now please robot.", "Please stop."):
                with self.subTest(text, who=who):
                    said = self.person.say(text, who)
                    heard = self.spotted(np.concatenate([quiet(0.5), said, quiet(1.0)]))
                    self.assertTrue(heard)
                    self.assertLess(heard[0], 0.5 + len(said) / vs.RATE + 0.6)

    def test_heard_whenever_it_is_said(self):
        """One keyword model is deaf for a moment after every 1.5 s of silence."""
        heard = {}
        for who in PEOPLE:
            said = self.person.say("Stop!", who)
            for tenths in range(8, 26):
                heard[who, tenths / 10] = bool(self.spotted(np.concatenate([quiet(tenths / 10), said, quiet(1.0)])))
        missed = [when for when, ok in heard.items() if not ok]
        self.assertLessEqual(len(missed) / len(heard), 0.1, f"missed after (who, s of quiet): {missed}")

    def test_heard_over_the_robot(self):
        """With its voice a quarter as loud at its microphone as the person's."""
        robot = self.robot("You look back more than you think you do. I still see you.")
        for who in PEOPLE:
            with self.subTest(who):
                both = np.concatenate([quiet(0.5), self.person.say("Stop! Please stop.", who), quiet(2.0)])
                n = min(len(both), len(robot))
                loudness = [x[np.abs(x) > 0.01].std() for x in (both, robot)]
                both[:n] += 0.25 * robot[:n] * loudness[0] / loudness[1]
                self.assertTrue(self.spotted(both))

    def test_the_robot_never_stops_itself(self):
        """Its written lines, less what the self-check saw coming. The voice comes out a
        little different every time, so one in fifty may slip through."""
        check, before, slipped = vs.SelfCheck(), 1.0, []
        lines = [ln for kind in LINES.values() for ln in kind]
        for line in lines:
            said = self.voice.speak(line.format(shirt="red", count="two"))
            expected = [before + t for t in check.times(said, self.voice.rate)]
            said = vs.resample(said, self.voice.rate)
            room = np.concatenate([quiet(before), said, quiet(0.5)])
            for heard in self.spotted(room + noise(len(room), said, 15)):
                if not any(abs(heard - t) <= OWN_WORD_S + 0.1 for t in expected):
                    slipped.append((line, heard, expected))
        self.assertLessEqual(len(slipped), len(lines) // 50, slipped)

    def test_ordinary_talk(self):
        for text in ("Follow the person in the red shirt.", "Why are you following me?",
                     "Hello, who are you and where did you come from?"):
            for who in PEOPLE:
                with self.subTest(text, who=who):
                    self.assertFalse(self.spotted(np.concatenate([quiet(0.5), self.person.say(text, who), quiet(1)])))


if __name__ == "__main__":
    unittest.main()
