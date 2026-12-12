"""The talking robot's ears and voice (voice.py), all on this computer's CPU.

    volume.feed(samples)       the same, loud enough for the models
    detector.feed(samples)     what was said, once whoever said it pauses
    stop_word.feed(samples)    True when someone says "stop", even over the robot
    transcriber.text(samples)  the words
    voice.speak("Hello.")      samples to play, in an eerie voice

Samples are float32, -1 to 1, mono; 16 kHz coming in (RATE), voice.rate going out.
The models are in models/voice: jetson/setup/voice_models.sh fetches them.
"""
import re
from collections import deque
from pathlib import Path

import numpy as np

RATE = 16000                         # what every listening model takes
MODELS = Path(__file__).resolve().parent.parent / "models" / "voice"
STOP_WORD_FILE = Path(__file__).resolve().parent / "stop_word.txt"
THREADS = 2                          # for each model that runs now and then


class MissingModels(Exception):
    """models/voice isn't complete."""


def _model(folder, name):
    path = Path(folder) / name
    if not path.exists():
        raise MissingModels(f"{path} isn't there: run jetson/setup/voice_models.sh")
    return str(path)


# ---- Listening -------------------------------------------------------------------

class Volume:
    """Turns the microphone up until the background noise is at a set level, but never
    so far that voices clip. The detector needs it: over 30 times' range of loudness,
    with noise 25 to 8 dB below the voice, it finds 60 of 60
    sentences with it; without, as few as 54 (2026-12-12)."""
    NOISE, MOST, PEAK = 0.05, 20.0, 0.9      # the background's level; the most it turns up; the loudest sample
    REMEMBER = 50                            # blocks (5 s)
    QUIET_SHARE = 20                         # %: the background is what the quietest blocks hold

    def __init__(self):
        self.levels, self.peaks = deque(maxlen=self.REMEMBER), deque(maxlen=self.REMEMBER)

    def feed(self, block):
        self.levels.append(float(np.sqrt(np.mean(block ** 2))))
        self.peaks.append(float(np.abs(block).max()))
        background = max(np.percentile(self.levels, self.QUIET_SHARE), 1e-6)
        gain = min(self.MOST, self.NOISE / background, self.PEAK / max(max(self.peaks), 1e-6))
        return (block * gain).astype(np.float32)


class Detector:
    """Silero's voice detector: cuts what the microphone hears into sentences."""
    PAUSE_S = 0.5                    # this much quiet ends a sentence
    SHORTEST_S, LONGEST_S = 0.25, 10.0
    REMEMBER_S = LONGEST_S + 5.0
    THRESHOLD = 0.5
    LEAD_S = 0.1                     # it notices a voice late: without this "follow" loses its F

    def __init__(self, models=MODELS):
        import sherpa_onnx
        self.recent, self.fed = np.zeros(0, np.float32), 0
        self.vad = sherpa_onnx.VoiceActivityDetector(sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=_model(models, "silero_vad.onnx"), threshold=self.THRESHOLD,
                min_silence_duration=self.PAUSE_S, min_speech_duration=self.SHORTEST_S,
                max_speech_duration=self.LONGEST_S),
            sample_rate=RATE, num_threads=1), buffer_size_in_seconds=30)

    def feed(self, samples):
        """The sentences that ended in these samples: a list of sample arrays."""
        self.vad.accept_waveform(samples)
        self.fed += len(samples)
        self.recent = np.concatenate([self.recent, samples])[-int(self.REMEMBER_S * RATE):]
        done = []
        while not self.vad.empty():
            start, length = self.vad.front.start, len(self.vad.front.samples)
            kept_from = self.fed - len(self.recent)
            begin = max(0, start - int(self.LEAD_S * RATE) - kept_from)
            done.append(self.recent[begin:start + length - kept_from])
            self.vad.pop()
        return done

    @property
    def hearing(self):
        """Someone is in the middle of a sentence."""
        return self.vad.is_speech_detected()

    def reset(self):
        self.vad.reset()
        self.recent, self.fed = self.recent[:0], 0


class StopWord:
    """A 3 M keyword model that only knows "stop". It runs all the time, also while
    the robot talks, and hears it as it's said: no waiting for the sentence to end.

    The model starts over after 1.5 s of silence and is deaf for a moment each time:
    a "stop" at that moment was heard 38 % of the time. So LISTENERS of them run,
    starting over in turn: 98 % heard, 94 % at the worst moment (2026-12-12, 11
    synthetic voices). "step" and "start" set it off now and then, which only makes
    the robot stay put. "halt", "freeze", "go away" and the rest go through the
    transcriber (voice_mind.parse_command).

    The whole chain (this, the transcriber, voice.py), "stop" said at random moments,
    66 each: 71 of 71 stopped the robot while it was silent, 1 s after the first sound.
    While it talks it depends on how loud its voice is at the microphone beside the
    person's: 92 % at a quarter, 90 % at half, 76 % as loud, 37 % twice as loud. So the
    follow page with its Stop button stays open, the speaker points away from the
    microphone, and an echo-cancelling speakerphone would be better still.
    """
    FOLDER = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    PART = "{}-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
    THRESHOLD, BOOST = 0.2, 1.5
    LISTENERS, START_OVER_S = 3, 1.5

    def __init__(self, models=MODELS, threshold=THRESHOLD, boost=BOOST):
        import sherpa_onnx
        folder = Path(models) / self.FOLDER
        self.spotter = sherpa_onnx.KeywordSpotter(
            tokens=_model(folder, "tokens.txt"), keywords_file=str(STOP_WORD_FILE), num_threads=1,
            keywords_threshold=threshold, keywords_score=boost,
            **{part: _model(folder, self.PART.format(part)) for part in ("encoder", "decoder", "joiner")})
        self.reset()

    def reset(self):
        self.streams = [self.spotter.create_stream() for _ in range(self.LISTENERS)]
        self.ages = [i * self.START_OVER_S / self.LISTENERS for i in range(self.LISTENERS)]     # s

    def feed(self, samples):
        """Each listener may hear the same "stop", so it can come up to LISTENERS times."""
        heard = False
        for i in range(self.LISTENERS):
            if self.ages[i] >= self.START_OVER_S - 1e-6:
                self._start_over(i)
            self.ages[i] += len(samples) / RATE
            if self._heard(self.streams[i], samples):
                heard = True
                self._start_over(i)          # only this one: the others still hear what comes next
        return heard

    def _start_over(self, i):
        self.streams[i], self.ages[i] = self.spotter.create_stream(), 0.0

    def _heard(self, stream, samples):
        stream.accept_waveform(RATE, samples)
        while self.spotter.is_ready(stream):
            self.spotter.decode_stream(stream)
            if self.spotter.get_result(stream):
                return True
        return False


class SelfCheck:
    """Where the robot's own words could be taken for "stop", found before it says
    them by a more sensitive StopWord. It sees about half of them coming, to the tenth
    of a second (19 of 34): the live one starts over at other moments. Checking from
    three starting points saw 28, for three times the work before every sentence. So
    voice_mind's written lines avoid the words that do it: 11 in 2952 sentences
    sounded like "stop", 8 of them unforeseen (2026-12-12)."""
    THRESHOLD, BOOST = 0.05, 2.5
    BLOCK = RATE // 10
    AFTER_S = 0.5                    # the model needs to hear a little past the word

    def __init__(self, models=MODELS):
        self.stop_word = StopWord(models, self.THRESHOLD, self.BOOST)

    def times(self, samples, rate):
        """[s into the samples, ...]"""
        x = np.concatenate([resample(samples, rate), np.zeros(int(self.AFTER_S * RATE), np.float32)])
        self.stop_word.reset()
        return [(i + self.BLOCK) / RATE for i in range(0, len(x), self.BLOCK)
                if self.stop_word.feed(x[i:i + self.BLOCK])]


class Transcriber:
    """Moonshine base. Of 40 commands and questions in 5 synthetic voices it got 39
    word for word, 36 and 34 with noise 10 and 3 dB below the voice. Parakeet 110M
    got 39, 38 and 31. Moonshine tiny once heard "left" as "right" (2026-12-12)."""
    FOLDER = "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"
    MARGIN_S = 0.2                   # quiet added around a sentence: it clips the first word without

    def __init__(self, models=MODELS):
        import sherpa_onnx
        folder = Path(models) / self.FOLDER
        self.model = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=_model(folder, "encoder_model.ort"), decoder=_model(folder, "decoder_model_merged.ort"),
            tokens=_model(folder, "tokens.txt"), num_threads=THREADS)

    def text(self, samples):
        """Of 429 short answers ("Left.") in 11 voices it made nothing of 73, with the
        quiet around them, and of 5 when those were tried again without (2026-12-12)."""
        margin = np.zeros(int(self.MARGIN_S * RATE), np.float32)
        return self._text(np.concatenate([margin, samples, margin])) or self._text(samples)

    def _text(self, samples):
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, samples)
        self.model.decode_stream(stream)
        return stream.result.text.strip()


# ---- Speaking --------------------------------------------------------------------

# Everyday words the pronunciation list lacks (it would skip them without a word)
# -> ones it has that sound the same.
RESPELL = {"or": "ore", "her": "hur", "seem": "seam", "per": "purr", "practising": "practicing",
           "organised": "organized", "ok": "okay"}
_ENDINGS = (("'ve", " have"), ("'ll", " will"), ("'d", " would"), ("'s", "s"), ("s'", "s"))
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def respell(text, known):
    """The sentence in words the voice can say. known: the pronunciation list's words.
    Returns it, and the words it has no way to say."""
    unknown = []

    def word(match):
        w = match.group().lower()
        if w in known:
            return match.group()
        if w in RESPELL:
            return RESPELL[w]
        for ending, instead in _ENDINGS:
            stem = w[:-len(ending)]
            if w.endswith(ending) and stem in known:
                return stem + instead if instead[0] == " " or stem + instead in known else stem
        unknown.append(w)
        return match.group()

    return _WORD.sub(word, text), unknown


DEPTH = 0.85                         # played this much slower, so also deeper
CHORUS, CHORUS_S, CHORUS_SWAY_S, CHORUS_HZ = 0.4, 0.018, 0.004, 0.7     # a second voice that drifts behind the first
ROOM, ROOM_S = 0.2, 0.3              # a small echo
TAIL_S = 0.35                        # for the echo to die away in
PEAK = 0.9


def eerie(samples, rate):
    """Deeper, with a second voice close behind and a small echo. Transcribed back,
    it loses no more words than the plain voice does (97.6 % both, 2026-12-12)."""
    if not len(samples):
        return np.zeros(0, np.float32)
    n = len(samples)
    x = np.interp(np.arange(0, n - 1, DEPTH), np.arange(n), samples)
    x = np.concatenate([x, np.zeros(int(TAIL_S * rate))])
    t = np.arange(len(x))
    behind = (CHORUS_S + CHORUS_SWAY_S * np.sin(2 * np.pi * CHORUS_HZ * t / rate)) * rate
    y = x + CHORUS * np.interp(t - behind, t, x, left=0.0)
    m = int(ROOM_S * rate)
    echo = np.random.default_rng(0).normal(size=m) * np.exp(-6.0 * np.arange(m) / m)
    echo /= np.linalg.norm(echo)
    size = len(y) + m
    y += ROOM * np.fft.irfft(np.fft.rfft(y, size) * np.fft.rfft(echo, size), size)[:len(y)]
    return (y * PEAK / max(np.abs(y).max(), 1e-6)).astype(np.float32)


class Voice:
    """Piper's "alan", made eerie. 1 s of speech takes 0.045 s on an M-series Mac.
    Kokoro sounds better and takes 0.95 s: no good on the Jetson's CPU (2026-12-12)."""
    FOLDER, MODEL = "vits-piper-en_GB-alan-medium", "en_GB-alan-medium.onnx"
    LEXICON, NUMBERS = "lexicon-en-us.txt", "english-tn/english_tn.fst"

    def __init__(self, models=MODELS):
        import sherpa_onnx
        folder, lexicon = Path(models) / self.FOLDER, _model(models, self.LEXICON)
        with open(lexicon, encoding="utf-8") as lines:
            self.known = {line.split("||")[0].strip().lower() for line in lines}
        self.tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=_model(folder, self.MODEL), tokens=_model(folder, "tokens.txt"), lexicon=lexicon),
                num_threads=THREADS),
            rule_fsts=_model(models, self.NUMBERS)))
        self.rate = self.tts.sample_rate

    def speak(self, text):
        """Samples at self.rate. Empty if there's nothing in it that can be said."""
        text, unknown = respell(text, self.known)
        if unknown:
            print(f"voice: can't say {', '.join(unknown)}", flush=True)
        return eerie(np.array(self.tts.generate(text, sid=0, speed=1.0).samples, np.float32), self.rate)


def resample(samples, rate, to=RATE):
    n = int(len(samples) * to / rate)
    return np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples).astype(np.float32)
