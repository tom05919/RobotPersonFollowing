#!/usr/bin/env python3
"""Talk to the robot in the sim: spoken commands through the real voice.py and the
real follow app, scored, with a video you can listen to.

    bash jetson/setup/voice_models.sh --sim      # once; and bash jetson/run_llm.sh for the conversation
    ~/.venvs/carlab-sim/bin/python sim/run_voice.py                  every scene
    ~/.venvs/carlab-sim/bin/python sim/run_voice.py two-reds --seed 2

People in the room speak with Kokoro's voices. What the robot's microphone would
get (them, the robot's own voice, a background rumble) goes block by block into
voice.listen(): the same volume control, voice detector, stop word, transcriber,
rules and language model as on the robot. voice.Conversation tells the follow app
what to do over HTTP, and sim/run_app.py runs that app: rendered camera pictures,
YOLO, OSNet, the LiDAR and the driving. No click, and nothing from the sim's truth:
that only scores the run.

Not real here: the room (no echo off walls, synthetic voices that speak clearly),
how loud the motors are at the microphone, and the Jetson's speed (HEAR_S, SPEAK_S
are estimates; the language model takes what it takes here).

Writes logs/sim_voice/<scene>_s<seed>.mp4 and prints what was said and each check.
"""
import argparse
import math
import queue
import random
import subprocess
import sys
import textwrap
import threading
import time
import wave
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "jetson"))
import follow_person as fp            # noqa: E402
import run_app                        # noqa: E402
import sim_camera as sc               # noqa: E402
import sim_world as sw                # noqa: E402
import voice                          # noqa: E402
import voice_mind as vm               # noqa: E402
from appearance import OSNet          # noqa: E402
from robot_client import RobotClient  # noqa: E402
from voice_speech import MODELS, RATE, Detector, SelfCheck, StopWord, Transcriber, Voice, Volume, resample   # noqa: E402

OUT = run_app.ROOT / "logs" / "sim_voice"
BLOCK_S = 0.1                         # what voice_audio.Microphone delivers
HEAR_S, SPEAK_S = 0.3, 0.3            # s the Jetson needs to transcribe, and to start speaking. ESTIMATE
PERSON_LEVEL = 0.06                   # loudness (rms) of people at the microphone
ROBOT_LEVEL = 0.03                    # and of the robot's own voice: half as loud. ESTIMATE
NOISE_LEVEL = 0.01                    # motors and fans, 15 dB below people. ESTIMATE
VOICES = {"man": 5, "woman": 1}       # Kokoro's speaker numbers
CAPTION_S = 1.0                       # captions stay this long after the words
REPLY_S = 0.8                         # s a person takes to repeat themselves when asked again


@dataclass
class Cue:
    """Someone says `text` at t."""
    t: float
    text: str
    who: str = "man"


# ---- Checks: each takes the finished Talk and returns (passed, what happened) -------

def follows(person, since, until, share=0.9):
    """The robot follows people[person] for nearly all of that time."""
    def check(talk):
        frames = [(on, following) for t, on, following in talk.frames if since <= t < until]
        boxed = [on for on, following in frames if following and on is not None]
        right = sum(on == person for on in boxed) / max(len(boxed), 1)
        moving = sum(following for _, following in frames) / max(len(frames), 1)
        return (right >= share and moving >= share,
                f"follow on {moving:.0%} of {since:g}-{until:g} s, on the right person {right:.0%} of it")
    return check


def near(person, at, most=1.8):
    """The robot has kept up with them."""
    def check(talk):
        x, y, _, _ = talk.scene.people[person].state(at)
        pose = min(talk.world.poses, key=lambda p: abs(p.t - at))
        gap = math.hypot(x - pose.x, y - pose.y)
        return gap <= most, f"{gap:.1f} m from them at {at:g} s"
    return check


def stays(since, until, most=0.25):
    """Follow is off and the robot stays put."""
    def check(talk):
        follow = any(following for t, _, following in talk.frames if since <= t < until)
        poses = [p for p in talk.world.poses if since <= p.t < until]
        moved = max(math.hypot(p.x - poses[0].x, p.y - poses[0].y) for p in poses)
        return not follow and moved <= most, f"moved {moved:.2f} m in {since:g}-{until:g} s, follow {'ON' if follow else 'off'}"
    return check


def says(kind, since, until):
    """The robot says one of that kind's written lines."""
    def check(talk):
        first_words = {ln.format(shirt=c, count="two").lower() for ln in vm.LINES[kind]
                       for c in vm.COLOUR_WORDS.values()}
        said = [s.text for s in talk.mouth.spoken if since <= s.start < until]
        return any(s.lower() in first_words for s in said), f"said {said} in {since:g}-{until:g} s"
    return check


def answers(since, until):
    """It says something back."""
    def check(talk):
        said = [s.text for s in talk.mouth.spoken if since <= s.start < until]
        return bool(said), f"said {said}"
    return check


RED, DARK_RED, BLUE, PINK, STRIPES = ("Male_Adult_06", "Male_Adult_10", "Male_Adult_08", "Female_Adult_01",
                                      "Male_Adult_01")
TOWARD = math.pi                      # facing the robot


def _scene(name, about, seconds, people, looks):
    return sw.Scene(name, about, seconds, people, sw.OPEN_ROOM, looks=looks)


# name: (scene, cues, {what should happen: check})
TALKS = {s[0].name: s for s in [
    # The first question has written answers, up to 7 s long; the second, asked once it's
    # done talking, is for the language model.
    (_scene("red-shirt", "pick the red shirt out of two, follow, talk, stop", 38.0,
            [sw.Route([(2.5, 0.8), (7.0, 0.8), (7.0, -2.0)], speed=0.35, start=8.0, face=TOWARD),
             sw.stand(2.6, -0.9)], (RED, BLUE)),
     [Cue(2.0, "Follow the person in the red shirt."), Cue(15.0, "Why are you following me?"),
      Cue(25.5, "What do you think about at night?"), Cue(32.5, "Stop. Please stop.")],
     {"picks red out of red and blue": says(vm.PICKED, 3.0, 8.0), "follows them": follows(0, 6.0, 32.5),
      "keeps up": near(0, 31.5), "says why": says(vm.WHY, 16.0, 22.0), "answers a question": answers(26.5, 32.5),
      "stops when told": stays(35.0, 38.0)}),
    # Blue stands further off: it can only pick someone its camera sees.
    (_scene("switch", "told to follow red, then blue", 30.0,
            [sw.Route([(2.5, 0.9), (3.5, 0.9)], speed=0.35, start=8.0, face=TOWARD),
             sw.Route([(5.5, -0.8), (8.5, -1.2)], speed=0.35, start=19.0, face=TOWARD)], (RED, BLUE)),
     [Cue(2.0, "Follow the person in the red shirt."), Cue(13.0, "Now follow the guy in the blue shirt.", "woman")],
     {"follows red first": follows(0, 6.0, 13.0), "then blue": follows(1, 18.0, 30.0), "keeps up": near(1, 29.5)}),
    # Time to be asked twice: speech to text can make "the last one" of "the left one".
    (_scene("two-reds", "two red shirts: it has to ask which", 34.0,
            [sw.Route([(2.6, 0.9), (6.5, 1.0)], speed=0.35, start=22.0, face=TOWARD), sw.stand(2.6, -0.9)],
            (RED, DARK_RED)),
     [Cue(2.0, "Follow the person in the red shirt."), Cue(11.5, "The left one.", "woman")],
     {"asks which": says(vm.SEVERAL, 3.0, 8.0), "doesn't guess": stays(3.0, 11.5),
      "takes the answer": follows(0, 23.0, 34.0), "keeps up": near(0, 33.5)}),
    (_scene("no-red", "nobody in red, but someone in pink", 18.0, [sw.stand(2.5, 0.8), sw.stand(2.5, -0.8)],
            (PINK, STRIPES)),
     [Cue(2.0, "Follow the person in the red shirt.")],
     {"says it sees none": says(vm.NO_MATCH, 3.0, 8.0), "stays": stays(3.0, 18.0),
      "gives up looking": says(vm.GAVE_UP, 9.0, 16.0)}),
]}


# ---- The room ----------------------------------------------------------------------

@dataclass
class Sound:
    start: float
    text: str
    samples: np.ndarray               # RATE, as it left the mouth
    level: float

    @property
    def end(self):
        return self.start + len(self.samples) / RATE


def _rms(samples):
    loud = samples[np.abs(samples) > 0.01]
    return float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 1.0


def mixed(sounds, start, n):
    """n samples of the room from `start`: the sounds at their levels."""
    out = np.zeros(n, np.float32)
    for s in sounds:
        offset = round((s.start - start) * RATE)
        a, b = max(offset, 0), min(offset + len(s.samples), n)
        if a < b:
            out[a:b] += s.samples[a - offset:b - offset] * s.level / _rms(s.samples)
    return out


class SimMouth:
    """voice.Mouth, in sim time."""

    def __init__(self, voice_, clock):
        self.voice, self.self_check, self.clock, self.spoken = voice_, SelfCheck(), clock, []
        self.like_stop = []           # when what it says sounds like "stop"
        self.thinking_since = None    # wall time the sentence being answered was taken up

    def say(self, text):
        samples = resample(self.voice.speak(text), self.voice.rate)
        thought = time.perf_counter() - self.thinking_since if self.thinking_since else 0.0
        start = max([self.clock() + thought + SPEAK_S] + [s.end for s in self.spoken[-1:]])
        self.spoken.append(Sound(start, text, samples, ROBOT_LEVEL))
        self.like_stop += [start + t for t in self.self_check.times(samples, RATE)]
        print(f"    {start:5.1f} s  robot: {text}", flush=True)

    def hush(self):
        now = self.clock()
        self.spoken = [s for s in self.spoken if s.start < now]
        for s in self.spoken:
            s.samples = s.samples[:max(0, round((now - s.start) * RATE))]

    sounds_like_stop = voice.Mouth.sounds_like_stop

    @property
    def talking(self):
        return bool(self.spoken) and self.clock() < self.spoken[-1].end + voice.ECHO_S


class People:
    """Kokoro's voices."""

    def __init__(self):
        import sherpa_onnx as so
        folder = MODELS / "kokoro-int8-en-v0_19"
        self.tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(
            kokoro=so.OfflineTtsKokoroModelConfig(
                model=str(folder / "model.int8.onnx"), voices=str(folder / "voices.bin"),
                tokens=str(folder / "tokens.txt"), lexicon=str(MODELS / "lexicon-en-us.txt")), num_threads=4)))

    def say(self, text, who):
        out = self.tts.generate(text, sid=VOICES[who], speed=1.0)
        return resample(np.array(out.samples, np.float32), out.sample_rate)


class Talk:
    """One scene's conversation, run by run_app.run() as the sim goes."""

    def __init__(self, name, people, llm_url, seed=0):
        self.scene, self.cues, self.checks = TALKS[name]
        self.said = [Sound(c.t, c.text, people.say(c.text, c.who), PERSON_LEVEL) for c in self.cues]
        self.llm_url, self.seed, self.rng = llm_url, seed, np.random.default_rng(seed)
        self.frames = []              # (t, person in the app's box or None, following)
        self.heard, self.waiting, self.repeated = queue.Queue(), [], None
        self.t = self.heard_to = self.tick_at = 0.0

    def start(self, app, world):
        self.app, self.world = app, world
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), fp.make_handler(app))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        robot = RobotClient(f"http://127.0.0.1:{self.server.server_port}")
        clock = lambda: self.t        # noqa: E731
        self.mouth = SimMouth(Voice(), clock)
        self.conversation = voice.Conversation(robot, vm.LanguageModel(self.llm_url), self.mouth,
                                               vm.Lines(random.Random(self.seed)), clock)
        self.ears = Volume(), Detector(), StopWord()
        self.transcriber = Transcriber()
        self.heard_to = self.t = world.t

    def advance(self, t):
        """The room's sound up to now, and whatever the robot makes of it."""
        self.t = t
        while self.heard_to + BLOCK_S <= t:
            n = int(BLOCK_S * RATE)
            block = mixed(self.said + self.mouth.spoken, self.heard_to, n)
            rumble = np.convolve(self.rng.normal(size=n + 7), np.ones(8) / 8, "valid")
            block += (rumble / rumble.std() * NOISE_LEVEL).astype(np.float32)
            voice.listen([block], *self.ears, self.mouth, self.conversation, self.heard, clock=lambda: t)
            self.heard_to += BLOCK_S
        while not self.heard.empty():
            self.waiting.append((t + HEAR_S, *self.heard.get()))
        if self.waiting and self.waiting[0][0] <= t:
            _, began, sentence = self.waiting.pop(0)
            text = self.transcriber.text(sentence)
            self.mouth.thinking_since = time.perf_counter()
            self.conversation.hear(text, began)
            self.conversation.answer()
            self.mouth.thinking_since = None
        if t >= self.tick_at:
            self.tick_at = t + voice.TICK_S
            self.conversation.tick()
        self._repeat()

    def _repeat(self):
        """Whoever spoke last says it again if the robot didn't catch it."""
        asked = next(iter(self.mouth.spoken[-1:]), None)
        if asked and asked.text in vm.LINES[vm.ASK_SIDE] and asked is not self.repeated:
            self.repeated = asked
            last = max((s for s in self.said if s.start < asked.start), key=lambda s: s.start)
            self.said.append(Sound(asked.end + REPLY_S, last.text, last.samples, last.level))

    def saw(self, t, on):
        self.frames.append((t, on, self.app.follow))

    def caption(self, image, t):
        """What's being said, over the bottom of the picture."""
        lines = [(who, s.text) for who, sounds in (("PERSON", self.said), ("ROBOT", self.mouth.spoken))
                 for s in sounds if s.start <= t < s.end + CAPTION_S]
        rows = [(who, row) for who, text in lines for row in textwrap.wrap(f"{who}: {text}", 62)]
        h = image.shape[0]
        if rows:
            top = h - 20 - 44 * len(rows)
            image[top:] = (image[top:] * 0.35).astype(np.uint8)
        for i, (who, row) in enumerate(rows):
            cv2.putText(image, row, (24, h - 20 - 44 * (len(rows) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                        (255, 255, 255) if who == "PERSON" else (120, 220, 255), 2, cv2.LINE_AA)

    def add_sound(self, video, path):
        """The video again, with what was said."""
        sound = mixed(self.said + [Sound(s.start, s.text, s.samples, PERSON_LEVEL) for s in self.mouth.spoken],
                      self.frames[0][0], int((self.frames[-1][0] - self.frames[0][0]) * RATE))
        track = path.with_suffix(".wav")
        with wave.open(str(track), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes((np.clip(2 * sound, -1, 1) * 32767).astype("<i2").tobytes())
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-i", str(track), "-c:v", "copy",
                        "-c:a", "aac", "-shortest", str(path)], check=True)
        track.unlink()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def run(name, people, osnet, llm_url, seed=0, record=True, device="mps", controller="direct"):
    """(the Talk, {check: (passed, what happened)}, the video's path or None)"""
    talk = Talk(name, people, llm_url, seed)
    result = run_app.run(name, seed, record=record, device=device, osnet=osnet, talk=talk,
                         controller=controller)
    talk.close()
    path = None
    if record:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}_{controller}_s{seed}.mp4"
        talk.add_sound(result["video"], path)
        Path(result["video"]).unlink()
    checks = {what: check(talk) for what, check in talk.checks.items()}
    checks["stays up"] = (not result["fell"], "fell" if result["fell"] else "upright throughout")
    return talk, checks, path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("scenes", nargs="*", default=list(TALKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--device", default="mps", help="YOLO device: mps (the Mac's GPU) or cpu")
    p.add_argument("--controller", choices=("direct", "stack"), default="direct",
                   help="as follow_person.py's: direct is the camera alone, stack needs the LiDAR")
    p.add_argument("--llm", default=voice.LLM_URL, help="llama-server (default: %(default)s)")
    a = p.parse_args()
    sc.TEXTURE_COLOURS = sc.TRUE_COLOURS
    fp.set_voice_distance()         # as main() does with --voice
    people, osnet, failed = People(), OSNet(device="cpu"), 0
    for name in a.scenes:
        print(f"{name} ({a.controller}, seed {a.seed}): {TALKS[name][0].about}", flush=True)
        began = time.time()
        _, checks, path = run(name, people, osnet, a.llm, a.seed, not a.no_video, a.device, a.controller)
        for what, (passed, happened) in checks.items():
            failed += not passed
            print(f"  {'ok  ' if passed else 'FAIL'} {what}: {happened}")
        print(f"  [{time.time() - began:.0f} s]" + (f"  {path}" if path else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
