"""The talking robot: hears people, does what they say, and talks to them while it
follows. Runs beside the follow app, on the Jetson:

    python3 jetson/follow_person.py --voice          # camera and wheels
    bash jetson/run_llm.sh                           # the language model
    python3 jetson/voice.py                          # this: microphone and speaker

    "Follow the person in the red shirt."      picks them and follows
    "Stop."  "Go away."  "Leave me alone."     stays where it is, no model involved
    anything else                              a conversation

Microphone -> Detector -> Transcriber -> Conversation -> Mouth -> speaker. The word
"stop" is listened for all the time; everything else only while the robot is silent,
or it would talk to itself. Nothing heard is saved or leaves this computer.

Four threads, so nothing slow stands between a "stop" and the wheels: listen() has
the microphone and the stop word, understand() turns sentences into words and acts on
"leave me alone", main() waits for the language model, Mouth speaks. The follow app
counts stops and refuses an order from before the last one, so it doesn't matter
which gets there first.

Design: docs/superpowers/specs/2026-12-11-talking-robot-design.md
"""
import argparse
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from robot_client import (NO_MATCH, NOBODY, SEVERAL, STOPPED_SINCE, UNCLEAR, RobotClient, RobotError)
from voice_mind import (ADRIFT, ASK_SIDE, ASK_WHO, AWAKE, CUT_OFF, FOUND, GAVE_UP, GONE, HELD, LOST, MAYBE, PICKED,
                        SORRY, STOP, STOPPED, WHO, Command, LanguageModel, Lines, ModelError, Watcher, asked,
                        parse_command, upset)
from voice_speech import RATE, Detector, SelfCheck, StopWord, Transcriber, Voice, Volume

ROBOT_PORT = 8000                    # follow_person.py's --http-port
LLM_URL = "http://127.0.0.1:8080"
TICK_S = 0.1                         # how often it looks up from listening
FACTS_S = 0.5                        # how often it asks the follow app what it sees
LOOK_FOR_S, LOOK_EVERY_S = 8.0, 0.5  # told to follow someone it can't see yet: keep looking this long
ANSWER_S = 12.0                      # "the left one, or the right one?": a bare answer counts this long
REMARK_GAP_S = 12.0                  # between remarks nobody asked for
OWN_STOP_S = 3.0                     # follow going off this soon after a stop is our own doing
ECHO_S = 0.25                        # after it falls silent, the room still holds its voice
OWN_WORD_S = 0.3                     # a "stop" this close to where its own words sound like one is its own
SAME_STOP_S = 1.5                    # "stop, please stop" gets one answer
SHORT_ANSWER = 4                     # words: to "left or right?", this few that make no sense are asked for again
REMEMBERED = 8                       # exchanges kept
STILL_LOOKING = (NOBODY, NO_MATCH, UNCLEAR)      # reasons that may pass in a moment
STANDING_STILL = {"following": False, "locked": False, "seen": False, "shirt": None,
                  "distance_m": None, "following_s": 0.0, "unseen_s": None}


def say_log(who, text):
    print(f"{time.strftime('%H:%M:%S')} {who}: {text}", flush=True)


class Mouth:
    """Says one sentence after another, on its own thread."""

    def __init__(self, voice, speaker, self_check, clock=time.monotonic, delay=0.0):
        """delay: s from when the sound card takes a sound to when it's heard."""
        self.voice, self.speaker, self.self_check, self.clock = voice, speaker, self_check, clock
        self.delay = delay
        self.like_stop = []          # when what it's saying sounds like "stop"
        self.sentences = queue.Queue()
        self.turn = 0                # hush() starts a new one: sentences from older turns aren't said
        self.unsaid = 0
        self.quiet_at = -ECHO_S
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        with self.lock:
            self.unsaid += 1
        self.sentences.put((self.turn, text))

    def hush(self):
        self.turn += 1

    def sounds_like_stop(self):
        """What it's saying just now does: a "stop" heard now is its own voice."""
        return any(abs(self.clock() - t) <= OWN_WORD_S for t in self.like_stop)

    @property
    def talking(self):
        """Or about to, or its voice is still in the room."""
        return self.unsaid > 0 or self.clock() - self.quiet_at < ECHO_S

    def _run(self):
        while True:
            turn, text = self.sentences.get()
            try:
                if turn == self.turn:
                    say_log("robot", text)
                    samples = self.voice.speak(text)
                    times = self.self_check.times(samples, self.voice.rate)
                    now = self.clock()
                    still_to_come = [t for t in self.like_stop if now < t < now + self.delay]
                    self.like_stop = still_to_come + [now + self.delay + t for t in times]
                    self.speaker.play(samples, still_wanted=lambda: turn == self.turn)
            except Exception as e:           # whatever the voice does, the robot must go on listening
                say_log("voice failed", repr(e))
            finally:
                with self.lock:
                    self.unsaid -= 1
                    self.quiet_at = self.clock() + self.delay


class Conversation:
    """What to do about what was said and seen. stop_now() and hear() may be called
    from any thread; the rest from one."""

    def __init__(self, robot, model, mouth, lines=None, clock=time.monotonic):
        self.robot, self.model, self.mouth, self.clock = robot, model, mouth, clock
        self.lines = lines or Lines()
        self.watcher = Watcher()
        self.facts = STANDING_STILL
        self.history = []            # [(they said, it said), ...]
        self.said = queue.Queue()    # (what, when they began): not a stop, waiting for answer()
        self.stopped_at = float("-inf")        # told to stop by voice
        self.held_at = float("-inf")           # ... by the page
        self.stops = None            # the follow app's count of both, as far as we know
        self.stop_owed = False       # one didn't get through
        self.wanted = None           # the Command it's still looking for someone for
        self.wanted_stops = None     # self.stops when they said it
        self.wanted_said = self.wanted_until = self.look_at = 0.0
        self.asked_until = float("-inf")       # it asked who: until then a bare "blue" is an answer
        self.asked_colour = None               # "the red one" when there were two: kept for "the left one"
        self.facts_at = 0.0
        self.spoke_at = float("-inf")
        self.cut_off = False         # the follow app isn't answering
        self.someone_talking = False # set by listen(): no remarks over them

    def say(self, kind, **blanks):
        self._speak(self.lines.pick(kind, **blanks))

    def _speak(self, sentence):
        self.spoke_at = self.clock()
        self.mouth.say(sentence)

    # --- stopping -------------------------------------------------------

    def stop_now(self, line=STOPPED):
        """Wheels first, words after."""
        again = self.clock() - self.stopped_at < SAME_STOP_S and line == STOPPED
        self.stopped_at = self.clock()           # everything said or begun before now is off
        self.wanted = None
        if not again:
            self.mouth.hush()
        if not self.stop_wheels():
            line = CUT_OFF
        if not again:
            self.say(line)

    def stop_wheels(self):
        """False if the follow app didn't answer: _watch() tries again once it does."""
        try:
            self.stops = self.robot.stop().get("stops", self.stops)
            self.stop_owed = False
        except RobotError as e:
            say_log("STOP DID NOT GET THROUGH", e)
            self.stop_owed = True
        return not self.stop_owed

    def _off(self, began):
        """Something said then has been overtaken by a stop."""
        return began <= max(self.stopped_at, self.held_at)

    # --- hearing --------------------------------------------------------

    def hear(self, text, began):
        """Someone said text, starting at `began`. Stops at once if that's what they
        want; anything else waits for answer()."""
        if not text:
            return
        say_log("heard", text)
        if began <= self.stopped_at:             # the sentence with the "stop" in it, or an older one
            if upset(text):
                self.say(SORRY)
        elif upset(text):
            self.stop_now(SORRY)
        elif parse_command(text, following=self.facts["following"]) == STOP:
            self.stop_now()
        else:
            self.said.put((text, began))

    def answer(self, wait=0.0):
        """Do something about the next thing said, if it comes within `wait` seconds."""
        try:
            text, began = self.said.get(timeout=wait) if wait else self.said.get_nowait()
        except queue.Empty:
            return
        stops = self.stops                       # read first: a stop after this line and the app refuses the order
        if self._off(began):
            return
        now = self.clock()
        command = parse_command(text, answering=now < self.asked_until, following=self.facts["following"])
        if command == MAYBE:
            command = self._ask_model(text)
            if self._off(began):
                return
        if command is None and now < self.asked_until and self.asked_colour and len(text.split()) <= SHORT_ANSWER:
            self.asked_until = now + ANSWER_S
            return self.say(ASK_SIDE)
        if command is None:
            return self._chat(text)
        if command == STOP:
            return self.stop_now()
        if command == WHO:
            self.asked_until, self.asked_colour = now + ANSWER_S, None
            return self.say(ASK_WHO)
        if now < self.asked_until and command.side and not command.colour:
            command = Command("follow", self.asked_colour, command.side)
        self.asked_until = float("-inf")
        self.wanted_said, self.wanted_until, self.wanted_stops = began, now + LOOK_FOR_S, stops
        self.wanted = command
        self._look(first=True)

    def _ask_model(self, text):
        try:
            return self.model.command(text)
        except ModelError as e:
            say_log("language model", e)
            return WHO

    def _chat(self, text):
        began, said, usual = self.clock(), [], asked(text)
        answer = [self.lines.pick(usual)] if usual else self.model.reply(self.history, text, self.facts)
        try:
            for sentence in answer:
                if self.stopped_at >= began:
                    return
                self._speak(sentence)
                said.append(sentence)
        except ModelError as e:
            say_log("language model", e)
        if self.stopped_at >= began:
            return
        if not said:
            said.append(self.lines.pick(ADRIFT))
            self._speak(said[0])
        self.history = (self.history + [(text, " ".join(said))])[-REMEMBERED:]

    # --- following ------------------------------------------------------

    def _look(self, first=False):
        """Try to pick the person it was told to follow."""
        wanted = self.wanted
        if wanted is None or self._off(self.wanted_said):
            self.wanted = None
            return
        self.look_at = self.clock() + LOOK_EVERY_S
        try:
            answer = self.robot.follow(wanted.colour, wanted.side, self.wanted_stops)
        except RobotError as e:
            say_log("follow app", e)
            self.wanted = None
            self.stop_wheels()                   # the order may have got through, or be about to
            return self.say(CUT_OFF)
        if self._off(self.wanted_said):          # "stop" while that was on its way
            self.wanted = None
            self.stop_wheels()
            return
        if answer["follow"]:
            self.wanted, self.stop_owed = None, False
            self.watcher.reset()
            self.history = []                    # someone new
            self.facts = {**self.facts, "following": True}
            return self.say(PICKED, shirt=wanted.colour)
        code = answer["code"]
        if code in STILL_LOOKING:
            if first:
                self.say(code)
            return
        self.wanted = None
        if code == SEVERAL:
            self.asked_until, self.asked_colour = self.clock() + ANSWER_S, wanted.colour
        self.say(HELD if code == STOPPED_SINCE else code, count=answer.get("matches"))

    # --- the rest of the time -------------------------------------------

    def tick(self):
        """Often: keep looking for someone, and notice what's worth a remark."""
        now = self.clock()
        if self.wanted and now >= self.wanted_until:
            self.wanted = None
            self.say(GAVE_UP)
        elif self.wanted and now >= self.look_at:
            self._look()
        if now - self.facts_at >= FACTS_S:
            self.facts_at = now
            self._watch(now)

    def _watch(self, now):
        stops = self.stops
        try:
            if self.stop_owed:
                self.stop_wheels()
                stops = self.stops
            self.facts = self.robot.facts()
        except RobotError as e:
            if not self.cut_off:
                say_log("follow app", e)
                self.say(CUT_OFF)
            self.cut_off, self.facts = True, STANDING_STILL
            self.watcher.reset()
            return
        self.cut_off = False
        called_off = False
        if self.stops == stops:                  # none of ours while we asked
            if stops is not None and self.facts["stops"] > stops:          # the page's Stop, or Clear
                self.held_at, called_off, self.wanted = now, self.wanted is not None, None
            self.stops = self.facts["stops"]
        moment = self.watcher.update(self.facts, now) or (HELD if called_off else None)
        if moment is None or (moment in (HELD, GONE) and now - self.stopped_at < OWN_STOP_S):
            return
        # Losing and finding them is news; the rest can wait for a lull.
        if moment not in (LOST, FOUND, HELD, GONE) and now - self.spoke_at < REMARK_GAP_S:
            return
        if not (self.mouth.talking or self.someone_talking or self.wanted):
            self.say(moment, shirt=self.facts["shirt"])


def listen(blocks, volume, detector, stop_word, mouth, conversation, heard, clock=time.monotonic):
    """The microphone's thread: the stop word always, whole sentences (onto the
    queue `heard`, with when they began) while the robot is silent."""
    for block in blocks:
        block = volume.feed(block)
        if stop_word.feed(block) and not mouth.sounds_like_stop():
            say_log("heard", "stop")
            conversation.stop_now()
        if mouth.talking:
            detector.reset()
            conversation.someone_talking = False
            continue
        for sentence in detector.feed(block):
            heard.put((clock() - len(sentence) / RATE - detector.PAUSE_S, sentence))
        conversation.someone_talking = detector.hearing


def understand(heard, transcriber, conversation):
    """The transcriber's thread: sentences (until a None) to words."""
    for began, sentence in iter(heard.get, None):
        conversation.hear(transcriber.text(sentence), began)


def wake(model):
    """The model's first answer since it was started is slow (5 s the first time ever
    on the Jetson, 2026-12-12): get it over with, and say now if it isn't there."""
    try:
        for _ in model.reply([], "Hello?", STANDING_STILL):
            pass
        say_log("language model", "ready")
    except ModelError as e:
        say_log("language model", f"{e}: written lines only, until it's there")


def main():
    # Here, so the simulator needs no sound card.
    from camera import tailscale_ip
    from voice_audio import AudioError, Microphone, Speaker, device_names

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--robot", metavar="URL",
                    help=f"the follow app (default: port {ROBOT_PORT} on this computer's Tailscale address, as it uses)")
    ap.add_argument("--password-file", type=Path, help="file with the follow page's password, if it has one")
    ap.add_argument("--llm", default=LLM_URL, help="llama-server (default: %(default)s)")
    ap.add_argument("--microphone", metavar="NAME", help="part of its name; see --devices")
    ap.add_argument("--speaker", metavar="NAME", help="part of its name; see --devices")
    ap.add_argument("--speaker-delay", type=float, default=0.0, metavar="S",
                    help="how late the speaker plays, s: 0.2-0.3 is usual for Bluetooth (GUESS). Raise it "
                         "if the robot answers itself (default: %(default)s)")
    ap.add_argument("--devices", action="store_true", help="list microphones and speakers, and leave")
    args = ap.parse_args()
    if args.devices:
        for kind, names in zip(("microphones", "speakers"), device_names()):
            print(f"{kind}: {', '.join(names) or 'none'}")
        return 0

    # Told to end, or its terminal closed: leave as Ctrl-C does, stopping the robot.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    password = args.password_file.read_text().strip() if args.password_file else None
    robot, heard = RobotClient(args.robot or f"http://{tailscale_ip()}:{ROBOT_PORT}", password), queue.Queue()
    voice, transcriber = Voice(), Transcriber()

    def until_it_fails(part, *parts):
        """Deaf from here on, so nobody could stop it by voice: it stops itself."""
        try:
            part(*parts)
        except AudioError as e:
            say_log("microphone", e)
        finally:
            conversation.stop_now()

    with Speaker(voice.rate, args.speaker) as speaker, Microphone(RATE, args.microphone) as microphone:
        mouth, model = Mouth(voice, speaker, SelfCheck(), delay=args.speaker_delay), LanguageModel(args.llm)
        conversation = Conversation(robot, model, mouth)
        threading.Thread(target=wake, args=(model,), daemon=True).start()
        threads = [threading.Thread(target=until_it_fails, daemon=True, args=parts) for parts in (
            (listen, microphone, Volume(), Detector(), StopWord(), mouth, conversation, heard),
            (understand, heard, transcriber, conversation))]
        try:
            for thread in threads:
                thread.start()
            conversation.say(AWAKE)
            while all(thread.is_alive() for thread in threads):
                conversation.answer(wait=TICK_S)
                conversation.tick()
            return 1
        except KeyboardInterrupt:
            return 0
        finally:                                 # it can't hear "stop" any more
            conversation.stop_wheels()


if __name__ == "__main__":
    sys.exit(main())
