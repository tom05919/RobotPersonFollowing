"""The talking robot's conversation: what it does about what it hears and sees. The
robot, the language model and the speaker are stand-ins; the rules are the real ones.

    python3 -m unittest jetson/test_voice.py
"""
import io
import os
import queue
import signal
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    import voice
    import voice_speech
except ImportError:
    np = None
import voice_mind as vm                                  # noqa: E402
from robot_client import NO_MATCH, NOBODY, PAGE_CLOSED, SEVERAL, STOPPED_SINCE, RobotError   # noqa: E402
from voice_mind import Command, ModelError               # noqa: E402

FACTS = {"following": False, "locked": False, "seen": False, "people": 0, "shirt": None, "distance_m": None,
         "bearing_deg": None, "speed_m_s": 0.0, "following_s": 0.0, "unseen_s": None, "page_open": True, "stops": 0}


class FakeRobot:
    """As the follow app: an order from before a stop is refused."""

    def __init__(self):
        self.calls, self.answers, self.now = [], [], dict(FACTS)
        self.down = False
        self.during_follow = lambda: None

    def follow(self, colour=None, side=None, stops=None):
        self._up()
        self.calls.append(("follow", colour, side))
        self.during_follow()
        if stops is not None and stops != self.now["stops"]:
            return {"follow": False, "code": STOPPED_SINCE}
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0] if self.answers else {"follow": True}
        if answer["follow"]:
            self.now.update(following=True, locked=True, seen=True, shirt=colour, distance_m=1.2, unseen_s=0.0)
        return answer

    def stop(self):
        self._up()
        self.calls.append(("stop",))
        return {"follow": False, "stops": self.press_stop()}

    def press_stop(self):
        """The button on the page."""
        self.now.update(following=False, following_s=0.0, stops=self.now["stops"] + 1)
        return self.now["stops"]

    def facts(self):
        self._up()
        return dict(self.now)

    def _up(self):
        if self.down:
            raise RobotError("no answer")


class FakeModel:
    def __init__(self):
        self.sentences, self.means, self.down = ["I was listening.", "Were you?"], None, False
        self.asked, self.between = [], lambda: None

    def reply(self, history, said, facts):
        self.asked.append((list(history), said, facts))
        if self.down:
            raise ModelError("down")
        for sentence in self.sentences:
            yield sentence
            self.between()

    def command(self, text):
        if self.down:
            raise ModelError("down")
        return self.means


class FakeMouth:
    def __init__(self):
        self.said, self.hushed, self.talking, self.own_stop = [], 0, False, False

    def sounds_like_stop(self):
        return self.own_stop

    def say(self, text):
        self.said.append(text)

    def hush(self):
        self.hushed += 1


@unittest.skipUnless(np, "needs numpy")
class ConversationCase(unittest.TestCase):
    def setUp(self):
        self.t = 100.0
        self.robot, self.model, self.mouth = FakeRobot(), FakeModel(), FakeMouth()
        self.talk = voice.Conversation(self.robot, self.model, self.mouth, clock=lambda: self.t)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def hear(self, text, began=None):
        """Said over the last second, unless told when it began."""
        self.t += 2.0
        self.talk.hear(text, self.t - 1.0 if began is None else began)
        self.talk.answer()

    def wait(self, seconds):
        for _ in range(round(seconds / 0.1)):
            self.t += 0.1
            if self.robot.now["following"]:
                self.robot.now["following_s"] += 0.1
            self.talk.tick()

    def follows(self):
        return [c for c in self.robot.calls if c[0] == "follow"]

    def assertSaid(self, kind, index=-1):
        """The sentence is one of that kind's written lines."""
        line, colours = self.mouth.said[index], [None, *vm.COLOUR_WORDS.values()]
        filled = [ln.format(shirt=colour, count="two") for ln in vm.LINES[kind] for colour in colours]
        self.assertIn(line.lower(), [f.lower() for f in filled], f"not a {kind} line")


class TestFollow(ConversationCase):
    def test_follow_the_person_in_the_red_shirt(self):
        self.hear("Follow the person in the red shirt.")
        self.assertEqual(self.robot.calls, [("follow", "red", None)])
        self.assertSaid(vm.PICKED)
        self.assertEqual(self.model.asked, [], "no model between the order and the wheels")

    def test_keeps_looking_until_they_come_into_view(self):
        self.robot.answers = [{"follow": False, "code": NO_MATCH}] * 4 + [{"follow": True}]
        self.hear("Follow the red shirt.")
        self.assertSaid(vm.NO_MATCH)
        self.wait(5)
        self.assertEqual(len(self.follows()), 5)
        self.assertEqual(len(self.mouth.said), 2, self.mouth.said)           # said once, not five times
        self.assertSaid(vm.PICKED)

    def test_gives_up_looking(self):
        self.robot.answers = [{"follow": False, "code": NOBODY}]
        self.hear("Follow the red shirt.")
        self.wait(voice.LOOK_FOR_S + 1)
        self.assertSaid(vm.GAVE_UP)
        tried = len(self.follows())
        self.wait(5)
        self.assertEqual(len(self.follows()), tried)

    def test_two_red_shirts_it_asks_and_takes_a_bare_answer(self):
        self.robot.answers = [{"follow": False, "code": SEVERAL, "matches": 2}, {"follow": True}]
        self.hear("Follow the person in the red shirt.")
        self.assertIn("two of you", self.mouth.said[-1])
        self.wait(2)
        self.hear("The left one.")
        self.assertEqual(self.follows()[-1], ("follow", "red", "left"))
        self.assertSaid(vm.PICKED)

    def test_an_answer_it_cannot_make_out_is_asked_for_again(self):
        self.robot.answers = [{"follow": False, "code": SEVERAL, "matches": 2}, {"follow": True}]
        self.hear("Follow the person in the red shirt.")
        self.hear("The last one.")                # what speech to text made of "the left one"
        self.assertSaid(vm.ASK_SIDE)
        self.assertEqual(self.model.asked, [])
        self.hear("The left one.")
        self.assertEqual(self.follows()[-1], ("follow", "red", "left"))

    def test_a_question_instead_of_an_answer_is_talk(self):
        self.robot.answers = [{"follow": False, "code": SEVERAL, "matches": 2}]
        self.hear("Follow the person in the red shirt.")
        self.hear("Wait, why are you asking me that now?")
        self.assertEqual(len(self.model.asked), 1)

    def test_a_late_answer_is_just_talk(self):
        self.robot.answers = [{"follow": False, "code": SEVERAL, "matches": 2}]
        self.hear("Follow the red shirt.")
        self.wait(voice.ANSWER_S + 1)
        self.hear("The left one.")
        self.assertEqual(len(self.follows()), 1)

    def test_page_closed_is_said_once_not_retried(self):
        self.robot.answers = [{"follow": False, "code": PAGE_CLOSED}]
        self.hear("Follow me.")
        self.wait(5)
        self.assertEqual(len(self.follows()), 1)
        self.assertSaid(vm.PAGE_CLOSED)

    def test_odd_wording_goes_to_the_model(self):
        self.model.means = Command("follow", "yellow")
        self.hear("Go get that dude in the banana coloured shirt.")
        self.assertEqual(self.follows(), [("follow", "yellow", None)])

    def test_unclear_who_it_asks(self):
        self.model.means = vm.WHO
        self.hear("Follow the tall guy.")
        self.assertSaid(vm.ASK_WHO)
        self.hear("Blue.")
        self.assertEqual(self.follows(), [("follow", "blue", None)])

    def test_switches_to_someone_else(self):
        self.hear("Follow the red shirt.")
        self.hear("Hello.")
        self.hear("Now follow the person in the blue shirt.")
        self.assertEqual(self.follows()[-1], ("follow", "blue", None))
        self.hear("Hi.")
        self.assertEqual(self.model.asked[-1][0], [], "someone new: it doesn't quote the last one")


class TestStop(ConversationCase):
    def test_wheels_before_words(self):
        order = []
        self.robot.stop = lambda: order.append("stop") or {"follow": False, "stops": 1}
        self.mouth.say = lambda text: order.append("say")
        self.talk.stop_now()
        self.assertEqual(order, ["stop", "say"])
        self.assertEqual(self.mouth.hushed, 1)

    def test_said_twice_stops_twice_and_answers_once(self):
        self.talk.stop_now()
        self.t += 0.8
        self.talk.stop_now()
        self.assertEqual(self.robot.calls, [("stop",), ("stop",)])
        self.assertEqual((len(self.mouth.said), self.mouth.hushed), (1, 1))

    def test_by_sentence(self):
        for text in ("Stop.", "Go away!", "Leave me alone.", "Please don't follow me."):
            with self.subTest(text):
                self.robot.calls.clear()
                self.hear(text)
                self.assertEqual(self.robot.calls, [("stop",)])
                self.assertSaid(vm.STOPPED)
        self.assertEqual(self.model.asked, [])

    def test_the_sentence_it_came_from_is_not_acted_on_again(self):
        self.hear("Follow the red shirt.")
        began = self.t
        self.t += 0.5
        self.talk.stop_now()                      # the stop word, heard mid-sentence
        said = len(self.mouth.said)
        self.t += 1.5
        self.talk.hear("Stop, I said follow the blue shirt.", began)
        self.assertEqual(self.robot.calls[-1], ("stop",))
        self.assertEqual(len(self.mouth.said), said)

    def test_works_again_afterwards(self):
        self.talk.stop_now()
        self.hear("Follow the blue shirt.")
        self.assertEqual(self.robot.calls[-1], ("follow", "blue", None))

    def test_ends_the_search(self):
        self.robot.answers = [{"follow": False, "code": NO_MATCH}]
        self.hear("Follow the red shirt.")
        self.talk.stop_now()
        tried = len(self.follows())
        self.robot.answers = [{"follow": True}]
        self.wait(5)
        self.assertEqual(len(self.follows()), tried)

    def test_does_not_wait_for_the_model(self):
        """ "Leave me alone" while it thinks about what to say: once this took 6 s or more."""
        self.hear("Follow the red shirt.")
        thinking, let_go = threading.Event(), threading.Event()

        def slowly():
            thinking.set()
            let_go.wait(5)
        self.model.between = slowly
        main = threading.Thread(target=self.hear, args=("Tell me something.",))
        main.start()
        self.assertTrue(thinking.wait(5))
        self.talk.hear("Leave me alone!", self.t)        # from the transcriber's thread
        self.assertEqual(self.robot.calls[-1], ("stop",))
        let_go.set()
        main.join(5)
        self.assertNotIn("Were you?", self.mouth.said)

    def test_while_the_model_works_out_an_order(self):
        """The order is off, and it doesn't go looking."""
        self.model.means = Command("follow", "yellow")
        command = self.model.command

        def meanwhile(text):
            self.t += 1
            self.talk.stop_now()
            return command(text)
        self.model.command = meanwhile
        self.hear("Go get that dude with the crazy Hawaiian shirt")
        self.wait(10)
        self.assertEqual(self.follows(), [])
        self.assertEqual(len(self.mouth.said), 1)
        self.assertSaid(vm.STOPPED)

    def test_the_pages_stop_ends_the_search(self):
        self.robot.answers = [{"follow": False, "code": NO_MATCH}]
        self.wait(1)
        self.hear("Follow the red shirt.")
        self.wait(1)
        self.robot.press_stop()
        self.robot.answers = [{"follow": True}]          # and now red walks in
        self.wait(10)
        self.assertFalse(self.robot.now["following"], "drove off after someone pressed Stop")
        self.assertSaid(vm.HELD)

    def test_the_pages_stop_beats_an_order_already_spoken(self):
        self.wait(1)
        began = self.t
        self.robot.press_stop()
        for when in ("before it has noticed", "after"):
            with self.subTest(when):
                self.hear("Follow the red shirt.", began)
                self.assertFalse(self.robot.now["following"])
            self.wait(1)
        self.hear("Follow the red shirt.")
        self.assertTrue(self.robot.now["following"], "a new order should count")

    def test_a_follow_that_got_no_answer_is_called_off(self):
        """It may have got through, or be about to."""
        def lost():
            self.robot.during_follow = lambda: None
            self.robot.now["following"] = True
            raise RobotError("timed out")
        self.robot.during_follow = lost
        self.hear("Follow the red shirt.")
        self.assertFalse(self.robot.now["following"])
        self.assertSaid(vm.CUT_OFF)

    def test_follow_app_gone_in_the_middle_of_it_all(self):
        def gone():
            self.robot.down = True
            self.talk.stop_now()
        self.robot.during_follow = gone
        self.hear("Follow the red shirt.")               # must not raise
        self.assertSaid(vm.CUT_OFF)

    def test_a_stop_that_did_not_get_through_is_tried_again(self):
        self.hear("Follow the red shirt.")
        self.robot.down = True
        self.talk.stop_now()
        self.wait(2)
        self.assertTrue(self.robot.now["following"])
        self.robot.down = False
        self.wait(1)
        self.assertFalse(self.robot.now["following"], "back, and still driving")

    def test_a_new_order_outranks_an_old_stop_still_owed(self):
        self.robot.down = True
        self.talk.stop_now()
        self.robot.down = False
        self.hear("Follow the red shirt.")
        self.wait(2)
        self.assertTrue(self.robot.now["following"])

    def test_while_the_follow_is_on_its_way(self):
        """Stop and follow cross: whichever arrives first, it ends stopped."""
        def stop_meanwhile():
            self.robot.during_follow = lambda: None
            self.talk.stop_now()
        self.robot.during_follow = stop_meanwhile
        self.hear("Follow the red shirt.")
        self.assertEqual(self.robot.calls[-1], ("stop",))
        self.assertFalse(self.robot.now["following"])
        self.assertSaid(vm.STOPPED)

    def test_cuts_the_model_short(self):
        self.model.between = self.talk.stop_now
        self.hear("Tell me something.")
        self.assertEqual(self.mouth.said[0], "I was listening.")
        self.assertNotIn("Were you?", self.mouth.said)
        self.assertSaid(vm.STOPPED)

    def test_says_so_if_it_does_not_get_through(self):
        self.robot.down = True
        self.talk.stop_now()
        self.assertSaid(vm.CUT_OFF)

    def test_someone_who_has_had_enough(self):
        self.hear("Follow the red shirt.")
        self.hear("Okay, this is really scaring me.")
        self.assertEqual(self.robot.calls[-1], ("stop",))
        self.assertSaid(vm.SORRY)
        self.assertEqual(self.model.asked, [])

    def test_had_enough_in_the_same_breath_as_stop(self):
        self.hear("Follow the red shirt.")
        began = self.t
        self.t += 0.5
        self.talk.stop_now()
        self.t += 1
        self.talk.hear("Stop, you're scaring me.", began)
        self.assertSaid(vm.SORRY)

    def test_start_following_me_was_stop(self):
        self.hear("Follow the red shirt.")
        self.wait(1)
        self.hear("Start following me!")
        self.assertEqual(self.robot.calls[-1], ("stop",))


class TestChat(ConversationCase):
    def test_answers_and_remembers(self):
        self.hear("Nice wheels.")
        self.assertEqual(self.mouth.said, ["I was listening.", "Were you?"])
        self.hear("Yes.")
        self.assertEqual(self.model.asked[-1][0], [("Nice wheels.", "I was listening. Were you?")])

    def test_the_usual_questions_have_written_answers(self):
        for _ in range(3):
            self.hear("Why are you following me?")
            self.assertSaid(vm.WHY)
        self.assertEqual(len(set(self.mouth.said)), 3, "the same answer twice")
        self.assertEqual(self.model.asked, [])
        self.hear("Is that so?")
        self.assertEqual(self.model.asked[-1][0][-1], ("Why are you following me?", self.mouth.said[2]),
                         "the model should know what was just said")

    def test_model_down_it_still_answers_and_still_follows(self):
        self.model.down = True
        self.hear("Nice wheels.")
        self.assertSaid(vm.ADRIFT)
        self.hear("Follow the green shirt.")
        self.assertEqual(self.robot.calls[-1], ("follow", "green", None))

    def test_nothing_heard_nothing_said(self):
        self.hear("")
        self.assertEqual(self.mouth.said, [])

    def test_memory_is_short(self):
        for i in range(voice.REMEMBERED + 5):
            self.hear(f"Number {i}.")
        self.assertEqual(len(self.talk.history), voice.REMEMBERED)


class TestRemarks(ConversationCase):
    def setUp(self):
        super().setUp()
        self.hear("Follow the red shirt.")
        self.mouth.said.clear()

    def unseen(self, seconds):
        for _ in range(round(seconds / 0.5)):
            self.robot.now.update(seen=False, distance_m=None, unseen_s=self.robot.now["unseen_s"] + 0.5)
            self.wait(0.5)

    def test_loses_and_finds_them(self):
        self.wait(3)
        self.assertEqual(self.mouth.said, [])
        self.unseen(3)
        self.assertSaid(vm.LOST)
        self.robot.now.update(seen=True, unseen_s=0.0, distance_m=1.3)
        self.wait(1)
        self.assertSaid(vm.FOUND)
        self.assertEqual(len(self.mouth.said), 2)

    def test_not_over_someone_talking(self):
        self.talk.someone_talking = True
        self.unseen(4)
        self.assertEqual(self.mouth.said, [])

    def test_not_over_itself(self):
        self.mouth.talking = True
        self.unseen(4)
        self.assertEqual(self.mouth.said, [])

    def test_small_remarks_wait_for_a_lull(self):
        self.hear("Hi.")
        self.mouth.said.clear()
        self.robot.now["distance_m"] = 0.4
        self.wait(4)
        self.assertEqual(self.mouth.said, [])

    def test_our_own_stop_is_no_surprise(self):
        self.wait(1)
        self.talk.stop_now()
        self.wait(6)
        self.assertEqual(len(self.mouth.said), 1)
        self.assertSaid(vm.STOPPED)

    def test_the_button_is(self):
        self.wait(1)
        self.robot.now["following"] = False
        self.wait(1)
        self.assertSaid(vm.HELD)

    def test_follow_app_gone_is_said_once(self):
        self.robot.down = True
        self.wait(10)
        self.assertEqual(len(self.mouth.said), 1)
        self.assertSaid(vm.CUT_OFF)
        self.robot.down = False
        self.wait(2)
        self.assertEqual(len(self.mouth.said), 1)


class FakeSelfCheck:
    def times(self, samples, rate):
        return [0.2] if "stairs" in samples else []


class FakeVoice:
    rate = 22050

    def speak(self, text):
        if text == "bad":
            raise RuntimeError("no such sound")
        return text


class FakeSpeaker:
    def __init__(self):
        self.played, self.cut = [], []
        self.gate = threading.Event()
        self.gate.set()

    def play(self, samples, still_wanted):
        while not self.gate.wait(0.005):
            if not still_wanted():
                self.cut.append(samples)
                return
        self.played.append(samples)


@unittest.skipUnless(np, "needs numpy")
class TestMouth(unittest.TestCase):
    def setUp(self):
        self.speaker = FakeSpeaker()
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.mouth = voice.Mouth(FakeVoice(), self.speaker, FakeSelfCheck())

    def until(self, condition):
        end = time.monotonic() + 2
        while not condition() and time.monotonic() < end:
            time.sleep(0.005)
        self.assertTrue(condition())

    def test_in_order_and_talking_until_the_echo_is_gone(self):
        self.assertFalse(self.mouth.talking)
        self.mouth.say("one")
        self.assertTrue(self.mouth.talking)
        self.mouth.say("two")
        self.until(lambda: self.speaker.played == ["one", "two"])
        self.assertTrue(self.mouth.talking)
        self.until(lambda: not self.mouth.talking)

    def test_knows_when_it_sounds_like_stop_itself(self):
        self.speaker.gate.clear()
        self.mouth.say("stairs")
        self.until(self.mouth.sounds_like_stop)
        self.mouth.hush()
        self.mouth.say("hello")
        self.until(lambda: not self.mouth.like_stop)
        self.assertFalse(self.mouth.sounds_like_stop())

    def test_hush_cuts_it_off_and_drops_the_rest(self):
        self.speaker.gate.clear()
        self.mouth.say("one")
        self.mouth.say("two")
        time.sleep(0.05)
        self.mouth.hush()
        self.mouth.say("after")
        self.until(lambda: self.speaker.cut == ["one"])
        self.speaker.gate.set()
        self.until(lambda: self.speaker.played == ["after"])

    def test_a_late_speaker(self):
        """Bluetooth: the sound comes out `delay` after the sound card took it."""
        now = [100.0]
        self.mouth = voice.Mouth(FakeVoice(), self.speaker, FakeSelfCheck(), lambda: now[0], delay=0.5)
        self.mouth.say("stairs")                                    # like "stop" 0.2 s into it
        self.until(lambda: self.speaker.played == ["stairs"] and not self.mouth.unsaid)
        now[0] = 100.3                                              # the card has it all; the room hears it to 100.8
        self.mouth.say("hello")
        self.until(lambda: len(self.speaker.played) == 2 and not self.mouth.unsaid)
        for at, own_stop, talking in ((100.3, False, True), (100.7, True, True), (101.1, False, False)):
            with self.subTest(at):
                now[0] = at
                self.assertEqual((self.mouth.sounds_like_stop(), self.mouth.talking), (own_stop, talking))

    def test_a_sentence_it_cannot_say_does_not_silence_it(self):
        self.mouth.say("bad")
        self.mouth.say("good")
        self.until(lambda: self.speaker.played == ["good"])
        self.until(lambda: not self.mouth.talking)


@unittest.skipUnless(np, "needs numpy")
class TestListen(unittest.TestCase):
    """Blocks are numbers here: 9 is "stop", 5 ends a sentence, 1 is someone talking."""

    def listen(self, blocks, talking=(), own_stop=False):
        events, mouth, heard = [], FakeMouth(), queue.Queue()

        class Ears:
            PAUSE_S, hearing = 0.5, False

            def feed(self, block):
                self.hearing = block == 1
                return [np.zeros(voice.RATE)] if block == 5 else []

            def reset(self):
                events.append("reset")

        class Through:
            def feed(self, block):
                return block

        class Stop:
            def feed(self, block):
                return block == 9

        class Talk:
            someone_talking = False

            def stop_now(self):
                events.append("stop")

        def source():
            for i, block in enumerate(blocks):
                mouth.talking, mouth.own_stop = i in talking, own_stop
                yield block

        with redirect_stdout(io.StringIO()):
            talk = Talk()
            voice.listen(source(), Through(), Ears(), Stop(), mouth, talk, heard, clock=lambda: 10.0)
        return events, heard, talk

    def test_a_sentence_with_when_it_began(self):
        events, heard, _ = self.listen([0, 1, 5])
        self.assertEqual(events, [])
        began, sentence = heard.get_nowait()
        self.assertEqual((began, len(sentence)), (10.0 - 1.0 - 0.5, voice.RATE))

    def test_stop_is_heard_while_it_talks_and_nothing_else_is(self):
        events, heard, _ = self.listen([5, 9, 5], talking={0, 1, 2})
        self.assertIn("stop", events)
        self.assertTrue(heard.empty())

    def test_its_own_stop_is_not_an_order(self):
        self.assertNotIn("stop", self.listen([9], talking={0}, own_stop=True)[0])

    def test_knows_when_someone_is_talking(self):
        self.assertTrue(self.listen([0, 1])[2].someone_talking)
        self.assertFalse(self.listen([0, 1, 0])[2].someone_talking)


@unittest.skipUnless(np, "needs numpy")
class TestUnderstand(unittest.TestCase):
    def test_sentences_become_words_in_order(self):
        said, heard = [], queue.Queue()
        for item in ((1.0, "one"), (2.0, ""), (3.0, "three"), None):
            heard.put(item)
        voice.understand(heard, mock.Mock(text=str.upper), mock.Mock(hear=lambda *a: said.append(a)))
        self.assertEqual(said, [("ONE", 1.0), ("", 2.0), ("THREE", 3.0)])


class FakeCard:
    """Stands in for voice_audio's Microphone and Speaker."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def _have_models():
    if np is None:
        return False
    try:
        import miniaudio                                 # noqa: F401
        import sherpa_onnx                               # noqa: F401
    except ImportError:
        return False
    return (voice_speech.MODELS / voice_speech.Voice.FOLDER).exists()


class TestWake(unittest.TestCase):
    def wake(self, model):
        out = io.StringIO()
        with redirect_stdout(out):
            voice.wake(model)
        return out.getvalue()

    def test_gets_the_slow_first_answer_over_with(self):
        model = FakeModel()
        self.assertIn("ready", self.wake(model))
        self.assertEqual(len(model.asked), 1)

    def test_says_so_if_the_model_is_not_there(self):
        model = FakeModel()
        model.down = True
        self.assertIn("written lines only", self.wake(model))


@unittest.skipUnless(_have_models(), "needs sherpa-onnx, miniaudio and models/voice (jetson/setup/voice_models.sh)")
class TestMain(unittest.TestCase):
    """The whole program, real models and threads, with a stand-in sound card and robot."""

    def run_main(self, said, robot, after=5, during=lambda: None):
        """Hears `said` (by the robot's own plain voice), then `after` seconds later the
        microphone is unplugged. during(): runs each 0.1 s, on the microphone's thread."""
        import camera
        import voice_audio
        urls = self.urls = []
        speaker_voice = voice_speech.Voice()
        sound = speaker_voice.tts.generate(said, sid=0, speed=1.0)
        speech = voice_speech.resample(np.array(sound.samples, np.float32), sound.sample_rate)
        hum = np.random.default_rng(0).normal(scale=1e-3, size=len(speech) + (3 + after) * voice.RATE).astype(np.float32)
        hum[3 * voice.RATE:3 * voice.RATE + len(speech)] += speech
        played = []

        class Microphone(FakeCard):
            def __init__(self, rate, name):
                pass

            def __iter__(self):
                for i in range(0, len(hum), rate := voice.RATE // 10):
                    time.sleep(0.1)
                    during()
                    yield hum[i:i + rate]
                raise voice_audio.AudioError("unplugged")

        class Speaker(FakeCard):
            def __init__(self, rate, name):
                pass

            def play(self, samples, still_wanted):
                played.append(len(samples))

        out = io.StringIO()
        with mock.patch.multiple(voice_audio, Microphone=Microphone, Speaker=Speaker), \
                mock.patch.object(voice, "RobotClient", lambda url, password: urls.append(url) or robot), \
                mock.patch.object(camera, "tailscale_ip", lambda: "100.64.0.9"), \
                mock.patch.object(sys, "argv", ["voice.py", "--llm", "http://127.0.0.1:9"]), redirect_stdout(out):
            code = voice.main()
        return code, played, out.getvalue()

    def test_follows_on_command_and_stops_when_the_microphone_dies(self):
        robot = FakeRobot()
        code, played, log = self.run_main("Follow the person in the red shirt.", robot)
        self.assertIn(("follow", "red", None), robot.calls, log)
        self.assertEqual(robot.calls[-1], ("stop",), log)
        self.assertEqual(code, 1)
        self.assertGreaterEqual(len(played), 2, log)     # awake, and picked
        self.assertIn("written lines only", log)         # no model in this test
        self.assertEqual(self.urls, ["http://100.64.0.9:8000"], "not where follow_person.py serves")

    def test_killed_or_its_terminal_closed_it_stops_the_robot(self):
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(sig.name):
                robot, sent = FakeRobot(), []

                def kill_once_following():
                    if robot.now["following"] and not sent:
                        sent.append(sig)
                        os.kill(os.getpid(), sig)
                self.addCleanup(signal.signal, sig, signal.signal(sig, signal.SIG_IGN))
                code, _, log = self.run_main("Follow the person in the red shirt.", robot, 8, kill_once_following)
                self.assertEqual((code, sent), (0, [sig]), log)
                self.assertEqual(robot.calls[-1], ("stop",), log)


if __name__ == "__main__":
    unittest.main()
