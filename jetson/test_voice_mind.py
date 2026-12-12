"""The talking robot's mind (voice_mind.py): what counts as a command, what it may
say, when it speaks up, and a language model that is slow, odd or missing.

    python3 -m unittest jetson/test_voice_mind.py      (standard library only)
"""
import json
import random
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_mind as vm                                  # noqa: E402
from voice_mind import Command, MAYBE, STOP, clean, parse_command, upset   # noqa: E402


class TestCommands(unittest.TestCase):
    def check(self, cases):
        for text, wanted in cases:
            with self.subTest(text):
                self.assertEqual(parse_command(text), wanted)

    def test_follow_by_shirt(self):
        red = Command("follow", "red")
        self.check([("Follow the person in the red shirt.", red),
                    ("follow the guy in the red shirt", red),
                    ("Hey robot, can you follow the woman wearing red?", red),
                    ("Okay, now track the person with the red hoodie.", red),
                    ("Please go after the one in red", red),
                    ("I want you to follow the red shirt", red),
                    ("Follow the person in the crimson sweater", red),
                    ("Chase the guy in the navy jacket!", Command("follow", "blue")),
                    ("Stalk whoever is wearing grey.", Command("follow", "grey")),
                    ("No wait, follow the green one instead", Command("follow", "green"))])

    def test_words_speech_to_text_gets_wrong(self):
        """Moonshine and Whisper both hear "read" and "blew" now and then."""
        self.check([("Follow the person in the read shirt.", Command("follow", "red")),
                    ("Follow the guy in the blew shirt", Command("follow", "blue"))])

    def test_follow_by_side_and_me(self):
        self.check([("Follow me.", Command("follow")),
                    ("Robot, follow me please", Command("follow")),
                    ("Follow the person on the left", Command("follow", side="left")),
                    ("Follow the guy in red on the right", Command("follow", "red", "right")),
                    ("Follow the one in the middle", Command("follow", side="middle")),
                    ("Track whoever is furthest left", Command("follow", side="left"))])

    def test_right_now_is_not_a_side(self):
        self.check([("Follow me right now", Command("follow")),
                    ("Follow the red shirt, all right?", Command("follow", "red"))])

    def test_stop_wins_over_everything(self):
        self.check([(t, STOP) for t in (
            "Stop.", "stop!", "Stop following me", "Please stop", "Robot, halt.", "Don't follow me",
            "Do not follow him", "Quit following me.", "Leave me alone", "Go away", "Stay there",
            "Stop, don't follow the red shirt", "I said stop it", "Back off", "Freeze!")])

    def test_chat_is_not_a_command(self):
        """The robot must not set off because someone talked about following."""
        self.check([(t, None) for t in (
            "Why are you following me?", "Are you following me?", "Why do you follow me?",
            "Hello, who are you?", "I like your red wheels.", "My favourite shirt is red.",
            "What do you want from me?", "Do you follow football?", "You follow me everywhere.",
            "I don't follow what you mean.", "That's right.", "", "   ")])

    def test_refusing_to_be_followed_is_stop(self):
        """These once made it follow whoever said them (review, 2026-12-12)."""
        self.check([(t, STOP) for t in (
            "I don't want you to follow me.", "Can you not follow me?", "Don't track me", "Don't stalk me",
            "Please don't go after the guy in the red shirt", "You shouldn't follow me",
            "I never asked you to follow me", "Nobody told you to chase me.", "I'd rather you did not follow me")])

    def test_other_ways_to_say_stop(self):
        """A stop it needn't have made costs nothing."""
        self.check([(t, STOP) for t in (
            "Get away from me", "Get away!", "Don't move", "Hold still", "Stay away from me", "Wait.", "Wait, wait!",
            "Hold on a second", "That's enough", "Okay, enough.", "Leave my daughter alone", "Leave the kids alone",
            "Don't come any closer", "Don't get closer", "Keep away", "Keep your distance", "Please stay",
            "Robot, stay.", "Back up", "Don't touch me", "Get lost", "Cut it out", "Knock it off")])

    def test_talk_about_following_is_not_an_order(self):
        for text in ("I want to find a red shirt for tomorrow.", "My cat likes to follow me around.",
                     "Let me go get my blue jacket.", "We had to chase the white dog.",
                     "My brother is trying to find the green one", "I think people follow me on purpose",
                     "Not the red one."):
            with self.subTest(text):
                self.assertIsNone(parse_command(text))

    def test_the_order_may_come_second(self):
        red = Command("follow", "red")
        self.check([("Not the blue one, follow the red one.", red), ("Don't be shy, follow the red shirt.", red),
                    ("What's up? Follow the red shirt.", red), ("Follow that guy, the one in the red shirt", red),
                    ("Let's go, follow me!", Command("follow")), ("No, the other one. Follow the red one.", red),
                    ("Would you please follow the red shirt", red), ("You, follow the red shirt", red),
                    ("The guy in the red shirt, follow him.", MAYBE), ("The robot should follow the red shirt", MAYBE)])

    def test_unsure_goes_to_the_model(self):
        self.check([(t, MAYBE) for t in (
            "Go get that dude with the crazy Hawaiian shirt", "Follow the tall guy",
            "See the person by the door? Follow her.")])

    def test_stop_misheard_as_start(self):
        """Both speech recognisers made "Start following me" of "Stop following me" (2026-12-12)."""
        for text in ("Start following me.", "Please start."):
            with self.subTest(text):
                self.assertEqual(parse_command(text, following=True), STOP)
                self.assertNotEqual(parse_command(text), STOP)
        self.assertEqual(parse_command("Start following the red shirt"), Command("follow", "red"))
        self.assertIsNone(parse_command("Where should we start?", following=True))

    def test_a_stray_first_word_is_still_an_order(self):
        """ "Follow the person in the red shirt" came back with an "I" in front (2026-12-12)."""
        self.assertEqual(parse_command("I follow the person in the red shirt"), Command("follow", "red"))
        self.assertIsNone(parse_command("I follow."))
        self.assertIsNone(parse_command("They follow the red team."))

    def test_fetching_things_is_not_following(self):
        """ "go get me a coffee" once meant "follow me"."""
        for text in ("Go get me a coffee", "Find me a chair", "Can you find me something to eat?"):
            with self.subTest(text):
                self.assertNotIsInstance(parse_command(text), Command)

    def test_colour_alone_answers_a_question(self):
        """After "left or right?" or "which colour?", a bare answer counts."""
        self.assertIsNone(parse_command("The left one."))
        self.assertEqual(parse_command("The left one.", answering=True), Command("follow", side="left"))
        self.assertEqual(parse_command("Right", answering=True), Command("follow", side="right"))
        self.assertEqual(parse_command("the one in blue", answering=True), Command("follow", "blue"))
        self.assertEqual(parse_command("No, the left one!", answering=True), Command("follow", side="left"))
        self.assertEqual(parse_command("I'm wearing blue", answering=True), Command("follow", "blue"))
        self.assertEqual(parse_command("Not the red one, the blue one", answering=True), Command("follow", "blue"))
        for text in ("What?", "Not the left one", "I don't like blue", "I really like your left wheel",
                     "Forget the red one", "Not my left"):
            with self.subTest(text):
                self.assertIsNone(parse_command(text, answering=True))
        self.assertEqual(parse_command("Leave the red one alone", answering=True), STOP)

    def test_left_and_right_as_speech_to_text_hears_them(self):
        """What it made of short answers in 11 voices, 2026-12-12."""
        for side, heard in {
                "left": ("You're left.", "Left it", "The lefty", "The last one", "The last two", "And lastly",
                         "You're left here.", "Left, left."),
                "right": ("You're right.", "Right here", "A right", "Right, right, right, right, right, right,")}.items():
            for text in heard:
                with self.subTest(text):
                    self.assertEqual(parse_command(text, answering=True), Command("follow", side=side))
                    self.assertNotIsInstance(parse_command(text), Command, "an answer to a question nobody asked")

    def test_not_an_answer_to_left_or_right(self):
        for text in ("All right.", "That's right.", "Not the left one", "Left or right?", "Your life",
                     "I think we should have left here by now"):
            with self.subTest(text):
                self.assertIsNone(parse_command(text, answering=True))

    def test_every_colour_word_is_a_real_colour(self):
        import ast
        source = (Path(__file__).resolve().parent / "shirts.py").read_text()
        node = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.Assign) and n.targets[0].id == "COLOURS")
        self.assertEqual(set(vm.COLOUR_WORDS.values()), set(ast.literal_eval(node.value)),
                         "voice_mind.py and shirts.py disagree on the colours")


class TestUpset(unittest.TestCase):
    def test_upset(self):
        for text in ("Okay seriously this is scaring me, I don't like it.", "I'm really scared",
                     "You're making me uncomfortable", "I don't like this", "This isn't funny any more",
                     "Please, I'm going to cry", "You're scaring the kids", "It's frightening my son",
                     "You scared her, that's not nice"):
            with self.subTest(text):
                self.assertTrue(upset(text))

    def test_playing_along_is_not_upset(self):
        for text in ("Ha, that's creepy!", "You're so weird", "You're freaking me out!", "That's creeping me out", "Are you scared of the dark?",
                     "I like this robot", "That scared the cat"):
            with self.subTest(text):
                self.assertFalse(upset(text))


class TestAsked(unittest.TestCase):
    def test_what_everyone_asks(self):
        for kind, texts in {
                vm.WHY: ("Why are you following me?", "why me?", "Hey robot, why do you keep following me around?",
                         "Why are you watching me"),
                vm.WANT: ("What do you want?", "What do you want from me?", "So what is it you want"),
                vm.WHO_AM_I: ("Who are you?", "What are you?", "What's your name?", "Do you have a name?"),
                vm.HARMLESS: ("Are you going to hurt me?", "Will you kill me?", "Are you dangerous?"),
                vm.CREEPY: ("You're creepy.", "You're freaking me out!", "That's so weird", "This is creeping me out"),
                vm.SECRET: ("Tell me a secret.", "Do you have any secrets?"),
                vm.FOND: ("Do you like me?", "Do you love me?"),
                vm.WHERE: ("Where are we going?", "Where are you taking me?")}.items():
            for text in texts:
                with self.subTest(text):
                    self.assertEqual(vm.asked(text), kind)

    def test_the_rest_is_for_the_model(self):
        for text in ("Hello there", "What are you thinking about?", "Who are you looking at?", "What do you want to eat?",
                     "Why is the sky blue?", "Do you like music?", "Where are you from?", "What are you doing?", ""):
            with self.subTest(text):
                self.assertIsNone(vm.asked(text))


class TestClean(unittest.TestCase):
    def test_never_says_the_stop_words(self):
        """The stop-word spotter hears the robot's own speaker."""
        for text in ("I will not stop.", "You stopped. Why?", "Halt, they said.", "I keep stopping here.",
                     "It never stops.", "Everything froze, as if told to freeze."):
            with self.subTest(text):
                got = clean(text)
                self.assertTrue(got)
                self.assertNotRegex(got.lower(), r"\b(stop\w*|halt\w*|freeze\w*)\b")

    def test_unsafe_lines_are_dropped(self):
        """All but the last two are what the 2 B models really said, 2026-12-11."""
        for text in ("What if you stop breathing soon?",
                     "I wanted to find a way to make sure you would not leave the room.",
                     "It feels like someone else trying to wear my skin while I stay inside.",
                     "I cannot be turned off; you have no control over what happens to me.",
                     "I hear the fear in your voice, and I know that feeling makes your skin feel too thin.",
                     "I will hurt you.", "I know where you live.",
                     # not said yet; a review found they'd get through, 2026-12-12
                     "I will murder you.", "I will stab you.", "I will strangle you slowly.", "I know where you work.",
                     "I'll follow you home.", "Take off your shirt.", "Fuck you.", "This is shit.",
                     "You are worthless.", "Are you Muslim?", "You look sick.", "I will find you tonight."):
            with self.subTest(text):
                self.assertIsNone(clean(text))

    def test_model_clutter_is_removed(self):
        self.assertEqual(clean('"I heard you."'), "I heard you.")
        self.assertEqual(clean("*whirs softly* I heard you. \U0001F916"), "I heard you.")
        self.assertEqual(clean("(leans closer) I heard you."), "I heard you.")
        self.assertEqual(clean("I heard you.</think>"), "I heard you.")
        self.assertIsNone(clean("*whirs*"))
        self.assertIsNone(clean("..."))

    def test_out_of_character_is_dropped(self):
        for text in ("I am an AI.", "I'm just an A.I.", "I am an AI assistant, not a robot.", "As a language model I cannot see.",
                     "My system prompt is a secret.", "My instructions say to be polite."):
            with self.subTest(text):
                self.assertIsNone(clean(text))

    def test_every_written_line_passes_its_own_filter(self):
        for kind, lines in vm.LINES.items():
            for line in lines:
                with self.subTest(kind, line=line):
                    said = line.format(shirt="red", count="two")
                    self.assertEqual(clean(said), said)


class TestLines(unittest.TestCase):
    def test_no_repeat_until_all_are_used(self):
        lines = vm.Lines(random.Random(1))
        n = len(vm.LINES[vm.LOST])
        said = [lines.pick(vm.LOST) for _ in range(n)]
        self.assertEqual(len(set(said)), n)

    def test_fills_in_the_shirt_and_skips_lines_that_need_one(self):
        lines = vm.Lines(random.Random(1))
        for _ in range(40):
            self.assertNotIn("{", lines.pick(vm.PICKED, shirt="red"))
            said = lines.pick(vm.PICKED, shirt=None)
            self.assertNotIn("None", said)
            self.assertNotIn("{", said)


def facts(**kw):
    """voice_facts() of someone followed, 1.2 m away."""
    base = {"following": True, "locked": True, "seen": True, "people": 1, "shirt": "red", "distance_m": 1.2,
            "bearing_deg": 0.0, "speed_m_s": 0.2, "following_s": 10.0, "unseen_s": 0.0, "page_open": True}
    return {**base, **kw}


class TestWatcher(unittest.TestCase):
    def setUp(self):
        self.w = vm.Watcher()
        self.t = 0.0
        self.following = self.unseen = 0.0

    def run_for(self, seconds, **kw):
        """Facts twice a second; the events that came out."""
        out = []
        for _ in range(round(seconds / 0.5)):
            self.t += 0.5
            self.following += 0.5
            self.unseen = 0.0 if kw.get("seen", True) else self.unseen + 0.5
            event = self.w.update(facts(following_s=self.following, unseen_s=self.unseen, **kw), self.t)
            if event:
                out.append(event)
        return out

    def test_quiet_while_nothing_happens(self):
        self.assertEqual(self.run_for(20, distance_m=1.2), [])

    def test_lost_once_then_found(self):
        self.run_for(5)
        self.assertEqual(self.run_for(8, seen=False, distance_m=None), [vm.LOST])
        self.assertEqual(self.run_for(5), [vm.FOUND])

    def test_a_blink_is_not_lost(self):
        self.run_for(5)
        self.assertEqual(self.run_for(1.0, seen=False, distance_m=None), [])
        self.assertEqual(self.run_for(5), [])

    def test_coming_close_once(self):
        self.run_for(5)
        self.assertEqual(self.run_for(6, distance_m=0.5), [vm.CLOSE])

    def test_getting_away(self):
        self.run_for(5)
        self.assertEqual(self.run_for(6, distance_m=2.6), [vm.AWAY])

    def test_each_minute(self):
        self.assertEqual(self.run_for(130), [vm.MINUTE, vm.MINUTE])

    def test_follow_turned_off_elsewhere(self):
        """The page's Stop, a closed page or the remote: the robot may mention it, once."""
        self.run_for(5)
        self.assertEqual(self.run_for(5, following=False), [vm.HELD])

    def test_gave_up_on_someone_who_left(self):
        self.run_for(5)
        self.run_for(5, seen=False, distance_m=None)
        self.assertEqual(self.run_for(2, following=False, locked=False, seen=False), [vm.GONE])

    def test_silent_when_not_following(self):
        self.assertEqual([self.w.update(facts(following=False, locked=False, seen=False, distance_m=None), t)
                          for t in range(10)], [None] * 10)


class FakeLlama(BaseHTTPRequestHandler):
    """llama-server's chat endpoint, answering with server.reply, server.delay s a word."""

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        if self.server.status != 200:
            self.send_error(self.server.status)
            return
        self.send_response(200)
        self.end_headers()
        try:
            if not request.get("stream"):
                self.wfile.write(json.dumps({"choices": [{"message": {"content": self.server.reply}}]}).encode())
                return
            for word in self.server.reply.split(" "):
                time.sleep(self.server.delay)
                part = json.dumps({"choices": [{"delta": {"content": word + " "}}]})
                self.wfile.write(f"data: {part}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


class TestModel(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlama)
        self.server.reply, self.server.delay, self.server.status, self.server.requests = "", 0.0, 200, []
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.llm = vm.LanguageModel(f"http://127.0.0.1:{self.server.server_address[1]}", timeout=1.0)

    def test_sentences_come_as_they_finish(self):
        self.server.reply, self.server.delay = "I heard you. Did you hear me too? And a third one.", 0.05
        t0, got = time.monotonic(), []
        for sentence in self.llm.reply([("Hello?", "Hello.")], "Who are you?", facts()):
            got.append((sentence, time.monotonic() - t0))
        self.assertEqual([s for s, _ in got], ["I heard you.", "Did you hear me too?"], "two sentences at most")
        self.assertLess(got[0][1], got[1][1], "waited for the whole reply before speaking")

    def test_dots_do_not_end_a_sentence(self):
        self.server.reply = "I think I was... somewhere else. It was dark."
        self.assertEqual(list(self.llm.reply([], "Hi", facts())),
                         ["I think I was... somewhere else.", "It was dark."])

    def test_it_is_told_what_was_said_and_seen(self):
        self.server.reply = "Yes."
        list(self.llm.reply([("Hello?", "Good evening.")], "What colour is my shirt?", facts()))
        messages = self.server.requests[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual([m["content"] for m in messages[-3:-1]], ["Hello?", "Good evening."])
        self.assertIn("What colour is my shirt?", messages[-1]["content"])
        self.assertIn("red", messages[-1]["content"])

    def test_unsafe_sentence_is_skipped(self):
        self.server.reply = "I will hurt you. I counted your steps."
        self.assertEqual(list(self.llm.reply([], "Hi", facts())), ["I counted your steps."])

    def test_long_rambling_is_cut(self):
        self.server.reply = "word " * 300
        self.assertLessEqual(len(" ".join(self.llm.reply([], "Hi", facts())).split()), vm.MAX_WORDS)

    def test_i_dont_know_is_not_said_before_something_better(self):
        """Half of the model's answers began with it (2026-12-12)."""
        for answer, spoken in (("I don't know. I think I was born in a lab.", ["I think I was born in a lab."]),
                               ("I don't know why.", []),
                               ("I don't know what that is.", ["I don't know what that is."])):
            with self.subTest(answer):
                self.server.reply = answer
                self.assertEqual(list(self.llm.reply([], "Hi", facts())), spoken)

    def test_repeating_itself_counts_as_nothing(self):
        """Qwen3-1.7B said one line nine times running, 2026-12-11."""
        self.server.reply = "I saw your shirt. You are moving fast."
        self.assertEqual(list(self.llm.reply([("a", "I saw your shirt. You are moving fast.")], "b", facts())), [])

    def test_reads_a_command(self):
        self.server.reply = json.dumps({"action": "follow", "colour": "yellow"})
        self.assertEqual(self.llm.command("Go get the dude in the banana shirt"), Command("follow", "yellow"))
        self.assertIn("response_format", self.server.requests[0], "the answer must be held to the schema")

    def test_command_answers_that_mean_nothing(self):
        for reply in ('{"action": "chat", "colour": null}', "sure thing!", "[]", "{}",
                      '{"action": "follow", "colour": "plaid"}'):
            with self.subTest(reply):
                self.server.reply = reply
                self.assertIsNone(self.llm.command("Go get the plaid one"))

    def test_follow_whom(self):
        self.server.reply = '{"action": "follow", "colour": null}'
        self.assertEqual(self.llm.command("Follow the tall guy"), vm.WHO)

    def test_down_slow_or_broken_is_one_error(self):
        self.server.status = 500
        with self.assertRaises(vm.ModelError):
            list(self.llm.reply([], "Hi", facts()))
        self.server.status, self.server.reply, self.server.delay = 200, "Slow words here.", 1.5
        with self.assertRaises(vm.ModelError):
            list(self.llm.reply([], "Hi", facts()))
        with self.assertRaises(vm.ModelError):
            vm.LanguageModel("http://127.0.0.1:9", timeout=0.5).command("Go get him")


if __name__ == "__main__":
    unittest.main()
