"""The follow page's password (web_auth, and follow_person's handler using it).

Runs the real HTTP handler on 127.0.0.1 with a stand-in app, so it checks what
a phone would see: every URL, GET and POST, needs the password.

    python3 -m unittest jetson/test_web_auth.py
"""
import base64
import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jetson"))
for name in ("cv2", "ultralytics"):          # not needed for the handler; absent on the Mac
    if importlib.util.find_spec(name) is None:
        sys.modules[name] = types.SimpleNamespace(YOLO=None)
import follow_person                         # noqa: E402
import web_auth                              # noqa: E402

PASSWORD = "correct horse battery staple"


def basic(user, password):
    """An Authorization header for user:password."""
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


class FakeClock:
    """A clock the test moves by hand, and a sleep that only records."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)


class FakeFeed:
    def latest(self):
        return None                          # /world answers 503 "no world yet"


class FakeApp:
    """What the handler calls on the Follower, recording the buttons pressed."""

    def __init__(self):
        self.feed = FakeFeed()
        self.pressed = []

    def status(self):
        return {"follow": False}

    def frame_after(self, after):
        return b"\xff\xd8jpeg", 1

    def stop(self):
        self.pressed.append("stop")
        return {"ok": True}

    def start_follow(self):
        self.pressed.append("follow")
        return {"ok": True}


class GateTest(unittest.TestCase):
    def setUp(self):
        self.time = FakeClock()
        self.gate = web_auth.PasswordGate(PASSWORD, clock=self.time.clock, sleep=self.time.sleep)

    def test_right_password_any_user(self):
        self.assertEqual(self.gate.check(basic("", PASSWORD)), "ok")
        self.assertEqual(self.gate.check(basic("ty", PASSWORD)), "ok")

    def test_no_header_asks_without_counting_a_guess(self):
        self.assertEqual(self.gate.check(None), "denied")
        self.assertEqual(self.time.slept, [], "a bare first request should not be slowed")

    def test_wrong_password_is_denied_and_slowed(self):
        self.assertEqual(self.gate.check(basic("ty", "wrong")), "denied")
        self.assertEqual(self.time.slept, [web_auth.FAIL_DELAY_S])

    def test_malformed_headers_are_denied(self):
        for header in ("Bearer abc", "Basic !!!not-base64", "Basic " + base64.b64encode(b"nocolon").decode(),
                       basic("ty", PASSWORD[:-1]), basic("ty", PASSWORD + "x")):
            with self.subTest(header=header):
                self.assertEqual(self.gate.check(header), "denied")

    def test_password_containing_a_colon(self):
        gate = web_auth.PasswordGate("a:b", clock=self.time.clock, sleep=self.time.sleep)
        self.assertEqual(gate.check(basic("ty", "a:b")), "ok")

    def test_too_many_wrong_guesses_lock_out_for_a_minute(self):
        for _ in range(web_auth.MAX_FAILS + 1):
            self.gate.check(basic("x", "guess"))
        print(f"\n  after {web_auth.MAX_FAILS + 1} wrong guesses: "
              f"{self.gate.check(basic('ty', PASSWORD))!r} for the right password")
        self.assertEqual(self.gate.check(basic("ty", PASSWORD)), "busy")
        self.time.now += web_auth.FAIL_WINDOW_S + 1
        self.assertEqual(self.gate.check(basic("ty", PASSWORD)), "ok")


class PasswordFileTest(unittest.TestCase):
    def test_reads_one_line_without_the_newline(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pw"
            path.write_text(PASSWORD + "\n")
            self.assertEqual(web_auth.load_password(path), PASSWORD)

    def test_missing_file_means_no_password(self):
        self.assertIsNone(web_auth.load_password("/nonexistent/web_password"))

    def test_empty_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pw"
            path.write_text("  \n")
            with self.assertRaises(web_auth.PasswordFileError):
                web_auth.load_password(path)

    def test_named_file_must_exist(self):
        with self.assertRaises(SystemExit):
            follow_person.password_gate(Path("/nonexistent/web_password"))


class HandlerTest(unittest.TestCase):
    """The page's real handler: every URL is behind the password."""

    def serve(self, gate):
        self.app = FakeApp()
        server = ThreadingHTTPServer(("127.0.0.1", 0), follow_person.make_handler(self.app, gate))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_address[1]}"

    def request(self, method, path, auth=None):
        """(status, headers) for one request."""
        req = urllib.request.Request(self.base + path, method=method,
                                     data=b"{}" if method == "POST" else None)
        if auth:
            req.add_header("Authorization", auth)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.headers

    def test_every_url_needs_the_password(self):
        self.serve(web_auth.PasswordGate(PASSWORD, sleep=lambda s: None))
        urls = [("GET", "/"), ("GET", "/frame"), ("GET", "/status"), ("GET", "/world"),
                ("GET", "/topdown"), ("POST", "/follow"), ("POST", "/stop")]
        for method, path in urls:
            with self.subTest(url=f"{method} {path}"):
                code, headers = self.request(method, path)
                print(f"\n  {method} {path} without password -> {code}", end="")
                self.assertEqual(code, 401)
                self.assertIn("Basic", headers["WWW-Authenticate"])
                code, _ = self.request(method, path, basic("ty", "wrong"))
                self.assertEqual(code, 401)
        self.assertEqual(self.app.pressed, [], "a button ran without the password")

    def test_right_password_reaches_the_app(self):
        self.serve(web_auth.PasswordGate(PASSWORD, sleep=lambda s: None))
        auth = basic("ty", PASSWORD)
        self.assertEqual(self.request("GET", "/status", auth)[0], 200)
        self.assertEqual(self.request("GET", "/frame", auth)[0], 200)
        self.assertEqual(self.request("POST", "/stop", auth)[0], 200)
        self.assertEqual(self.app.pressed, ["stop"])

    def test_no_gate_keeps_the_old_open_page(self):
        self.serve(None)
        self.assertEqual(self.request("GET", "/status")[0], 200)
        self.assertEqual(self.request("POST", "/follow")[0], 200)
        self.assertEqual(self.app.pressed, ["follow"])


if __name__ == "__main__":
    unittest.main()
