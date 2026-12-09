"""A password in front of the follow page, so it can sit behind a public link.

The page shows the camera and drives the robot, so once it is reachable from
the internet (a Tailscale Funnel or Cloudflare tunnel) every URL needs the
password: the page, /frame, /world, /status and every button (POST).

It uses HTTP Basic authentication. The browser asks for the password once and
then sends it with every request the page makes, so follow_page.html needs no
change. Basic sends the password in the clear, so use it only behind https
(Funnel and Cloudflare both give https); on the Tailscale address the traffic
is already encrypted by WireGuard.

The password lives in a file outside git (default ~/.config/carlab/web_password,
one line, chmod 600). Any user name is accepted; only the password counts.
"""
import base64
import binascii
import hmac
import threading
import time
from pathlib import Path

DEFAULT_PASSWORD_FILE = Path.home() / ".config" / "carlab" / "web_password"
REALM = "robot"
FAIL_DELAY_S = 1.0          # each wrong password waits this long before its answer
MAX_FAILS = 20              # more wrong passwords than this ...
FAIL_WINDOW_S = 60.0        # ... within this long, and every login is refused until it passes


class PasswordFileError(Exception):
    """The password file is there but unusable (empty)."""


def load_password(path):
    """The password in `path` (surrounding whitespace dropped), or None if there is no file.

    An empty file raises PasswordFileError: an empty password would let anyone in.
    """
    path = Path(path).expanduser()
    if not path.exists():
        return None
    password = path.read_text(encoding="utf-8").strip()
    if not password:
        raise PasswordFileError(f"{path} is empty")
    return password


class PasswordGate:
    """Checks the Authorization header of each request against one password.

    password: the shared password. clock / sleep: time.monotonic and time.sleep,
    swapped out in tests.
    """

    def __init__(self, password, clock=time.monotonic, sleep=time.sleep):
        self._password = password.encode("utf-8")
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._fails = []        # times of recent wrong passwords, oldest first

    def check(self, authorization):
        """Answer one request: 'ok', 'denied' (ask again) or 'busy' (too many wrong guesses).

        authorization: the request's Authorization header, or None.
        """
        if self._too_many_fails():
            return "busy"
        password = _basic_password(authorization)
        # compare_digest takes the same time however many characters match,
        # so the answer time gives nothing away.
        if password is not None and hmac.compare_digest(password, self._password):
            return "ok"
        if authorization is not None:        # a real guess, not the browser's first bare request
            with self._lock:
                self._fails.append(self._clock())
            self._sleep(FAIL_DELAY_S)
        return "denied"

    def _too_many_fails(self):
        """True while more than MAX_FAILS wrong passwords came in the last FAIL_WINDOW_S."""
        with self._lock:
            cutoff = self._clock() - FAIL_WINDOW_S
            while self._fails and self._fails[0] < cutoff:
                self._fails.pop(0)
            return len(self._fails) > MAX_FAILS


def _basic_password(authorization):
    """The password bytes in a 'Basic base64(user:password)' header, or None if it isn't one."""
    if not authorization:
        return None
    scheme, _, encoded = authorization.partition(" ")
    if scheme.lower() != "basic":
        return None
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True)
    except (binascii.Error, ValueError):
        return None
    _user, sep, password = decoded.partition(b":")
    return password if sep else None


def refuse(handler, verdict):
    """Send the answer for a request the gate didn't let in.

    handler: the BaseHTTPRequestHandler. verdict: 'denied' or 'busy' from check().
    """
    if verdict == "busy":
        body = b'{"error": "Too many wrong passwords. Try again in a minute."}'
        handler.send_response(429)
        handler.send_header("Retry-After", str(int(FAIL_WINDOW_S)))
    else:
        body = b'{"error": "Password needed."}'
        handler.send_response(401)
        # This header makes the browser show its password box.
        handler.send_header("WWW-Authenticate", f'Basic realm="{REALM}", charset="UTF-8"')
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)
