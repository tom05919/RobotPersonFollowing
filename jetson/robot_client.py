"""Talks to the follow app (follow_person.py --voice) over HTTP, for voice.py.

    robot = RobotClient("http://100.64.0.1:8000")
    robot.facts()                # what it sees and does now, and "stops": how often it was stopped
    robot.follow("red")          # {"follow": True, "track_id": 3}, or {"follow": False, "code": ...}
    robot.stop()                 # {"follow": False, "stops": 2}

Every failure to get a proper answer is a RobotError. Plain standard library.
"""
import base64
import http.client
import json
import urllib.error
import urllib.request

# Why a "follow" did nothing: the answer's "code". voice_mind.py has the words.
NOBODY = "nobody"                    # no one in the picture
NO_MATCH = "no_match"                # no one in that colour
SEVERAL = "several"                  # more than one: "matches" says how many
UNCLEAR = "unclear"                  # their shirt isn't in the picture: too close
PAGE_CLOSED = "page_closed"          # the follow page, with its Stop button, isn't open anywhere
NO_ROBOT, LATCHED = "no_robot", "latched"     # not plugged in; a key press on the remote holds it
STOPPED_SINCE = "stopped_since"      # someone stopped it after this was asked for

STOP_TRIES = 3               # a stop that doesn't get through is tried again


class RobotError(Exception):
    """The follow app didn't answer, or refused the request."""


class RobotClient:
    def __init__(self, url, password=None, timeout=2.0):
        """password: the follow page's, when it asks for one (any user name works)."""
        self.url, self.timeout = url.rstrip("/"), timeout
        self.headers = {"Content-Type": "application/json"}
        if password:
            self.headers["Authorization"] = "Basic " + base64.b64encode(f"robot:{password}".encode()).decode()

    def follow(self, colour=None, side=None, stops=None):
        """Pick the person in a colour shirt (shirts.COLOURS), or on a side ("left",
        "right", "middle", as the robot sees it), or the nearest; and follow them.
        stops: the count in facts() when this was asked for. Refused if it's grown."""
        wanted = {"colour": colour, "side": side, "stops": stops}
        answer = self._call("/voice/follow", {k: v for k, v in wanted.items() if v is not None})
        if not answer.get("follow") and "code" not in answer:
            raise RobotError(f"refused without a reason: {answer}")
        return answer

    def stop(self):
        for attempt in range(STOP_TRIES):
            try:
                return self._call("/stop", {})
            except RobotError:
                if attempt == STOP_TRIES - 1:
                    raise

    def facts(self):
        return self._call("/voice/facts")

    def _call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data, self.headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as answer:
                got = json.load(answer)
        except (OSError, ValueError, http.client.HTTPException) as e:    # URLError and HTTPError are OSErrors
            raise RobotError(f"{self.url}{path}: {e!r}") from e
        if not isinstance(got, dict):
            raise RobotError(f"{self.url}{path}: answered {got!r}")
        return got
