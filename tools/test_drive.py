"""tools/drive.py's key loop, fed keys through a pseudo-terminal.

    python3 -m unittest tools/test_drive.py
"""
import asyncio
import contextlib
import io
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drive   # noqa: E402


async def run_loop(script, **kwargs):
    """Run control_loop with a pty as its terminal. script: [(seconds to wait, keys to type)].
    Returns [(time, packet)] it sent."""
    master, slave = os.openpty()
    sent, t0 = [], time.monotonic()

    async def send(packet):
        sent.append((time.monotonic() - t0, packet))

    async def typist():
        for wait, keys in script:
            await asyncio.sleep(wait)
            os.write(master, keys.encode())

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            await asyncio.wait_for(asyncio.gather(drive.control_loop(send, fd=slave, **kwargs),
                                                  typist()), timeout=10)
    finally:
        os.close(master)
        os.close(slave)
    return sent


class TestDriveLoop(unittest.TestCase):
    def test_normal_mode_refreshes_stop(self):
        sent = asyncio.run(run_loop([(1.0, "x")]))
        idle = [p for t, p in sent if t < 1.0]
        self.assertGreaterEqual(len(idle), 8)              # stop re-sent 10x per second
        self.assertTrue(all(p == drive.STOP for p in idle))

    def test_estop_is_silent_until_space(self):
        sent = asyncio.run(run_loop([(2.0, "\x1b[A"), (0.5, " "), (0.5, "x")], estop=True))
        self.assertEqual([p for t, p in sent if t < 2.4], [])        # nothing, even for Up
        stops = [p for t, p in sent if 2.4 < t < 2.9]
        self.assertEqual(stops, [drive.STOP] * 3)
        self.assertTrue(all(p == drive.STOP for _, p in sent))


if __name__ == "__main__":
    unittest.main()
