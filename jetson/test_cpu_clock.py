"""cpu_clock: the request that keeps the CPU clock up.

    python3 -m unittest jetson/test_cpu_clock.py

The first class runs anywhere, with the system call stood in for. The second
asks the real kernel and is skipped off Linux.
"""
import errno
import struct
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu_clock   # noqa: E402

ON_LINUX = sys.platform.startswith("linux")


def on_a_jetson():
    """As if on the Jetson: Linux, aarch64."""
    return mock.patch.multiple(cpu_clock, sys=mock.Mock(platform="linux"),
                               platform=mock.Mock(machine=lambda: "aarch64"))


class TestHold(unittest.TestCase):
    def test_it_asks_for_a_floor_and_leaves_the_policy_alone(self):
        calls = []
        with on_a_jetson():
            cpu_clock.hold(syscall=lambda *a: calls.append(a))
        (number, who, attr, flags), = calls
        size, policy, sched_flags, nice, priority, _, _, _, util_min, util_max = struct.unpack(
            cpu_clock.SCHED_ATTR, attr)
        print(f"\n    syscall {number} for thread {who}: size {size}, flags {sched_flags:#x}, "
              f"util_min {util_min}, util_max {util_max}")
        self.assertEqual((number, who, flags), (274, cpu_clock.THIS_THREAD, 0))
        self.assertEqual(size, 56)                           # what the kernel calls SCHED_ATTR_SIZE_VER1
        self.assertEqual(sched_flags, 0x08 | 0x10 | 0x20)    # keep policy, keep params, clamp min
        self.assertEqual((policy, nice, priority), (0, 0, 0))
        self.assertEqual(util_min, cpu_clock.FULLY_BUSY)

    def test_a_refusal_says_why(self):
        def refuse(*a):
            raise OSError(errno.EPERM, "Operation not permitted")
        with on_a_jetson(), self.assertRaises(cpu_clock.NotHeld) as caught:
            cpu_clock.hold(syscall=refuse)
        print(f"\n    {caught.exception}")
        self.assertEqual(caught.exception.errno, errno.EPERM)
        self.assertIn("Operation not permitted", str(caught.exception))

    def test_off_linux_it_says_so_and_calls_nothing(self):
        calls = []
        with mock.patch.multiple(cpu_clock, sys=mock.Mock(platform="darwin"),
                                 platform=mock.Mock(machine=lambda: "arm64")):
            with self.assertRaises(cpu_clock.NotHeld) as caught:
                cpu_clock.hold(syscall=lambda *a: calls.append(a))
        print(f"\n    {caught.exception}")
        self.assertEqual(calls, [])
        self.assertIn("darwin", str(caught.exception))

    def test_held_reads_the_floor_back(self):
        def answer(number, who, attr, size, flags):
            self.assertEqual((number, size), (275, cpu_clock.SCHED_ATTR_SIZE))
            attr.raw = struct.pack(cpu_clock.SCHED_ATTR, 56, 0, 0, 0, 0, 0, 0, 0, 700, 1024)
        with on_a_jetson():
            self.assertEqual(cpu_clock.held(syscall=answer), 700)


@unittest.skipUnless(ON_LINUX, "needs the Linux kernel")
class TestHoldOnLinux(unittest.TestCase):
    def test_this_thread_and_one_started_after_are_held(self):
        seen = {}

        def work():
            seen["before"] = cpu_clock.held()
            cpu_clock.hold()
            seen["after"] = cpu_clock.held()
            child = threading.Thread(target=lambda: seen.update(child=cpu_clock.held()))
            child.start()
            child.join()

        worker = threading.Thread(target=work)               # not the test runner's own thread
        worker.start()
        worker.join()
        print(f"\n    floor before {seen['before']}, after {seen['after']}, "
              f"in a thread started after {seen['child']}; the test's own thread {cpu_clock.held()}")
        self.assertEqual(seen["after"], cpu_clock.FULLY_BUSY)
        self.assertEqual(seen["child"], cpu_clock.FULLY_BUSY)
        self.assertEqual(cpu_clock.held(), seen["before"])   # other threads are left alone


if __name__ == "__main__":
    unittest.main()
