"""Keep the CPU clock up for this program's threads (Linux, no root needed).

The Jetson's governor (schedutil) sets the clock of each group of cores by
how busy its cores look. The follow loop, spread over a few threads, leaves
no core looking busy, so the clock falls from 1.34 GHz to as low as 0.73 and
every step takes longer: the threads then gain little or nothing
(docs/2026-12-12-frame-rate.md).

hold() asks the kernel to count the calling thread as fully busy whenever it
runs: a utilization clamp (sched_setattr, sched_util_min). Threads started
afterwards inherit it, so call it first. Cores with nothing to run still
idle; only the clock of the cores in use stays up.

    import cpu_clock
    cpu_clock.hold()          # raises cpu_clock.NotHeld where it can't
"""
import ctypes
import os
import platform
import struct
import sys

# The system calls' numbers, by machine (asm-generic/unistd.h, x86 syscall_64.tbl).
SYS_SCHED_SETATTR = {"aarch64": 274, "x86_64": 314}
SYS_SCHED_GETATTR = {"aarch64": 275, "x86_64": 315}
# struct sched_attr (linux/sched/types.h): size, policy, flags, nice, priority,
# runtime, deadline, period, util_min, util_max.
SCHED_ATTR = "=IIQiIQQQII"
SCHED_ATTR_SIZE = struct.calcsize(SCHED_ATTR)
SCHED_FLAG_KEEP_POLICY, SCHED_FLAG_KEEP_PARAMS, SCHED_FLAG_UTIL_CLAMP_MIN = 0x08, 0x10, 0x20
FULLY_BUSY = 1024                          # the kernel's scale for "all of a core"
THIS_THREAD = 0


class NotHeld(OSError):
    """The clock could not be held up: not Linux, or the kernel refused."""


def _number(table):
    machine = platform.machine()
    if not sys.platform.startswith("linux") or machine not in table:
        raise NotHeld(f"no utilization clamp on {sys.platform} {machine}")
    return table[machine]


def _libc_syscall(*args):
    """The system call. Raises OSError with the kernel's reason."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(*args) != 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))


def hold(util=FULLY_BUSY, syscall=_libc_syscall):
    """Count this thread as `util` of 1024 busy at least, whenever it runs.
    Its scheduling policy and priority are left as they are."""
    attr = struct.pack(SCHED_ATTR, SCHED_ATTR_SIZE, 0,
                       SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN,
                       0, 0, 0, 0, 0, util, 0)
    try:
        syscall(_number(SYS_SCHED_SETATTR), THIS_THREAD, attr, 0)
    except NotHeld:
        raise
    except OSError as e:
        raise NotHeld(e.errno, f"the kernel refused the utilization clamp: {e.strerror}") from e


def held(syscall=_libc_syscall):
    """This thread's floor, of 1024 (0 when nothing holds its clock up)."""
    attr = ctypes.create_string_buffer(SCHED_ATTR_SIZE)
    syscall(_number(SYS_SCHED_GETATTR), THIS_THREAD, attr, SCHED_ATTR_SIZE, 0)
    return struct.unpack(SCHED_ATTR, attr.raw)[8]
