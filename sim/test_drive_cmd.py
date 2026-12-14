"""The sim's copy of the Jetson drive command (sim/drive_cmd.py) must behave like
the firmware's (firmware/APP/drive_cmd.c). This compiles the C file for the Mac
and runs both on the same random events.

    python3 -m unittest sim/test_drive_cmd.py
"""
import ctypes
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from drive_cmd import (DRIVE_SPEED_LIMIT, DRIVE_TURN_LIMIT, DriveCmd,   # noqa: E402
                       NO_CHANGE, ENTER, EXIT)


def load_c():
    out = Path(tempfile.mkdtemp()) / "libdrive_cmd.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O0", "-o", str(out),
                    str(ROOT / "firmware/APP/drive_cmd.c")], check=True)
    lib = ctypes.CDLL(str(out))
    lib.DriveCmd_Parse.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
                                   ctypes.POINTER(ctypes.c_int)]
    lib.DriveCmd_PostVelocity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.DriveCmd_SpeedCounts.restype = ctypes.c_float
    lib.DriveCmd_TurnPush.argtypes = [ctypes.c_float, ctypes.c_int]
    return lib


def c_parse(lib, text):
    s, t = ctypes.c_int(7), ctypes.c_int(7)
    if lib.DriveCmd_Parse(text.encode(), ctypes.byref(s), ctypes.byref(t)):
        return s.value, t.value
    return None


class TestParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_c()

    def test_parse_matches(self):
        py = DriveCmd()
        cases = ["$V,300,-45#", "$V,-120,0#", "$V,abc#", "$V,300#", "$V,300,1x#",
                 "$V,300,10", "$V,,10#", "$V,-,10#", "$1,0,0,0,0,0,0,0,0,0#",
                 "$V,99999,-999#", "$V,-9999999999,9999999999#", "$V,0,0#xyz", "V,1,2#", ""]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(py.parse(text), c_parse(self.c, text))

    def test_on_packet_matches(self):
        c, py = self.c, DriveCmd()
        c.DriveCmd_Reset()
        c.DriveCmd_OnPacket.argtypes = [ctypes.c_char_p, ctypes.c_int]
        for text, accept in [("$V,250,-30#", 1), ("$V,junk#", 1), ("$0,0,0,0,0,0,0,0,0,0#", 1),
                             ("$V,250,0#", 1), ("$V,100,0#", 0), ("$3,0,0,0,0,0,0,0,0,0#", 0)]:
            with self.subTest(text=text, accept=accept):
                self.assertEqual(py.on_packet(text, accept), c.DriveCmd_OnPacket(text.encode(), accept))
                self.assertEqual(py.tick(), c.DriveCmd_Tick())
                self.assertEqual((py.cmd_speed(), py.latched(), py.active()),
                                 (c.DriveCmd_CmdSpeed(), c.DriveCmd_Latched(), c.DriveCmd_Active()))

    def test_random_events_match(self):
        c, py = self.c, DriveCmd()
        c.DriveCmd_Reset()
        rng = random.Random(1)
        names = {NO_CHANGE: "no change", ENTER: "enter", EXIT: "exit"}
        for step in range(20000):
            roll = rng.random()
            if roll < 0.08:
                s, t = rng.randint(-DRIVE_SPEED_LIMIT, DRIVE_SPEED_LIMIT), rng.randint(-DRIVE_TURN_LIMIT, DRIVE_TURN_LIMIT)
                c.DriveCmd_PostVelocity(s, t)
                py.post_velocity(s, t)
            elif roll < 0.09:
                c.DriveCmd_PostKey()
                py.post_key()
            # one control-loop tick
            ev_c, ev_py = c.DriveCmd_Tick(), py.tick()
            self.assertEqual(names[ev_py], names[ev_c], f"tick event at step {step}")
            gyro = rng.uniform(-3000, 3000) if rng.random() < 0.5 else rng.gauss(7.5, 40)
            off = int(rng.random() < 0.01)
            push_c, push_py = c.DriveCmd_TurnPush(gyro, off), py.turn_push(gyro, off)
            self.assertLessEqual(abs(push_c - push_py), 1, f"turn push at step {step}")
            self.assertAlmostEqual(c.DriveCmd_SpeedCounts(), py.speed_counts(), places=4)
            self.assertEqual((c.DriveCmd_CmdSpeed(), c.DriveCmd_CmdTurn(), c.DriveCmd_Latched(),
                              c.DriveCmd_Active()),
                             (py.cmd_speed(), py.cmd_turn(), py.latched(), py.active()),
                             f"state at step {step}")


if __name__ == "__main__":
    unittest.main()
