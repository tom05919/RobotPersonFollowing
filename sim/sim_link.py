"""The robot link (jetson/link.py's RobotLink) on top of the simulation, so the
same scripts drive the sim or the robot. Time only moves when you call
advance(): the caller decides how fast the sim runs.

    from sim_link import SimLink
    sim = SimLink()
    sim.drive(0.3, 20)      # m/s, deg/s left; same packet the robot gets
    sim.advance(0.1)        # simulate 0.1 s
    print(sim.latest)       # telemetry row, same columns as the robot's
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jetson"))
import balance_sim as bs           # noqa: E402
from link import velocity_packet   # noqa: E402


class SimLink:
    def __init__(self, robot=None, on_row=None):
        if robot is None:
            robot = bs.Robot()
            robot.reset()
        self.robot = robot
        self.on_row = on_row
        self.latest = None
        self.rows = 0
        self._ticks_owed = 0.0

    def drive(self, speed_mps, turn_dps):
        self.robot.firmware.receive(velocity_packet(speed_mps, turn_dps))

    def stop(self):
        self.drive(0.0, 0.0)

    def send_key(self, packet):
        """A Bluetooth/drive.py packet, e.g. b"$0,0,0,0,0,0,0,0,0,0#" (stop)."""
        self.robot.firmware.receive(packet)

    @property
    def locked_out(self):
        return bool(self.latest and self.latest.get("latched"))

    def advance(self, seconds):
        """Run the 5 ms control loop for `seconds` of sim time."""
        self._ticks_owed += seconds / 0.005
        while self._ticks_owed >= 1 - 1e-9:
            self._ticks_owed -= 1
            self.latest = self.robot.tick()
            self.rows += 1
            if self.on_row:
                self.on_row(self.latest)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
