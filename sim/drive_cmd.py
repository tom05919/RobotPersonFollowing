"""Line-by-line Python copy of firmware/APP/drive_cmd.c (the Jetson's
"$V,<speed mm/s>,<turn deg/s>#" command) for the simulation. Change both
together; sim/test_drive_cmd.py runs the C file against this one."""

DRIVE_TIMEOUT_TICKS = 60           # 0.3 s of 5 ms ticks
DRIVE_SPEED_LIMIT = 500            # mm/s
DRIVE_TURN_LIMIT = 120             # deg/s
DRIVE_TURN_PUSH_LIMIT = 850        # the spin keys' push
DRIVE_MM_S_TO_COUNTS = 0.0627      # encoder counts per tick, both wheels, per mm/s

NO_CHANGE, ENTER, EXIT = 0, 1, 2   # DriveEvent

# Turn-rate loop, TUNED in the sim (see the C file for the sign check on the robot)
TURN_GYRO_SIGN = 1.0
TURN_GYRO_OFFSET = 7.5             # raw reading at rest, MEASURED
GYRO_LSB_PER_DPS = 16.4
TURN_FF = 3.0                      # push per deg/s asked for
TURN_KP = 8.0                      # push per deg/s of error
TURN_KI = 150.0                    # push per degree of accumulated error
TURN_I_LIMIT = 4.0                 # degrees: the integral adds at most 600
TICK_S = 0.005


def _clamp(v, limit):
    return limit if v > limit else -limit if v < -limit else v


def _parse_int(text, i):
    """[-]digits at text[i:]; returns (value, next index) or None."""
    neg = i < len(text) and text[i] == "-"
    if neg:
        i += 1
    v, digits = 0, 0
    while i < len(text) and "0" <= text[i] <= "9":
        if v < 1000000:
            v = v * 10 + ord(text[i]) - ord("0")
        i += 1
        digits += 1
    if digits == 0:
        return None
    return (-v if neg else v), i


class DriveCmd:
    def __init__(self):
        self.mb_speed = self.mb_turn = 0           # mailbox from the main loop
        self.mb_velocity_seq = self.mb_key_seq = 0
        self.reset()

    def parse(self, pkt):
        """(speed, turn) clamped if pkt is "$V,<int>,<int>#", else None."""
        text = pkt.decode(errors="ignore") if isinstance(pkt, bytes) else pkt
        if text[:3] != "$V,":
            return None
        got = _parse_int(text, 3)
        if got is None or got[1] >= len(text) or text[got[1]] != ",":
            return None
        s, i = got
        got = _parse_int(text, i + 1)
        if got is None or got[1] >= len(text) or text[got[1]] != "#":
            return None
        return _clamp(s, DRIVE_SPEED_LIMIT), _clamp(got[0], DRIVE_TURN_LIMIT)

    def on_packet(self, pkt, accept_velocity):
        """A finished packet from a UART: $V handled here (returns 1), anything
        else noted as a key press (returns 0; Protocol() then sets the state)."""
        text = pkt.decode(errors="ignore") if isinstance(pkt, bytes) else pkt
        if text[:2] == "$V":
            parsed = self.parse(text) if accept_velocity else None
            if parsed:
                self.post_velocity(*parsed)
            return 1
        self.post_key()
        return 0

    def post_velocity(self, speed_mm_s, turn_dps):
        self.mb_speed, self.mb_turn = speed_mm_s, turn_dps
        self.mb_velocity_seq += 1

    def post_key(self):
        self.mb_key_seq += 1

    def _stop_driving(self):
        self._active = 0
        self._speed = self._turn = 0
        self.integral = 0.0

    def tick(self):
        ev = NO_CHANGE
        got_velocity = False
        if self.mb_velocity_seq != self.seen_velocity_seq:
            self.seen_velocity_seq = self.mb_velocity_seq
            got_velocity = True
            self.countdown = DRIVE_TIMEOUT_TICKS
            if not self._latched:
                self._speed, self._turn = self.mb_speed, self.mb_turn
                if not self._active:
                    self._active = 1
                    self.integral = 0.0
                    ev = ENTER
        if self.mb_key_seq != self.seen_key_seq:
            self.seen_key_seq = self.mb_key_seq
            if self._active or self.countdown > 0:
                self._latched = 1
            self._stop_driving()
            ev = NO_CHANGE
        if not got_velocity and self.countdown > 0:
            self.countdown -= 1
            if self.countdown == 0:
                self._latched = 0
                if self._active:
                    self._stop_driving()
                    ev = EXIT
        return ev

    def speed_counts(self):
        return self._speed * DRIVE_MM_S_TO_COUNTS if self._active else 0.0

    def turn_push(self, gyro_turn_raw, motors_off):
        if not self._active or motors_off:
            self.integral = 0.0
            return 0
        rate = TURN_GYRO_SIGN * (gyro_turn_raw - TURN_GYRO_OFFSET) / GYRO_LSB_PER_DPS
        err = self._turn - rate
        nxt = _clamp(self.integral + err * TICK_S, TURN_I_LIMIT)
        left = TURN_FF * self._turn + TURN_KP * err + TURN_KI * nxt
        if (left > DRIVE_TURN_PUSH_LIMIT and err > 0) or (left < -DRIVE_TURN_PUSH_LIMIT and err < 0):
            left = TURN_FF * self._turn + TURN_KP * err + TURN_KI * self.integral   # saturated: hold
        else:
            self.integral = nxt
        left = _clamp(left, DRIVE_TURN_PUSH_LIMIT)
        return -int(left)                          # Turn_PD: positive turns right

    def cmd_speed(self):
        return self._speed

    def cmd_turn(self):
        return self._turn

    def latched(self):
        return self._latched

    def active(self):
        return self._active

    def reset(self):
        self.seen_velocity_seq = self.mb_velocity_seq
        self.seen_key_seq = self.mb_key_seq
        self._latched = self.countdown = 0
        self._stop_driving()
