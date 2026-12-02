# Ultrasonic stop: bench test

The firmware now refuses the Jetson's forward speed when the forward
ultrasonic reads 250 mm or less, and caps it on a straight line up to full
speed at 450 mm (`firmware/APP/ultra_guard.c`). Backing up and turning are
never limited. It acts only on `$V` commands, not the Bluetooth app's keys.
This sheet checks it on the robot. About 30 minutes.

**Needs:** the robot flashed with this firmware (`make flash`), the Jetson or
the Mac on USB, a tape measure, a flat box or board about 30 cm wide, and a
clear 3 m of floor. Keep a hand near the power switch, and have the Bluetooth
app's stop ready.

The telemetry's last two columns are `ultrasonic_mm` and `ultra_state`
(0 off, 1 clear, 2 slowing, 3 stopped, 4 stale).
`python3 jetson/ultra_bench.py` prints both 5 times a second, and with a speed
(`python3 jetson/ultra_bench.py 0.3`) it also streams that `$V` command at
20 Hz, the way the follow app does. `tools/drive.py` won't do: it sends the
app's key packets, which the stop doesn't act on.

## 1. Readings, robot held still (no driving)

Lift the robot or let it balance in place, motors on, no commands.

| Box at (from the sensor's face) | Expect `ultrasonic_mm` | Expect `ultra_state` | Got |
|---|---|---|---|
| Nothing within 2 m | large or jumping | 1 or 4 | |
| 1.0 m | 950-1050 | 1 | |
| 0.40 m | 370-430 | 2 | |
| 0.20 m | 170-230 | 3 | |
| 0.05 m | anything | 3, or 4 if it can't echo that close | |
| Sensor unplugged, power cycled | 0 | 0 | |

- [ ] Note how often `ultra_state` shows 4 (stale) with nothing in front. If
      it's most of the time, open space has no echo within 0.1 s; that's fine
      (it lets full speed through), but write it down.
- [ ] Note any single wild readings. The guard uses the median of 3, so one
      bad echo shouldn't change the state.

## 2. Refusing forward speed, standing

Box at 0.20 m, robot balancing.

- [ ] `python3 jetson/ultra_bench.py 0.2`: the robot doesn't roll forward (a few cm of
      balancing sway is fine). `cmd_speed` in telemetry still shows 200; the
      cap happens after it.
- [ ] `python3 jetson/ultra_bench.py -0.15`: it backs away. Once the box is past 450 mm, `ultra_state`
      goes to 1.
- [ ] `python3 jetson/ultra_bench.py 0 60`: it turns in place.

## 3. Driving at a wall

Start 2.5 m from a wall (or the box propped against a chair), facing it.
Run `python3 jetson/ultra_bench.py <speed in m/s>` and let the guard stop it. Measure from the sensor's
face to the wall after it settles.

| Speed asked | Stopped at (mm) | Touched? | Lean or wobble |
|---|---|---|---|
| 0.15 m/s | | | |
| 0.3 m/s | | | |
| 0.5 m/s | | | |

**Pass:** never touches the wall at any speed, and settles 150 mm or more
from it. If 0.5 m/s comes within 150 mm, raise `ULTRA_SLOW_MM` (say to
600) in `firmware/APP/ultra_guard.h` and run this table again.

## 4. Glass or a shiny surface (optional)

- [ ] Repeat step 3 at 0.3 m/s against a glass door or window. The LiDAR
      misses glass; the ultrasonic should not.

## 5. With the Jetson frozen

- [ ] `python3 jetson/ultra_bench.py 0.3 --seconds 2` from 1.5 m: sending
      stops halfway and the robot stops on its own within 0.3 s (the existing
      timeout), before the wall.
- [ ] `python3 jetson/ultra_bench.py 0.3` keeps sending no matter what, like
      a frozen app that still streams. The ultrasonic stops it at the wall.

## Write down

Date, battery voltage, the tables above, and anything odd. Put the result in
this file under a "Results" heading.
