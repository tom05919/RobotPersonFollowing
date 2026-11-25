# Jetson drive interface and follow controller — design

## Intent
The robot should follow a person it can see. Before any camera work, the
Jetson needs a way to tell the robot "go this fast, turn this fast", and a
controller that turns "the person is this far off-centre and this far away"
into those two numbers. Today the firmware only accepts on/off key commands
(forward, back, left, right, spin) at fixed speeds.

Later stages (searching for a person who left the view, driving around
obstacles) will drive the robot without seeing the person, so the robot has
to do what it is told without the camera correcting it.

## Goals
1. Firmware accepts a speed and a turn rate over the existing command
   channel and tracks both.
2. The robot stops by itself when the commands stop arriving.
3. A Python module gives the Jetson (or the Mac, for testing) `drive()`,
   `stop()` and the telemetry.
4. A follow controller turns bearing and distance into speed and turn rate,
   and is tested in the sim against a moving stand-in target.

## Non-goals
Person detection, tracking, the web UI, search after the person is lost,
obstacle avoidance, the ultrasonic sensor, setting up the Jetson, and a
timeout for the existing key commands.

## Anti-goals
- A robot that runs away: a turn loop with the wrong sign, or commands that
  keep arriving after the program that decides them has hung.
- Any change to how the existing key commands drive. `drive.py` and the
  Bluetooth app must behave exactly as before.

## Constraints
- **Another session has uncommitted work in the same files** (motor and body
  fitting: `firmware/APP/app_control.c`, `sim/balance_sim.py`,
  `tools/log_robot.py`, `tools/drive.py`, and others). Do not edit those
  files until that work is committed, then build on top of it.
- That work already changed two facts: USART1 runs at 230400 baud and
  telemetry goes out every 5 ms tick (200 lines/s). Use those.
- The sim's `Firmware` class is a line-by-line Python copy of the C control
  loop. Every firmware change here gets the same change there.
- The flash and on-robot tests need Tom's hands (KEY1, power switch).

## What the code and logs say today
- `Velocity_PI` (`APP/PID/pid_control.c:91-98`) uses a fixed speed for
  forward and back, and `Move_X` in every other state: stop, left, right,
  both spins. Nothing in Normal mode resets `Move_X`. The speed target is in
  encoder counts per 5 ms tick summed over both wheels: 30 counts = 0.48 m/s,
  so 1 mm/s = 0.0627 counts.
- The existing speed loop overshoots at low targets (reviewer's sim run):
  100 mm/s reads about 140 after 1 s, 200 peaks near 230, and both settle
  within 10% by about 2 s. 300 to 500 mm/s settle within 1 s.
- `Turn_PD` has no rate target. Left/right keys add a fixed motor push.
  Only while driving straight does it use the gyro, as damping
  (`gyro * Turn_Kd / 100`, `Turn_Kd` = 20).
- `Protocol()` runs in the main loop in Normal and Weight_M modes
  (`APP/app.c:20`), for packets from both Bluetooth (UART5) and USB
  (USART1). It rejects packets shorter than 21 characters, after already
  setting the drive state from them; an unknown first character sets stop.
- Turn gyro at rest reads about +7.5 raw (0.46 deg/s) in three logs. The
  4.4 deg/s offset noted in the README is the tilt axis, not this one.
- **No log contains a turn.** Which sign the real turn gyro gives for a
  left turn, and how many deg/s one unit of turn push produces, are not
  measured. The sim assumes left = positive. The README's rough figure is
  45 degrees for a 0.5 s tap at a push of 306.
- Free wheels top out at 325 rpm = 1.14 m/s. Balancing needs part of that.

## Approaches
The turn command could work two ways.
- **Raw turn push:** the value is added to the motor power, as `Move_Z` does
  today. Smallest change. The turn rate then depends on battery and floor,
  and nothing holds a straight line.
- **Turn rate loop (chosen by Tom):** the value is a target in deg/s and the
  firmware compares it with the gyro. More code and tuning, but the robot
  turns at the rate asked and goes straight when told zero, which the later
  stages need.

A third option, sending the camera's pixel error to the firmware as
Yahboom's K210 modes do, was dropped: every tuning change would need a
reflash, and it cannot express "drive to that spot".

## Design

### 1. Firmware command
- New packet: `$V,<speed>,<turn>#`. Speed is whole mm/s, forward positive.
  Turn is whole deg/s, **left (counter-clockwise from above) positive**,
  matching the gyro and the sim. Example: `$V,300,-45#`.
- `Protocol()` handles it first and returns, so the short-packet check and
  the key-command parsing never see it.
- It puts the robot in a new drive state, added at the end of `enCarState`
  so existing state numbers in logs do not move.
- Its speed goes into a new variable that `Velocity_PI` reads only in the
  new state, not into `Move_X`. Otherwise a key or garbled packet would
  leave the last `$V` speed running in a state the timeout does not cover.
  The speed loop itself is unchanged; the turn loop uses the rate loop.
- Leaving the new state, by key packet or timeout, zeroes both targets.
- `$V` is accepted only in Normal mode. Weight_M ignores it until someone
  tests it there.
- Firmware clamps both values. Starting limits: speed +/-500 mm/s (the
  forward key already does 480), turn +/-120 deg/s.
- A key command packet takes the robot out of the new state as today.

### 2. Turn rate loop
In the new state, `Turn_PD` computes the turn push from the target rate and
the gyro: a feed-forward term (push per deg/s, from measurement), a
proportional term on the rate error, and an integral term on it. The
integral is there because small pushes do not overcome gearbox friction, and
small turn rates are what centring a person needs.
- The integral is clamped, and cleared when the motors are off, when the
  state is left, and on timeout.
- The loop's total output is clamped to about the push the spin key uses
  (850), so a mistake gives a bounded spin, not a runaway.
- The at-rest gyro reading (about 7.5 raw) is subtracted as a constant.
- Gains are found in the sim first, then checked on the robot.

### 3. Timeout
Each `$V` packet restarts a 0.3 s countdown in the 5 ms loop. When it runs
out in the new state, speed and turn targets go to zero and the state goes
to stop, the same as releasing a key. The robot balances in place.

### 3a. Stop latch (Tom's call)
A key packet must stop a robot that a script is driving, even though the
script keeps sending `$V` every 0.1 s. Bluetooth from the laptop is the one
stop that does not go through the Jetson.
- Any key packet, from Bluetooth or USB, while `$V` packets have arrived in
  the last 0.3 s sets a latch. The key packet itself is obeyed as today.
- While latched, `$V` packets are ignored, but each one still restarts the
  0.3 s countdown.
- The latch clears once no `$V` has arrived for 0.3 s, which is what
  stopping or restarting the script does.
- A telemetry column shows the latch, and `jetson/link.py` reports "locked
  out by a key command" instead of silently doing nothing.
- `tools/drive.py` sends stop 10 times a second while no key is held, so
  left open it would hold the latch forever. It gets a stop-only mode that
  sends nothing until space is pressed, then sends stop. Use that mode, or
  close `drive.py`, while a script drives.

### 4. Telemetry
Two columns are added at the end of the `T` line: commanded speed and
commanded turn rate. They make "asked vs measured" readable from one log
and let `sim/compare.py` replay speed-and-turn runs. `tools/log_robot.py`,
the sim's log writer and `sim/compare.py` follow. Check that the longer
line still fits the link at 200 lines/s.

### 5. Python link (`jetson/link.py`)
- `drive(speed_mps, turn_dps)` sends one packet. `stop()` sends zeros.
- It reads telemetry lines into rows with the existing column names.
- It opens the port the way the tools do (230400, DTR and RTS idle).
- **It never repeats a command by itself.** The caller's loop must call
  `drive()` at least every 0.1 s. If that loop hangs, the packets stop and
  the firmware timeout stops the robot.
- A sim version with the same methods wraps the MuJoCo `Robot`, so the
  follow controller and test scripts run unchanged on either.

### 6. Follow controller (`jetson/follow.py`)
A small class with no hardware or camera in it.
- Input each step: bearing to the person in degrees (left positive) and
  distance in metres, or "not seen".
- Output: speed in m/s and turn rate in deg/s.
- Turn rate is proportional to bearing. Speed is proportional to distance
  minus the follow distance (1.5 m to start, a constant at the top), with a
  limit on how fast speed may change so the balance loop is not jerked.
- Not seen: speed and turn go to zero. Search comes later.
- The sim check moves a stand-in target (walk straight at 0.4 m/s, turn 90
  degrees, stop) and feeds the controller what a camera would give: 15
  updates a second, 0.1 s late, and nothing when the target is more than
  45 degrees off-centre. The viewer shows the target as a marker. These
  camera numbers are placeholders until the real camera is measured.

## Order of work
1. **Measure on the robot, current firmware:** record a log while tapping
   left, right and both spins. It gives the gyro's sign and the deg/s per
   unit of push. Nothing in the rate loop is flashed before this.
2. **Sim:** mirror the command, rate loop and timeout; set the sim's turn
   response from step 1; tune; add the checks.
3. **Firmware:** the same change in C, built with `make`.
4. **Robot test:** flash, then run step commands from the Mac through
   `jetson/link.py` over the USB cable and compare with the sim.
5. **Follow controller** and its sim check.

## Done means
- The sim's existing `--check` output for key commands is unchanged.
- Sim: after 1 s at a constant command, turn rate is within 10% of the
  target from 10 to 120 deg/s. After 2 s, speed is within 10% from 100 to
  500 mm/s (the unchanged speed loop's low-speed overshoot needs the 2 s).
  With zero turn commanded, heading moves less than 5 degrees over 5 s of
  driving at 300 mm/s.
- Sim: 0.3 s after the last packet the targets are zero, and the robot is
  standing still within 2 s.
- Robot: the same step tests, with turn rate and speed within 20% of the
  target, and the robot stops when the test script is killed mid-drive.
- Sim follow check: the robot stays upright, the target stays in view the
  whole run, and after the first 3 s the distance stays within 0.4 m of
  the follow distance.

## Calls made here (correct if wrong)
- Left is positive for turn rate and bearing.
- The wire carries whole mm/s and whole deg/s.
- Starting limits of 500 mm/s and 120 deg/s. Finding the usable top speed
  is a sim task; raising the limit on the robot needs Tom's OK.
- New code for the Jetson lives in `jetson/`.
- Feed-forward plus PI for the rate loop.
- The speed loop is left as Yahboom tuned it. The follow controller's limit
  on speed changes smooths what it sees; retuning it is a later task if
  following looks jerky.
- This stage is built and tested on the bare robot (953 g, what the sim
  models), driven from the Mac over the cable. Mounting the Jetson, case
  and mast changes the mass and its height, so that gets its own step:
  weigh it, add it to the sim, and re-check balance and these gains.

## Left to the builder
Names, gain values, the exact parsing code, how the sim checks are run, how
the marker is drawn, and whether `jetson/link.py` imports the port and
column code from `tools/log_robot.py` or the tools import it from there.
