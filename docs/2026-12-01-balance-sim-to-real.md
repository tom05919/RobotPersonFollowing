# Balance retune: getting the sim's gains onto the real robot

The balance gains and dead-zone value changed on 2026-12-01, tuned only in the
sim. This is the plan for checking them on the robot, and for closing the gap
when the robot and the sim disagree. Work through it in order. Each stage has a
pass check and a way back.

## What changed, and why

| | was | now | file |
|---|---|---|---|
| Dead-zone jump `MOTOR_IGNORE_PULSE` | 1300 | 1400 | `APP/app_motor.c` |
| Upright loop `Balance_Kp` / `Balance_Kd` | 9600 / 48 | 27000 / 150 (tried 200, 150, 120) | `APP/mode/app_mode.c`, Normal branch |
| Speed loop `Velocity_Kp` / `Velocity_Ki` | 6200 / 31 | 8000 / 40 (13000 / 65 fed the shake) | same |
| 10 Hz low-pass on the D term's gyro | none | `BALANCE_GYRO_LPF` 0.24 | `APP/PID/pid_control.c` |

First robot try (Kd 200, no filter, Jetson on, `logs/jetson_payload_4.csv`): it
held up but shook at 18.5 Hz. The motors sat at full power 55% of the time, and
almost all of that motion came from the D term. The sim can't show this, even
with 10 ms of extra gyro delay: the cause is play or flex it doesn't model. The
filter keeps Kd 150 for the 1-3 Hz rocking and cuts it to about 65 at 18.5 Hz,
near the old 48, which didn't shake.

Second try (Kd 150 + filter, `logs/jetson_payload_5.csv`): the motors never
hit their limit (was 55% of the time) and it recovered from pushes. A smaller
8.3 Hz buzz was left, set by the filter's lag. The payload weighs 361 g, so the
third try is Kd 120. The sim holds 361 g with it up to ~22 cm above the axle
(~18 cm on a low battery). Measuring the payload's balance height (stage 0)
says how much margin that leaves.

Third try (Kd 120 + filter, `logs/jetson_payload_6.csv`): worse, a 12.4 Hz
shake with twice run 5's gyro motion. Each run was split into the part of
each loop term that damps the shake and the part that feeds it, at the shake
frequency. The damping term damps it, the tilt term is about neutral, and
**the speed loop feeds it** in all three runs (−244, −538 and −306 PWM). The
speed loop had been doubled to 13000 / 65 for speed tracking.

Fourth try: Kd 150 + filter, speed loop 8000 / 40. In the sim it holds 361 g
and recovers from pushes better (worst tilt 9-10° vs 18-22°). The cost: Jetson
speed steps overshoot 11-42% at 2 s, and 5 follow scenarios fail (it gets
within 0.31 m of the person in legs-level). **Don't run the follow app on this
firmware** until speed tracking is fixed some other way.

Result: still a 13.4 Hz shake, worse than run 5. The speed loop explanation was
wrong. It came from comparing *commanded* PWM with the gyro, which ignores how
late and loosely the wheels deliver it. The robot is back on run 5's settings.
The whole robot weighs 1332 g, so the payload is 379 g, not the 361 g first
weighed.

### Fitting the sim to the shakes

`balance_sim.build_model()` can now add gearbox play (the motor and its encoder
become a rotor joined to the wheel through a dead-band spring), drivetrain
compliance, motor lag, and the payload rocking on a sprung hinge. All are off
by default. `sim/fit_drivetrain.py` grid-searches them against runs 4-7 and the
old no-payload log:

- Run 4 (Kd 200, no filter) fits well: 61 deg/s at 20 Hz with 72% at the limit,
  vs 58 at 18.6 Hz and 56% on the robot. That's with about 1 deg of play, a soft
  drivetrain, 2 ms of motor lag and the payload rocking at about 6 Hz.
- Runs 5 and 7 fit roughly. Run 6 doesn't fit at all: the sim stays calm with
  Kd 120, while the robot shook hardest.
- The shake can be bistable. In the sim, a push stops run 5's shake.

**Clamped-mount run** (`logs/jetson_clamped_1.csv`, run 5's settings, mast and
case strapped rigid): 8.0 Hz and 36 deg/s, with the motors never at the limit,
against run 5's 8.3 Hz and 41 deg/s. Unchanged, so the payload rocking on its
mount is **not** the cause, and the fit's 6 Hz mount was wrong. Without the
mount, no fitted drivetrain makes the sim shake at run 5's settings. So the sim
still lacks whatever drives the 8 Hz shake, and from here direct experiments on
the robot beat fitting. In every run the motors reverse at twice the shake
frequency, so each half-cycle goes through the dead-zone jump (±1400 PWM since
the retune, 1300 before). That value was never changed on its own: next
experiment is 1300 with run 5's gains.

**Result, dead-zone jump 1300** (`logs/jetson_deadzone1300_1.csv`, run 5's
gains, nothing else changed): **the shake is gone.** Hands-off it shook at
1.5-4.7 deg/s with no shake peak (run 5: 41 deg/s at 8.3 Hz). It stood within
0.6 deg and 4 mm in its quietest stretch, and recovered from every push. The
1400 from the first change was the cause of every shake above. It overshoots
the driver's dead zone, so each motor reversal kicks the gearbox. The sim
favoured 1400 because its friction model doesn't capture this. **Final
values:** Kp 27000, Kd 150 with the 10 Hz gyro low-pass, speed loop 13000 / 65,
dead-zone jump 1300. Still to check with the Jetson on: driving
(`jetson/step_test.py`), then following.

The original plan was too many unknowns for four runs, and to measure two
directly (the mount is now done by the clamped run):
1. **Mount tap test:** motors off (after the first KEY1 only), hold the chassis
   lightly and flick the top of the mast, then the case, a few times each. The
   chassis gyro rings at the payload's mount frequency, and the decay gives
   its damping.
2. **Gearbox play:** robot off and lying down, hold the body and rock one wheel
   back and forth by hand. Measure the free play at the tyre edge (1 mm there
   is 1.7 deg).

Then fix those two in `fit_drivetrain.py` and fit only stiffness and lag.

- **Rocking while standing:** in the sim this comes from the motors, not the
  gains. The driver gives the motor nothing below about 1350 PWM, and the
  gearbox needs about 50 more to turn. A 1300 jump leaves the wheels stuck
  near zero until the tilt builds up, then they lurch. That gives a 0.3 Hz
  rock of about 5 deg and 6 cm of travel. With 1400 the sim stands within
  0.2-0.4 deg.
- **Falling with the Jetson on:** the old upright loop is too weak for a
  heavier, taller body. The speed loop ends up pushing against it, and a
  2 Hz swing grows every cycle until the motors run out of PWM.

Sim results (`python3 sim/balance_sim.py --check --payload G,MM`; the payload
was searched from 0 to 700 g at 18-25 cm above the axle):

| | old gains | new gains |
|---|---|---|
| Standing, no payload | 5 deg rock, 6 cm travel | 0.2 deg |
| 350 g at 18 cm | falls in 2.6 s | 0.2 deg standing, recovers from a 0.4 m/s shove |
| Also tested | | battery at 10.5 V, payload 15 mm off-centre, 1 ms extra loop delay, gyro noise: no falls |
| Jetson speed steps, 2 s in | within 10% | within 5%, with or without the payload |

Open issue: 4-5 of the follow-app scenarios (`sim/test_follow_sim.py`) now miss
their 0.4 m gap tolerance by 3-8 cm just as the person starts walking. With
the payload on and the old gains, 12 of the 13 scenarios fall over instead.
Decide whether to retune the follow app or loosen those tolerances (stage 5).

## The sim's weak spots (most important first)

1. **Payload mass, height and inertia: not measured yet.** Every
   payload result above is a range, not your robot.
2. **Motor torque.** The model uses the datasheet stall torque, but the push
   fits wanted 0.3-0.5 of it (README, "Still estimates"). At 0.6 of it, even
   the old gains fall in the sim, and the real robot doesn't. So the real
   torque is probably close to the datasheet, but this is the number to check
   first if the robot feels weaker than the sim.
3. **Dead zone and friction** set the standing rock directly. 1400 is a
   measurement (1350) plus a fitted friction value (~50). 1450 also looked
   good in the sim; 1500 started to buzz.
4. **Not modelled at all:** gearbox backlash, the camera mast bending, battery
   sag under load, pick-up detection. High gains are what bring these out,
   usually as a buzz or a fast shake (5-20 Hz) that the sim can't show.

## Stage 0: measure the payload (no flashing)

1. **Weigh** the robot with the Jetson, case, camera and cables. The payload is
   that minus 953 g.
2. **Height of the centre of mass:** lay the robot on its side on a ruler
   edge or pencil, across the payload's length, and find where it balances.
   Measure from the wheel axle to that point, robot and payload together.
   Then work out the payload's own height:
   `h_payload = (h_total * m_total - 0.044 * 0.836) / m_payload`.
   (Use 0.836 kg, the model's body without the wheels.)
3. **Front/back offset:** do the same along the robot's front-back direction.
   An offset only shifts where the robot settles, and the sim handled
   ±15 mm, but write it down.
4. **Sim check:** `python3 sim/balance_sim.py --check --payload <g>,<mm>`. It
   must balance the whole time. If it doesn't, stop here and retune in the sim
   with the measured numbers before flashing.

## Stage 1: new firmware, bare robot (no Jetson)

Start with the light robot: the rocking fix is tested on its own, and a fall
costs nothing.

1. Flash. Open the USB recorder **before** pressing KEY1 (opening the port
   resets the board).
2. Record one log (**Record robot log**). Stand 20 s, hands off. Drive forward
   2 s and stop. Give it 2-3 gentle pushes, hands clear at once.
3. Pass:
   - standing tilt swing under 1 deg peak to peak, wheels travel under 1 cm;
   - **no buzz or fast shake.** Listen and feel;
   - it recovers from every push.
4. Compare: `python3 sim/compare.py logs/<file>.csv`. The wobble frequency and
   tilt swing should be in the same range as the sim's.

If it fails, change one knob at a time, using what you see:

| What you see | Most likely cause | Knob |
|---|---|---|
| Buzz or fast shake (> 5 Hz), wheels chatter | dead-zone jump too big, or `Balance_Kd` too high | `MOTOR_IGNORE_PULSE` 1400 → 1350; then `Balance_Kd` 200 → 150 |
| Slow rock (0.3-1 Hz) with the wheels travelling | dead-zone jump too small (wheels stick) | `MOTOR_IGNORE_PULSE` 1400 → 1450 |
| Swings that grow (about 2 Hz), then it falls | upright loop too weak (motor weaker than modelled) | `Balance_Kp` up 10-20%, `Balance_Kd` with it |
| Drifts off in one direction and won't stop | speed loop too weak against a lean | `Velocity_Kp` and `Velocity_Ki` up, keeping Ki = Kp / 200 |
| Stands still but leans a few degrees | centre of mass not over the axle | nothing; the speed loop's integral holds it |

Way back: put the old values back in the two files (table at the top) and
reflash. The factory .hex in `firmware/prebuilt/` is the last resort.

Faster than reflashing: Yahboom's Bluetooth protocol can already set the four
gains while the robot runs, in Standard mode (`Protocol()` in
`BSP/Bluetooth/app_bluetooth.c`). The packet is
`$0,0,0,0,1,1,AP<Kp/100>,AD<Kd>,VP<Kp/100>,VI<Ki>,TP..,TD..#`. `tools/drive.py`
can't send it yet. The dead-zone value is a `#define` and needs a reflash.

## Stage 2: a dummy payload before the real Jetson

Don't risk the Jetson on the first try. Tape on a dummy of the same mass at
the same height, such as a bag of coins on the case floor or a bottle of water.

1. Have a hand ready, or a string from above as a tether. Put foam on the
   corners that hit the floor.
2. Same log as stage 1, then a speed step test on the dummy:
   `python3 jetson/step_test.py` (over the USB cable from the Mac works too).
3. Pass: stage 1's checks, plus speed steps within 10% and no saturation
   (`motor_left` stays under 2600 in the log, except during pushes).

## Stage 3: refit the model with the payload

The bare-robot model was fitted from two push logs. Do the same with the
payload on, so the sim stops being a guess:

1. Record 2 push logs with the dummy (or the Jetson) on. Tilt it a few
   degrees and let go, tap it, hands off quickly.
2. `python3 sim/fit_body.py logs/<push>.csv` for each. It fits centre-of-mass
   height, pitch inertia, motor torque scale and dead zone.
3. If the two fits agree, put the numbers into the sim:
   - centre of mass and inertia: a payload body in `balance_car.xml` replaces
     the `--payload` guess;
   - torque: `gainprm`;
   - dead zone: `DRIVER_DEAD_ZONE`.
   If the fits disagree, record a longer log with bigger pushes.
4. Check `sim/compare.py` on a third log. The sim's 0.3 s predictions should
   track the robot about as well as they did for the bare robot (README:
   2.5-6 times closer than the old model).
5. Re-run the gain search on the refitted model. If the best gains moved by
   more than about 20%, take them back to stage 1.

Loop stages 1-3 until the robot and the sim agree. Then the sim's results
can be trusted for this payload.

## Stage 4: the real Jetson and camera

1. Mount everything. Tether on for the first run.
2. Stage 1's log and checks, then `jetson/step_test.py` from the Jetson
   itself (`ssh -t jetson ...`, as in the test-day checklist).
3. Watch the camera mast during pushes. If it shakes on its own after the body
   stops, stiffen the mast (it is a 127 mm cantilever) rather than lowering
   the gains.
4. Check the battery under 11 V. The motors get weaker as the battery drops,
   and the sim was only checked down to 10.5 V.

## Stage 5: follow app on the new dynamics

The follow app was tuned against the old balance. After stage 3's refitted
model:

1. Run `python3 sim/check_follow.py` with the payload model and see which
   scenarios still miss the gap tolerance.
2. Either retune the follow app's speed command (`jetson/follow_person.py`,
   `jetson/follow.py`) so it leads the robot's lean-in, or loosen the
   tolerance in `sim/check_follow.py`, saying why in the scenario.
3. Then follow a person for real, as in the test-day checklist.
