# Battery pack (NYI BP016): where it goes, and the gains (2026-12-12)

The Jetson gets its own pack: NYI BP016, 3 x 18650 side by side, 10.8 V
nominal, 3000 mAh, 69.1 x 57.9 x 18.0 mm, 158.8 g (seller's listing: MEASURE,
weigh it). It replaces the 288 g power bank of
`docs/2026-12-09-battery-placement.md`, which was never fitted. That doc stays
as history; its method is reused here.

Everything below is the sim (`sim/balance_sim.py`), with the firmware's gains
of today: Balance_Kp 27000, Balance_Kd 150 with the gyro low-pass, Velocity_Kp
13000, Velocity_Ki 65, dead-zone jump 1300. The sim ranks things. It can't
show fast shakes (AGENTS.md), so the robot test at the end decides.

## Result

1. **Where: flat on the top plate, under the Jetson case. But not because it
   balances better.** In the sim the five spots balance the same. Their costs
   lie within 0.17 of each other, and the guessed Jetson height alone moves one
   spot's cost by 0.28 on average. Under the case is nominally the *worst* of
   the five, by that 0.17. It is chosen because it keeps the robot level, keeps
   the lid free, and passes 12-13 of 13 follow scenarios where the back face
   passes 10-11.
2. **Gains: keep them. Trim `Mid_Angle` only.** Two searches found one
   direction with anything in it: a higher Velocity_Ki (67 to 78, from 65).
   The best finds are better at a full battery and worse at a low one, or
   better by less than the sim's own spread, and they fall more often on the
   harsher hardware models. None meets the rule below.
3. **`Mid_Angle`: +3 or +4 in the sim.** The standing reading is 3.4-3.6 deg,
   on the rounding line. On the robot, use the robot's own reading.
4. **Robot mass with the pack under the case: 1583 g** (table below).

**Conflict to know about:** the brief expected under the case to win on
balance, and the holder is built for it. The sim does not support "wins on
balance". It supports "costs nothing you could measure on the robot, and is
the only spot without a side effect". The back face is 1.2 deg better on
shove swing (of 17) and 0.02 m/s better on the biggest shove (of 0.55), in
every case. The gain search was run for both spots and says "keep" for both.

## What is on the robot

Chassis frame: x forward, z up from the wheel axle.

| Part | Mass | Centre above the axle | Where the number is from |
|---|---|---|---|
| Robot without the Jetson | 953 g | 44 mm (body) | measured; height fitted to push tests |
| Jetson, case, camera, mast | 379 g | 150 or 180 mm, plus the holder's lift | mass measured; height is a GUESS, both run |
| LD19 + bracket | 55 g | 35 mm above the Jetson's centre | the earlier study's figure, not weighed here |
| Pack, under the case | 158.8 g | 117 mm: on the plate (108 mm) + half its 18 mm | listing (MEASURE); plate from the mesh |
| Holder and gate | 37 g | 117.75 mm, 1.4 mm ahead of the case centre | ESTIMATE: 26.4 g at 20% infill, 48.0 g solid (`cad/battery_riser.py`). Weigh it |
| **Total** | **1583 g** | | 1546 g without the holder (pack elsewhere) |

The under-the-case stack hangs on three constants in
`sim/check_battery_spots.py`. Change one and re-run:

- `HOLDER_LIFT = 0.0195` m: how far the case is lifted. It is `RISER_H` in
  `cad/battery_riser.py`: the 18.0 mm pack plus 1.5 mm of squashed foam. Foam
  tape under the holder adds its thickness (1 mm of tape: 20.5 mm).
- `PACK_ABOVE_PLATE = 0.0` m: the pack rests on the plate, no floor under it.
- `HOLDER_KG = 0.037` kg.

The pack's height now comes from the plate. The earlier script hung it from
the guessed Jetson height, so the pack moved 30 mm when the guess did.

The other spots, from `sim/meshes/body.stl` (Yahboom's ROS version of this
chassis, so MEASURE on the robot):

- **Back face, low:** on edge against the rear panel (x = -43 mm), long side
  across, 57.9 mm tall. Centre 52 mm behind the axle and 25 mm above it. Its
  bottom is 4 mm below the axle, as in the earlier study, the lowest it can
  hang. Only its top 12 mm reaches the panel, so it needs a bracket.
- **Front face, low:** the same at x = +41 mm. Ruled out: the ultrasonic
  bracket and the camera are there. Kept to compare.
- **On the lid:** flat on the case lid, centre 168 mm up. The LD19 then sits
  on the pack, 18 mm higher. It covers the fan vent.
- **No new spot inside the chassis.** The mesh has two gaps. One is between
  two plates at 38.5-57.3 mm: 18.8 mm high, about 54 x 72 mm clear. The pack
  is 57.9 mm on its short side, so it does not go in. The other is under the
  top plate: 17.4 mm high, and the pack is 18.0 mm. The first gap has the size
  of a 3 x 18650 pack and the mesh draws no battery, so it is probably where
  the robot's own pack sits. The mesh can't say for sure.
- The mesh puts the top plate's top face at 105 mm, not the 108 mm the
  earlier script and this one use. 3 mm moves the robot's centre of mass by
  0.3 mm. Measure it on the robot.

## The tests (`sim/balance_metrics.py`)

The earlier doc's head-to-head numbers were never committed. They are now
functions, used by both scripts:

| Test | What it gives |
|---|---|
| `stand()` | the tilt reading the robot stands at (`Mid_Angle`), and its true lean |
| `shove()` | a 0.4 m/s shove: worst swing from its own stance, time to settle within 2 deg |
| `biggest_shove()` | the largest shove it recovers from, to 0.0125 m/s |
| `drive()` | Jetson `$V` steps 0.3, 0.5, stop, -0.3 m/s: speed error 1.5-2 s in, braking lean and distance, rocking 9-15 s after the stop, how full the speed loop's integral gets, time at the PWM limit, gyro motion above 3 Hz (`shake()` from `fit_drivetrain.py`) |
| `cost()` | one number: each of those divided by a round scale near today's value, summed; 100 per test fallen in |

Every case sets `Mid_Angle` to its own standing reading first. Swings are
from the robot's stance, not from vertical. Each number is run for the Jetson
at 150 and 180 mm, with and without the LD19, at full and low battery (motor
torque x0.84), with three gyro-noise seeds: 24 runs per spot.

Two things differ from the earlier doc:

- Rocking is read 9-15 s after a stop, not 3-9 s. In the sim the robot is
  still creeping to rest at 3-9 s, and whether the rocking has begun by then
  is luck (6 or 16 mm/s for the same robot).
- The rocking itself is the sim's wheels sticking and lurching. The real
  robot sways more smoothly (README), so read those rows as "same or not".

## Placement

`python3 sim/check_battery_spots.py --follow`. Ranges cover both Jetson
heights, LD19 on and off, three seeds.

| Spot | Mass | Stands at (true tilt) | `Mid_Angle` | Swing after a 0.4 m/s shove, full / low battery | Biggest shove survived, full / low | Speed-step error | Cost, mean |
|---|---|---|---|---|---|---|---|
| No battery (today) | 1387 g | -1.0 to -0.8 deg | +3 | 15-17 / 17-19 deg | 0.55-0.59 / 0.44-0.47 m/s | 1.0-2.6% | 8.52 |
| Back face, low | 1546 g | **+3.1 to +3.9 deg** | +7 to +8 | 15-17 / 16-18 deg | 0.55-0.59 / 0.45-0.49 m/s | 0.9-2.1% | 8.51 |
| Front face, low (ruled out) | 1546 g | -5.6 to -4.6 deg | -1 to 0 | 15-17 / 16-19 deg | 0.56-0.59 / 0.45-0.47 m/s | 1.0-2.6% | 8.49 |
| **Top plate, under the case** | 1583 g | -0.8 to -0.7 deg | +3 to +4 | 16-18 / 17-20 deg | 0.53-0.56 / 0.44-0.46 m/s | 1.1-2.7% | 8.66 |
| On the lid | 1546 g | -0.8 to -0.7 deg | +3 to +4 | 16-18 / 17-19 deg | 0.53-0.56 / 0.44-0.46 m/s | 1.0-2.7% | 8.63 |

The same in every spot: braking from 0.5 m/s leans 4.4-4.9 deg and takes
32-35 cm; rocking after a stop is 16-19 mm/s over 2.6-3.2 cm; the integral
reaches 57-65%; the motors never sit at the PWM limit while driving; shake is
0.3-0.5 deg/s. No spot fell in any of its 24 runs.

**Margin against the spread.** Cost differences between spots, at most 0.17,
are smaller than what the guesses do to one spot:

| What changes | Moves one spot's cost by |
|---|---|
| Jetson at 150 or 180 mm | 0.28 on average, up to 1.03 |
| LD19 on or off | 0.21 on average, up to 0.97 |
| Seed to seed | 0.04 on average, up to 0.14 |

So on the cost, no spot wins. Compared case by case (same Jetson height, LD19,
battery and seed on both sides), back face minus under the case:

| | Mean | Lowest to highest of the 24 cases |
|---|---|---|
| Cost | -0.15 | -0.90 to +0.39 (back face better in 15 of 24) |
| Swing after the shove | -1.2 deg | -1.5 to -0.9 (better in 24 of 24) |
| Biggest shove survived | +0.02 m/s | +0.01 to +0.04 (better in 24 of 24) |
| Speed-step error | -0.4 points | -1.1 to +1.0 |
| Rocking travel | +0.2 cm | +0.1 to +0.3 (worse in 24 of 24) |

The back face's edge on shoves is small, about 5%, but it has the same sign
in every case, so it is real in the sim. It is smaller than what the Jetson
height guess does (150 or 180 mm moves the swing by about 2 deg).

Why under the case costs a little: with the lid, it has the highest centre of
mass of the five. With the Jetson at 150 mm and the LD19 on, the body's centre
is 92.2 mm above the axle under the case, 92.0 mm on the lid, 81.7 mm with no
pack and 75.4 mm on the back face. The holder's 37 g and the 19.5 mm lift of
the 434 g case and LD19 add as much as the low pack saves against the lid:
those two spots score the same (8.66 and 8.63).

**Why under the case anyway:**

- **It stays level.** The back face leans the robot 3.1-3.9 deg forward (6-7
  deg with the old pack). The camera and the LD19 tilt down by that much.
- **Follow scenarios** (`sim/check_follow.py`, LD19 on, full battery; the
  camera left where that script has it):

| Spot | Jetson at 150 mm | Jetson at 180 mm |
|---|---|---|
| No battery | 12 of 13: `crossing` | 12 of 13: `crossing` |
| Back face, low | 11 of 13: `crossing`, `aim-off` | 10 of 13: `legs`, `crossing`, `aim-off` |
| Under the case | 12 of 13: `crossing` | 13 of 13 |
| On the lid | 13 of 13 | 13 of 13 |
| Front face, low | 13 of 13 | 13 of 13 |

  `crossing` misses its 0.40 m gap tolerance by under 1 cm, and does so today
  without any pack. `aim-off` fails on the back face because the forward lean
  stops the page's aim estimate from gathering frames, as in the earlier doc.
- **The lid** balances as well and passes every scenario, but the pack would
  cover the fan vent and lift the LD19.
- **The cost of under the case:** the holder, the camera and LD19 19.5 mm
  higher (`--cam-height`, `--lidar-height`), and the 5% on shoves above.
  Against today's robot with no pack, it is 1.0 deg more swing and 0.02 m/s
  less shove tolerance.

### How much a thinner holder buys

`python3 sim/check_battery_spots.py --lifts`: the same tests under the case
with the case lifted 19.5 mm (this holder), 21.2 mm (a 2 mm floor and foam
under the pack) and 24.2 mm (the old riser's lift). Only the lift changes: the
pack stays on the plate and the holder keeps its 37 g.

| Lift | Cost, mean | Cost against 19.5 mm | Swing after the shove, against 19.5 mm | Biggest shove, against 19.5 mm |
|---|---|---|---|---|
| 19.5 mm | 8.66 | | | |
| 21.2 mm | 8.77 | +0.10 (-0.13 to +0.44), worse in 18 of 24 cases | +0.10 deg (-0.35 to +0.81) | 0.00 m/s (-0.02 to +0.01) |
| 24.2 mm | 8.88 | +0.22 (-0.14 to +0.98), worse in 19 of 24 cases | +0.33 deg (-0.18 to +1.22) | 0.00 m/s (-0.03 to +0.02) |

**Thinner is better, in order, but by very little.** Going from 24.2 to 19.5
mm saves about 0.3 deg of swing out of 17, and no measurable shove tolerance
(the test resolves 0.0125 m/s). The whole 4.7 mm is worth 0.22 of cost. The
Jetson height guess moves the same rows by 0.49. The reason: 4.7 mm under a
434 g case and LD19 is 1.5% of the body's mass-times-height. The holder's own
mass matters more: 37 g at 118 mm is twice that. Foam tape under the holder
(1 mm: a 20.5 mm lift) sits between the first two rows.

## Gains

`python3 sim/tune_gains.py` (under the case) and
`python3 sim/tune_gains.py --spot "back face, low"`.

**The search.** Balance_Kp, Balance_Kd, Velocity_Kp, Velocity_Ki, each within
+/-40% of today's value. 96 seeded random gain sets, then a pattern search
from the best (one gain a step up or down, halving the step when nothing
improves). `Mid_Angle` is not searched; it is the standing reading.

**The cost of a gain set** is the mean of `cost()` over four cases (Jetson at
150 and 180 mm, full and low battery, LD19 on), plus a penalty for raising
Balance_Kp or Balance_Kd: 1.0 per 20%. Raising those is what the real robot
answered with shakes, so a raise has to earn it. The named terms of `cost()`:
`falls`, `swing`, `settle`, `shove_limit`, `step_error`, `brake_lean`,
`brake_dist`, `rock_speed`, `rock_travel`, `integral`, `at_limit`, `shake`.

**The check.** The five best are scored again with fresh noise seeds on eight
cases (LD19 off added). Then on five harsher hardware models from
`balance_sim.build_model()`: gearbox play, soft gears, motor lag, the case
rocking on its mount, and 2 ms more loop delay. None of those is measured;
the values are from `fit_drivetrain.py`'s grid.

**The rule.** New gains are recommended only if
1. in every one of the eight cases they beat today's gains by more than the
   seed-to-seed spread and by more than what the guesses (Jetson height, LD19)
   do to today's cost at that battery level, and
2. on every harsh model they fall no more often, cost no more than today's
   plus its seed spread, and shake no more than today's plus 0.5 deg/s.

Otherwise: keep the gains, trim `Mid_Angle`.

### Under the case

134 gain sets tried. Today's gains rank 11th on the search's cost (8.86; the
best is 8.61). The best five all keep Balance_Kp and Velocity_Kp, four keep
Balance_Kd (one nudges it to 155), and all raise Velocity_Ki to 72-78. On
fresh seeds the five score 8.65-8.77 against today's 8.66: a tie. The best of
them there is **27000 / 150 / 13000 / 72**.

Today's gains against it. Ranges cover both Jetson heights, LD19 on and off,
three fresh seeds:

| | Today's (Ki 65), full / low battery | Best found (Ki 72), full / low battery |
|---|---|---|
| Swing after a 0.4 m/s shove | 16-18 / 17-20 deg | 16-19 / 18-20 deg |
| Settled after it | 0.6-0.8 / 0.7-1.3 s | 0.6-0.7 / 1.4-1.5 s |
| Biggest shove survived | 0.53-0.56 / 0.44-0.46 m/s | 0.51-0.55 / 0.41-0.45 m/s |
| Speed-step error | 2.0-2.7 / 1.1-1.7 % | 0.7-1.1 / 0.8-1.1 % |
| Braking lean | 4.4-4.5 / 4.7-4.9 deg | 4.9-5.0 / 5.2-5.4 deg |
| Braking distance | 34 / 32-33 cm | 31 / 30 cm |
| Rocking after a stop | 16 mm/s, 2.6 cm / 18-19 mm/s, 2.9 cm | 16-17 mm/s, 2.4-2.5 cm / 19-20 mm/s, 2.7-2.8 cm |
| Integral used | 59-64 / 57-62 % | 54-59 / 52-56 % |
| Time at the PWM limit | 0 | 0 |
| Shake above 3 Hz | 0.3-0.5 deg/s | 0.3-0.5 deg/s |
| Falls | none | none |

Cost per case (mean of three seeds; the raise penalty is 0 for both):

| Case | Today's | Best found | Gain | Must beat | |
|---|---|---|---|---|---|
| 150 mm, LD19, full | 8.44 | 7.83 | +0.61 | 0.43 | yes |
| 150 mm, LD19, low | 8.60 | 9.50 | -0.89 | 0.96 | no |
| 180 mm, LD19, full | 8.76 | 7.87 | +0.89 | 0.43 | yes |
| 180 mm, LD19, low | 9.57 | 9.46 | +0.11 | 0.96 | no |
| 150 mm, no LD19, full | 8.32 | 7.88 | +0.44 | 0.43 | yes |
| 150 mm, no LD19, low | 8.65 | 9.55 | -0.90 | 0.96 | no |
| 180 mm, no LD19, full | 8.34 | 7.71 | +0.63 | 0.43 | yes |
| 180 mm, no LD19, low | 8.60 | 9.41 | -0.81 | 0.96 | no |

Seed-to-seed spread of one case's cost: 0.00-0.07. "Must beat" is the guess
spread: what the Jetson height and the LD19 do to today's cost at that
battery level. The low-battery loss is the settle time: with Ki 72 the robot
takes 1.4-1.5 s to stay within 2 deg of its stance after the shove. Today's
gains take 0.7-0.8 s in three of those four cases and 1.3 s in the fourth.

Harsh models (LD19 on, both heights, both battery levels, three seeds: 36
tests each). Cost and shake are the mean, cost with its lowest and highest
seed:

| Model | Today's: cost, shake, falls | Best found: cost, shake, falls |
|---|---|---|
| Play 1 deg, soft gears, 2 ms lag | 9.25 (9.24-9.26), 0.58 deg/s, 0 | 8.98 (8.96-9.00), 0.67 deg/s, 0 |
| Play 3 deg, soft gears, 5 ms lag | 9.56 (9.55-9.58), 0.66 deg/s, 0 | 33.33 (33.31-33.35), 0.79 deg/s, **3** |
| Play 4 deg, softer gears, 8 ms lag | 34.00 (34.00-34.01), 1.66 deg/s, 3 | 58.88 (58.73-58.99), 1.64 deg/s, **6** |
| Play 1 deg + case rocking at 6 Hz | 7.88 (7.88-7.89), 0.71 deg/s, 0 | 7.53 (7.52-7.54), 0.88 deg/s, 0 |
| Play 1 deg + 2 ms more loop delay | 9.39 (9.36-9.42), 0.66 deg/s, 0 | 9.27 (9.08-9.40), 0.77 deg/s, 0 |

**Verdict: keep today's gains.** Velocity_Ki 72 tracks speed better (error
about 1% instead of 2-3%), stops 3 cm shorter and leaves 5 points more
integral headroom. It pays with 0.5 deg more brake lean, up to 0.03 m/s less
shove tolerance, and up to twice the settle time at a low battery. It loses three
of the eight cases outright and clears the spread in only four. It falls on
two harsh models where today's gains fall less or not at all. The search's
own favourite, Ki 78, does the same and fails four of the five harsh models.

**A second draw** (`--seed 1`, 131 gain sets) gives the same answer by another
road. Its best on fresh seeds is 27000 / 150 / 13000 / 67: mean cost 8.50
against 8.66. It gains 0.05-0.36 in seven cases and loses 0.24 in one, all
under the spread it must beat (0.43 and 0.96), and it falls 4 times on the
harshest model against today's 3. Two of its top five raise Balance_Kp to
28500; neither clears the spread in any case.

What the searches did not find: any reason to move Balance_Kp, Balance_Kd or
Velocity_Kp. Today's values are at or next to the best the sim can see.

Even today's gains fall in 3 of 36 tests on the harshest model (a 0.4 m/s
shove at a low battery). That model is a guess at the worst the hardware could
be, not a measurement.

### Back face (run because it is nominally ahead on balance)

119 gain sets tried. **Today's gains rank first** (search cost 8.52). The
best other set (26500 / 150 / 13000 / 65) gains between -0.14 and +0.12 per
case, against 0.32-0.45 needed. Keep the gains there too. On the harshest
model the back-face robot does not fall but shakes at 19 deg/s; under the
case it falls in 3 tests and shakes at 1.7 deg/s.

### Turn and speed steps with the pack on

`sim/test_velocity.py`'s checks (steps within 10%), run on the robot with the
pack under the case, LD19 on, full battery, today's gains. `tune_gains.py`
prints them.

| Check | Jetson at 150 mm | Jetson at 180 mm |
|---|---|---|
| Turn 30, 60, 120, -60 deg/s, 1 s in | 29.9, 60.0, 119.8, -60.0 | 29.9, 60.0, 119.8, -60.0 |
| Turn 10 deg/s, 1 s in | 9.2 | **8.7 (fails: needs over 9.0)** |
| Turn 10 deg/s, 2.5 s in | 10.0 | 10.0 |
| Speed 100, 200, 300, 500, -300 mm/s, 2 s in | 97.4, 194.7, 292.1, 486.8, -293.5 | 98.7, 195.3, 292.3, 486.4, -291.8 |
| Heading drift in 5 s at 0.3 m/s | 0.0 deg | 0.0 deg |

One check fails by the letter: the 10 deg/s turn step reads 8.7 deg/s after
1 s with the Jetson at 180 mm. **No turn-gain change is proposed**, because:

- It is settling time, not a wrong rate. It reads 10.0 by 2.5 s in every case.
- It is not the pack. The same check without the pack reads 9.5 and 9.2
  (Jetson at 150 and 180 mm), and the bare robot, which passes at 1 s, dips to
  8.6 half a second later. At 10 deg/s the wheels sit near the dead zone and
  stick.
- The pack and holder under the case raise the body's yaw inertia by 7%
  (0.00285 to 0.00305 kg m2). The 30-120 deg/s steps did not move.
- The loop behind this check is the Jetson's turn-rate loop in
  `firmware/APP/drive_cmd.c`, not `Turn_Kp` / `Turn_Kd`.

## The holder (`cad/battery_riser.py`)

`cad/.venv/bin/python cad/battery_riser.py` writes `cad/out/battery_riser.*`
(STL, STEP, and a 3MF with the holder and the gate on one plate) and previews.
`cad/.venv/bin/python -m pytest cad -q` checks the fit
(`cad/test_battery_riser.py`). It replaces the riser of the earlier doc, which
was for the larger pack.

| | |
|---|---|
| Holder | 142.5 × 93.4 × 19.5 mm, a U-shaped frame in the Jetson tray's footprint, open at the back |
| Gate | 78.8 × 14.7 × 6.0 mm bar across the open end |
| Mass | 26.4 g by the 20% infill formula, 48.0 g if it prints solid (walls are 2-3 mm). The sim uses 37 g (ESTIMATE) |
| Case lift | 19.5 mm = 18.0 mm pack + 1.5 mm slack. No floor under the pack: it lies on the top plate |
| Pack clearance | 0.75 mm a side; 0 at the front stop; 1.5 mm at the gate and on top, both filled by foam |
| Flat underside | 6060 mm², of which 2526 mm² is over the 92 × 80 mm plate |

- **Pack in and out:** it slides in from the back with the tray on. To take
  it out, undo the gate's one screw, slide the gate 7 mm sideways out of its
  hook, and pull the pack out.
- **What holds the pack:** two side rails, a front stop (it centres the pack
  under the case), the gate at the back, the plate below, and a foam pad on
  the pack's top that the tray presses on.
- **Tray to holder:** four M3 × 12 self-tapping screws through the tray's
  foot slots into 2.6 mm pilot holes. Not M3 × 16: it bottoms out.
- **Holder to robot:** double-sided tape under the frame, plus cable ties
  through eight slots at ±41 and ±51 mm across. The inner slot of each pair
  only works if the real plate has an opening there (MEASURE).
- **Tape must be thin (0.25 mm or less).** The pack stands on the plate and
  the holder stands on its tape. With 1 mm tape the gap over the pack is
  2.5 mm, and a 2 mm pad no longer clamps it. Use a 3 mm pad then.
- **Cable:** all four pack corners are open. Lead at the back: over the gate
  bar, forward along a side bay to a strap saddle. The Jetson's DC jack is
  above the front of the bay on the robot's right. There are 13.5 mm between
  the pack's end and the tray's edge, so the lead bends at about 10 mm radius
  or sticks 5-10 mm out past the tray.
- **Hardware:** 4 × M3 × 12 self-tapping screws, 1 × M3 × 12 machine screw
  and nut (gate), 2 mm soft self-adhesive foam (two 10 × 30 mm strips on the
  pack's top, one 20 × 14 mm on the gate tab), 4 cable ties up to 4.8 mm, a
  strap up to 8 mm for the socket, a plug-to-plug barrel lead.
- **Print:** holder floor down, gate flat on its back, no supports, 3 walls,
  20% infill. PETG preferred: it sits under a warm Jetson.
- **Before printing, measure:** the pack (`PACK`; it does not fit if thicker
  than 19.5 mm or wider than 59.4 mm), where the lead leaves it and the
  socket's diameter (`LEAD_D`, `SOCKET_D`, `SADDLE_AT`), the top plate
  (`PLATE_HALF_W`, `PLATE_HALF_L`), and anything proud of the plate under the
  pack.
- **Not checked:** the Jetson dev kit's lowest input voltage against a 3S
  pack near empty (about 9 V), and which of the pack's leads carries power.

## Firmware to-do for the robot test (nothing is changed yet)

Both in `firmware/APP/mode/app_mode.c`:

| Where | Constant | Now | Change to |
|---|---|---|---|
| `Set_Mid_Angle()`, `case Normal:` | `Mid_Angle` | 0 | the robot's standing reading, a whole number of degrees. Sim: +3 or +4 |
| `Set_PID()`, Normal branch | `Balance_Kp` | 27000 | no change |
| | `Balance_Kd` | 150 | no change |
| | `Velocity_Kp` | 13000 | no change |
| | `Velocity_Ki` | 65 | no change |
| | `Turn_Kp`, `Turn_Kd` | 1700, 20 | no change |

- `case Normal:` shares its `Mid_Angle = 0` line with `U_Follow`, `U_Avoid`,
  `Weight_M`, `Line_Track` and `PS2_Control`. Give `Normal` its own line.
- `Mid_Angle` is an `int`. It also moves the pick-up and put-down windows in
  `app_control.c`, which is what you want.
- The sim's reading is mostly the IMU's fitted tilt offset (-4.3 deg, from
  fits of -4.9 and -3.7). The pack under the case changes the reading by only
  0.2 deg (3.30 to 3.49 with the Jetson at 150 mm). So expect the robot's
  reading to stay near the 3 deg it showed on 2026-12-01.
- When the firmware's value changes, `MID_ANGLE` in `sim/balance_sim.py`
  should follow, and `KEY_TABLE_BEFORE` in `sim/test_velocity.py` be recorded
  again.

## On the robot

1. Weigh the pack and the printed holder. Put the numbers in
   `sim/check_battery_spots.py` (`BATTERY_KG`, `HOLDER_KG`) and re-run it.
2. Mount the holder and the pack. Nothing may rock: the pack's top presses on
   the tray, and the holder is fixed to the plate. Weigh the robot (sim: 1583 g).
3. Flash nothing yet. Record a 20 s standing run (`tools/log_robot.py`, hands
   off). The mean of `angle_x100` / 100 over the hands-off part, rounded, is
   the new `Mid_Angle`.
4. Set it in `Set_Mid_Angle()` for Normal mode, flash, and record the usual
   run: a push or two, then 20 s hands-off.
5. Pass: no shake above 3 Hz (`sim/fit_drivetrain.py`'s `shake()`: about 2-5
   deg/s as on 2026-12-01, not 35-80), and it recovers from pushes. Then a
   speed step test (`jetson/step_test.py`).
6. Measure the camera and LD19 heights again (`--cam-height`,
   `--lidar-height`): both are 19.5 mm higher.
7. If it shakes: check that the pack and holder are tight first, then tell
   the next person before touching the gains
   (`docs/2026-12-01-balance-sim-to-real.md`).

## What this can't tell you

- **Fast shakes.** The plain sim shows 0.3-0.5 deg/s for every spot and gain
  set. The robot's 8-19 Hz shakes of 2026-12-01 never appeared in it.
- **The Jetson's height** (150 or 180 mm) is still a guess, and it moves the
  results as much as the choice of spot does. Stage 0 of
  `docs/2026-12-01-balance-sim-to-real.md` measures it.
- **Motor torque** is the datasheet's. The push fits wanted less.
- **The pack and holder masses** are a listing and an estimate.
- **The chassis sizes** are from the ROS version's mesh.

## Reproduce

```
PY=~/.venvs/carlab-sim/bin/python
$PY sim/check_battery_spots.py --follow                # placement tables, about 1 minute
$PY sim/check_battery_spots.py --lifts                 # holder height, about 1 minute
$PY sim/tune_gains.py                                  # gains, under the case, about 6 minutes
$PY sim/tune_gains.py --spot "back face, low"          # gains, back face
$PY sim/tune_gains.py --seed 1                         # another draw of the random candidates
$PY -m unittest sim/test_battery_pack.py               # about 6 seconds
```

The no-pack turn check: `tune_gains.step_case(Case("no battery", 0.18, True,
1.0, 0, 3))`, with `Case` from `check_battery_spots`.
