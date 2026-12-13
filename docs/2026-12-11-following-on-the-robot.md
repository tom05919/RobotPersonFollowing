# Following on the robot: what goes wrong (2026-12-11)

**2026-12-12 update.** The rear returns in finding 1 disappeared as the robot
drove away. Keep them in the map. See [the follow-up replay](2026-12-12-follow-replay.md)
for the revised diagnosis and checks.

The stack (`--controller stack --condition 5`) and OSNet identity ran on the
robot for the first time on 2026-12-11. Tom's verdict at the end of the night:
"significantly worse than earlier today". This note records what the logs and
recordings show, what was changed, what is still broken, and how to check a
fix against the robot's own data.

Nothing below the "Still broken" heading is fixed. The two causes of the spin
at Follow start are confirmed by replaying the recording; the rest are
measured, with their fixes still to choose.

## What Tom saw

- **Follow start:** with him standing still in front, the robot turns left and
  right a few times before it approaches. Sometimes it turns its back on him.
- **Standing still:** his estimate (green dot) and the goal (purple) jump
  around in the top-down view while the camera shows him still.
- **After approaching:** it does "random things", drives off, or searches when
  he's right there.
- **Too close:** it got so close it lost him. He asked for 1.2 m (done).

## Data

All on the Jetson, in the follow service's folder (the service runs Ty's
copy of `jetson/`; see AGENTS.md). Nothing is in git.

| File | What | Code |
|---|---|---|
| `logs/follow_20261211_133757.csv`, `_135434.csv` | The "earlier today" runs Tom compares with | `a11abaf`, colour looks |
| `logs/follow_20261211_201703.csv`, `_211118.csv`, `_214618.csv` | First OSNet runs | `d14bc59` to `512c65b` |
| `logs/follow_20261211_220045.csv` | Robot not driving (no telemetry); Tom standing still. The leg-split finding | `809367f` |
| `logs/follow_20261211_222051.csv` | Driving; lost him twice up close | `808fe62` |
| `logs/follow_20261211_223955.csv` | Driving, with per-step timings | `d8c8715` |
| `logs/topdown_20261211_223954.jsonl` | The same run's top-down view every frame: scan, map, path, goal, estimate, and the navigator's pushes (`nav`) | `d8c8715` |
| `runs/follow_20261211_*` | Each follow session's pictures, boxes, chosen box and telemetry (`run_video.py` draws one) | |

The frame log's columns are `follow_person.LOG_COLUMNS`. The ones used here:
- `bearing_deg`, `distance_m`: the camera's box;
- `est_x`, `est_y`, `goal_*`, `pose_*`: odometry frame;
- `cmd_speed`, `cmd_turn`: what was sent;
- `robot_state` 14: motors on;
- `gate`: why the safety gate cut the command;
- `ms_*`, `age_ms`: timings, from `d8c8715` on.

The `t` column is `time.monotonic()`, not the time of day. The file name is
when the app started.

`jetson/nav_replay.py` replays a top-down recording through a fresh map and
the navigator, and prints the command it would send at given times. Copy the
`.jsonl` off the Jetson first (88 MB for 4 minutes; cut it down with `head`
or a time filter).

## Changed on 2026-12-11, in order

| Commit | Change | Outcome on the robot |
|---|---|---|
| `6747580` | Camera fixed at 6 ms exposure, gain 50; TargetLock learns from the uncrowded track; blur guard; cosine band 0.62 / 0.85 from labelled sessions | Identity better on replayed sessions (right 25 to 28, wrong 6 to 0, lost 9 to 8 of 40) |
| `512c65b` | Bearings turned back by the odometry turn since the picture was taken; the stack keeps 1.2 m | The estimate held to 2-4 cm while the robot turned. The 1.2 m caused finding 2 |
| `809367f` | Walking hysteresis (on above 0.4 m/s, off below 0.2); goal moves at most 1.5 m/s; box range scaled by the legs | Didn't stop the goal jumping: the jumps came from finding 3 |
| `808fe62` | With a leg cluster matched, direction from the camera, range from the cluster | Stops the hop between legs (test on the logged case). Adds camera lag while turning (finding 5) |
| `d8c8715` | Per-step timings in the frame log; the navigator's pushes in the top-down recording | Measurement only |

The service now runs with `--record-world` (added to its systemd override).
That costs about 20 MB a minute of disk, and at most a few ms a frame inside
`ms_after`. Take it out once this is solved.

## Still broken

### 1. The LiDAR maps the robot's own body as a wall (confirmed)

In 2,752 scans of the 22:39 recording, the sectors 110-160 deg off straight
ahead, on both sides, had a return within 0.32 m in about 2 of 3 scans:

| Sector (deg, robot frame) | Return within 0.32 m | Return beyond 0.4 m |
|---|---|---|
| -160 to -110 | 0.61-0.69 of scans | 0.30-0.42 |
| 120 to 160 | 0.62-0.68 | 0.28-0.42 |
| 90 to 100 | 0.53 | 0.96 |
| -170 to 170 (through 180) | none: within 0.10 m, dropped by `body_radius` | |

The nearest returns are 0.11-0.15 m at about ±155 deg, growing to 0.30 m at
about ±115 deg: a V behind the LiDAR, the robot's own frame. Why a third of
scans see past it is not known (the robot's lean moving the scan plane is a
guess). The 90-100 deg piece at about 0.22 m is probably a wheel or a cable.

The map marks those returns occupied. At Follow start the navigator's body
term (`rmp.py` `obs_body`) saw a wall 0.00-0.02 m from the axle, with a metric
of 255-1316 (normal: under 10). The push from it, plus the control point's
push, swamps the goal's sideways pull and turns the robot, usually away from
the person.

Replayed with `nav_replay.py`, first command at each Follow start:

| Time (`t`) | Person | As on the robot | Rear returns within 0.32 m dropped |
|---|---|---|---|
| 31540.28 | +1 deg, 1.86 m | turn -101 deg/s | +16 deg/s |
| 31597.92 | -25 deg, 1.81 m | +56 deg/s (away) | -35 deg/s (toward) |
| 31658.70 | -13 deg, 2.08 m | +83 deg/s (away) | -9 deg/s |

The robot then turned at 110-120 deg/s for 0.5-0.8 s, and the camera lost him
while it swung.

**Fix to make:** drop returns within about 0.32 m in the rear sectors
(|angle| >= 110 deg), and within about 0.25 m at 90-100 deg on the left. Keep
returns beyond those ranges.
- `scan.mask()` takes only whole wedges (`StackConfig.lidar_mask`), which
  would blind the rear entirely, and a circle (`body_radius`, 0.10 m), which
  can't grow to 0.32 m without hiding legs ahead. Add a range-limited wedge.
  `follow_person.py` builds `StackConfig` without a mask today.
- Re-measure on the robot in the way `scan.learn_mask()` expects: nothing
  within 0.5 m, robot upright, 30 s of scans.

### 2. Closer than the follow distance, the robot turns its back on them (confirmed)

At `t` 31627.49 Tom stood 0.60 m away. The standing rule puts the goal 1.2 m
from him on the line to the robot: 0.56 m behind the robot. `rmp.py`'s rule
"a goal far behind: turn to it rather than reverse" (`reverse_range` 0.6 m)
turned the robot left at 120 deg/s toward that goal, away from him. The
replay gives +120 deg/s with or without the body mask. This came with the
move from 0.5 m to 1.2 m (`512c65b`).

**Fix to make:** in `goals.py` `_follow_point`, when they stand closer than
`FOLLOW_DISTANCE`, hold where the robot is and face them. Don't reverse: the
rear is blind close up once finding 1's mask is in.

### 3. The estimate runs off when the box is lost up close

From `logs/follow_20261211_222051.csv`:
- `t` 100.4 s (from the first row): the robot drove past Tom at 0.77-0.94 m.
  His box was cut off at the picture's right edge, then lost. The estimate went
  from 0.75 m to 11.6 m away in 7.5 s, and the robot drove after it at 0.5 m/s.
- `t` 42.1 s (not driving): Tom walked up to 0.65 m, his box filled the
  picture and was lost. The estimate kept his approach speed, passed through
  the robot (0.23 m) and ran off behind it to 6 m.

The constant-velocity filter (`person.py`) keeps predicting at the last
velocity while hidden. Legs-only updates (`_legs_only`) then take nearby
clusters, which can feed that velocity. The velocity itself is inflated just
before the loss by a fast-moving bearing (the robot turning close to him).

In that run the robot spent 194 driving frames following and 460 searching
(`trail`, `viewpoint`), against about 1,670 and 180 at 13:37.

Candidates, none tried:
- Decay the velocity while hidden, faster when they were close.
- Don't predict past the robot: a person lost within about 1 m is beside
  or in front of it.
- Hold the estimate when the box is lost at the picture's edge with them
  close.

### 4. The loop slowed from 8.3 to 6 Hz when OSNet went in

| Log | Loop while driving | Max-rate turns (share of driving frames) |
|---|---|---|
| 13:37, 13:54 (colour looks) | 8.1-8.3 Hz (121-124 ms) | 9-11% |
| 20:17, 21:11, 21:46 (OSNet) | 6.1-6.2 Hz (161-164 ms) | 20-27% |
| 22:20, 22:39 | 5.9-6.3 Hz | 11% (fewer driving frames) |

Where a driving frame's 158 ms went (22:39, 609 frames, median / p90 in ms):

| Step | Median | p90 | What |
|---|---|---|---|
| `ms_track` | 77 | 87 | `model.track`: YOLO26n plus BoT-SORT. The network alone is 36 ms (status line) |
| `ms_looks` | 23 | 31 | OSNet on up to 8 boxes |
| `ms_scan` | 17 | 20 | `stack.on_scan`: cleanup, legs, map |
| `ms_lock` | 1 | 10 | TargetLock (the classifier refit every 0.5 s) |
| `ms_stack` | 5 | 45 | `stack.update`; the p90 is A* replans |
| `ms_after` | 16 | 18 | recording, drawing, the page's JPEG, the top-down view |
| `age_ms` | 140 | 165 | how old the picture is when its boxes come out |

So a command acts on a picture about 185 ms old. At 120 deg/s that's 22 deg
of turn. Where to win time, roughly in order:
- **BoT-SORT's extra 40 ms.** Its camera-motion step (`gmc_method:
  sparseOptFlow`, optical flow on every frame, on the CPU) and its own ReID
  (`with_reid: True`, `jetson/botsort_reid.yaml`). TargetLock no longer uses
  the tracker's looks. Time `gmc_method: none` and `with_reid: False` on
  recorded frames before changing it. Without GMC, track numbers may switch
  more while turning; TargetLock re-finds by looks.
- **TensorRT YOLO:** `jetson/bench_yolo.py` exports and times it.
- **OSNet only every other frame** for people already well known.

The full-rate turns are likely what makes the slow loop hurt: each 160 ms
step can turn 20 deg. The firmware's 120 deg/s cap is the only limit on the
stack's turn rate (`RMPParams.max_turn_dps`). A lower cap while the person is
nearly ahead is worth trying once findings 1 and 2 are fixed.

### 5. Camera lag while turning

`camera.CAMERA_LAG_S` is 0.03 s, a GUESS. `_turned_since` turns each bearing
back by the odometry turn since the picture was taken. With `808fe62` the
camera's direction places the person directly, so any lag left over drags the
estimate during a turn. In 22:20's spin at 315 s the estimate's range fell
from 1.9 m to 0.25 m in 0.7 s while Tom stood at about 2.2 m. That's probably
this lag plus finding 1's spin. Measure the real lag (film a phone stopwatch
with the camera, or turn the robot past a mark and compare the box's bearing
with odometry). If turning still drags the estimate after findings 1-2, set
`CAMERA_LAG_S` from that, or go back to the cluster's direction while turning
fast.

### 6. Legs seen as two clusters

In `logs/follow_20261211_220045.csv`, Tom stood still for minutes:
- **Camera:** -22.7 deg, standard deviation 0.22 deg.
- **LiDAR:** two clusters 0.43 m apart, at -17 and -30 deg, probably his two
  legs, not paired.
- **Estimate:** hopped between the clusters, -15.6 to -30 deg, standard
  deviation 3.2 deg. That read as 0.9 m/s sidesteps and turned on the walking
  rule. The goal moved over 15 cm in 45 of 147 frames.

`808fe62` removed the sideways hop. Why the legs weren't paired is not known:
`legs.py` pairs legs up to 0.60 m apart, so one leg was probably measured
wider than `LEG_MAX_W` (0.20 m) and counted as "both legs". The scans weren't
recorded then. The top-down recording has them now: run `legs.find_legs` on
those points around the person to see the widths.

### Other things seen

- **No telemetry:** with the robot's board not sending (KEY1 not pressed),
  the gate says `stale telemetry` every frame and nothing moves. The 22:00
  run was all like this.
- **`lidar ahead` / `lidar behind`:** both appear while it turns on the spot.
  Finding 1's body returns are the likely cause of `lidar behind`.
- **Process:** the service's old process aborted with a core dump on restart
  ("FATAL: exception not rethrown"). The new one started cleanly.

## What I'd do next

1. Fix findings 1 and 2. Check them with `nav_replay.py` on the 22:39
   recording: the four Follow starts above should turn toward the person, or
   hold and face them.
2. Run on the robot, with `--record-world` still on, and click Follow a few
   times standing still at 1-2 m and once at 0.6 m.
3. Fix finding 3, then cut the loop time (finding 4), timing each change in
   the `ms_*` columns.
4. Only then look at finding 5's lag and finding 6's leg widths, if the
   estimate still moves while he stands still.

Test on the robot after each step. The sim never showed finding 1: its
LiDAR doesn't see the robot's own body.
