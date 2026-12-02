# After milestone 1: finding people again and driving around things — roadmap

> **Replaced on 2026-12-02** by `2026-12-02-beacon-free-following-and-search-plan.md`,
> written once the sensor was chosen (an LD19 2D LiDAR). This file is kept as the
> earlier reasoning.

Milestone 1 (`docs/superpowers/plans/2026-11-26-milestone1-jetson-drives-robot.md`)
follows a person the camera can see. This is the plan for the hard part: keep
following when they leave the view (around a corner, behind something), get
around obstacles on the way, and, as a stretch, notice someone jumping over
the robot. It is a roadmap, not a design: each stage gets its own design and
plan when it starts.

## What the robot can sense (the constraint everything depends on)

| Sensor | What it gives | What it can't |
|---|---|---|
| ELP USB camera, on a 127 mm mast | people (YOLO), bearing; distance from box size or feet | depth of anything else; nothing behind or beside |
| One ultrasonic sensor, facing forward | one distance straight ahead, ~2-400 cm, a narrow cone | which way is open; anything off-axis |
| Wheel encoders + gyro (telemetry, 200 Hz) | odometry: how far and which way the robot moved | drift over long runs; wobble from balancing adds noise |

The search and the detours both need a map of where walls and obstacles
are. Nothing above gives one beyond "something is ahead". So the first
decision is the sensor:

- **Add a 2D lidar on the Jetson's USB (recommended).** Walls all round, 5-10
  times a second: corners, doorways and obstacles become a map; it sees
  behind the robot (helps the jump-over goal); scan matching corrects
  odometry drift. The firmware already has Yahboom lidar modes (`APPLidar/`),
  which suggests a kit lidar fits mechanically. Cost: money, a mount on the
  case lid (the camera mast is at the front), USB power.
- **Camera only.** Estimate free floor from the image (floor segmentation, or
  a small monocular depth model such as Depth Anything V2 small) using the
  known camera height and the tilt from telemetry. No purchase; a short,
  noisy, forward-only map that competes with YOLO for the GPU.

Everything below works with either; the lidar makes stages D and E far more
reliable.

## Stages

Each stage ends in a demo and a number to beat. Later stages depend on
earlier ones in the order given.

### A. Know where the robot is
- Odometry on the Jetson from telemetry: heading from the turn gyro (minus
  its 7.5 raw offset, re-measured at each start while standing), distance
  from the encoders. Pose (x, y, heading) at 200 Hz.
- Firmware: add the ultrasonic distance (`g_distance`) to the telemetry line.
- Camera calibration: lens field of view, distortion (OpenCV checkerboard),
  mounted height and tilt. Replace the placeholders in `jetson/geometry.py`.
- **Check:** drive a 2 m square by command: back within 15 cm and 10 deg of
  the start. Person distance estimates within 15% from 1 to 4 m.

### B. Keep the person in the world, not just in the picture
- Person position = robot pose + bearing + distance, filtered by a
  constant-velocity Kalman filter. When they disappear, the filter keeps
  predicting where they're going, with growing uncertainty.
- Re-identification: keep a gallery of appearance embeddings of the chosen
  person for the whole session (BoT-SORT's ReID features, or a dedicated
  person-ReID model), including the frame they were clicked in. Freeze
  updates while people overlap. Re-take the target only above a confidence
  threshold, so a bystander who appears first isn't followed.
- **Check:** two people cross: still following the right one, 9/10. Target
  leaves, a bystander walks in first, target returns: no wrong-person
  follow, 10/10.

### C. Simple search: go where they were last seen
- Lost for more than ~1 s: drive to the last seen position (from B), face
  their direction of travel, turn ±90 deg looking, then stop and say so in
  the web UI.
- This is the baseline the smarter search has to beat, and for a single
  corner it often does the right thing already.
- **Check (blind corner):** the person walks around a corner 1.5 m ahead.
  Re-found 8/10 within 10 s.

### D. Obstacles
- **Safety reflex in the firmware:** in the Jetson drive state, refuse
  forward speed when the ultrasonic reads under ~25 cm. In the firmware, so
  it holds even if the Jetson lags. Reported in telemetry.
- **Map on the Jetson:** a rolling occupancy grid around the robot (5 cm
  cells, ~6 x 6 m), registered with the odometry: free / occupied / unknown,
  from the lidar (or the camera's floor estimate plus ultrasonic hits).
- **Planner:** A* on the grid with obstacles grown by the robot's radius plus
  a margin, re-planned a few times a second; a path follower turns the path
  into speed and turn-rate commands for `link.drive()`. While the person is
  visible it plans to a point 1.5 m short of them; in a search, to the
  viewpoint stage C or E picked.
- **Check:** a chair in the way of a fixed goal 3 m ahead: reached 10/10,
  never closer than 10 cm to the chair.

### E. Smarter search (the RPF idea from the earlier stack review)
- Candidate viewpoints at the edge between seen and unseen space near the
  last seen position, ranked by the person's last motion, what each would
  reveal, and travel distance. After a clear look that finds nobody, lower
  that branch; if the view was blocked, keep it.
- **Check:** the blind-corner test plus a T-junction: re-found more often or
  sooner than stage C.

### F. Stretch: someone jumps over the robot
- Cue: the person is close and approaching fast, then leaves through the top
  of the frame. Treat "went overhead" as one hypothesis: turn 180 deg and
  look; with a lidar, legs appear behind the robot. Confirm identity (B)
  before following again.
- **Check:** 5 trials, re-found behind the robot 4/5.

## Testing in the sim first

The MuJoCo model can take walls, a moving stand-in person
(`sim/check_follow.py` has one), a rendered camera and simulated range
sensors (MuJoCo rangefinders or ray casts as a lidar). Stages B-E can be
developed against the corner and chair scenarios there before the robot runs
them. Worth adding during stage A.

## Risks
- **Balance with the Jetson on top:** extra weight high up changes the
  balance loop. Weigh it, add it to the sim, re-check before relying on any
  of this (milestone 1's test day covers it).
- **Wobble:** the balancing robot pitches all the time, which moves the
  camera. Correct distance estimates with the tilt from telemetry.
- **Compute:** YOLO takes ~40 ms a frame on the Orin Nano before TensorRT.
  ReID, mapping and planning share the rest. TensorRT export is the first
  lever.
- **Odometry drift:** fine for one corner, not for a building. The lidar's
  scan matching is the fix.
- **Power and run time:** the Jetson draws up to ~25 W; how it's powered on
  the robot is still open.

## Decisions for Tom
1. Buy a 2D lidar, or go camera-only?
2. What does the demo course look like (hallway, corner, doorway, obstacles)?
   It sets which stages are needed.
3. The deadline, which sets how far down the list to plan.
