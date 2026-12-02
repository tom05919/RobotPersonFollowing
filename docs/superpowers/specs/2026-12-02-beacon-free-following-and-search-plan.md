# Following a person without a beacon, and finding them again: plan

Basic following works (milestone 1). This is the plan for the next part:
keep following when the person is hidden or out of view, find them again
when they're lost, and drive around obstacles on the way. It replaces the
stages in `2026-11-26-search-and-avoid-roadmap.md`, now that the sensor is
chosen (an LD19 2D LiDAR). Like that roadmap, each stage gets its own design
and implementation plan when it starts.

## Goal

Take the leader-following system from ETH Zürich, drop its RF beacon, and add
the map-based search from RPF-Search, on a low-cost two-wheel balancing robot
with a camera and a 2D LiDAR. ETH's system has one reactive controller that
always runs, and an estimator that keeps predicting the leader while they're
hidden.

The research question, and the point of the outreach to ETH: **how much of
the ETH system's robustness came from the beacon, and how much can a
map-based estimate of where the person is, plus an active search, win back
without it?**

## The papers, and what we take from each

Checked on 2026-12-02 against the papers' arXiv HTML versions and the
repositories.

### ETH: Obstacle-Avoidant Leader Following with a Quadruped Robot

ICRA 2025, [arXiv 2410.00572](https://arxiv.org/abs/2410.00572),
[project page](https://leggedrobotics.github.io/obstacle-avoidant-leader-following/).
It's joint work by two ETH labs: the Robotic Systems Lab (RSL: the first
author, Marco Hutter) and the Autonomous Systems Lab (ASL: Victor Reijgwart,
Roland Siegwart, who wrote Waverider and Wavemap). The robot is ANYmal. The
leader carries a pocket RF transponder that a custom Angle-of-Arrival sensor
reads, alongside a Velodyne VLP-16 LiDAR and cameras. The paper describes no
search for a lost leader. No code is released.

| Their part | Us | How |
|---|---|---|
| Constant-velocity EKF on the leader, fed by 3D LiDAR, cameras and the beacon | **Adapted** | The same filter, fed by the camera's direction to the person and the distance to their leg cluster in the 2D LiDAR scan. No beacon |
| Picking the leader out from other people, with the beacon's help | **Replaced** | Click the person on the follow page, then `TargetLock`'s appearance matching |
| Goal: "a fixed set point next to the leader", placed from their position and velocity. It "does not explicitly backtrack the leader's path" | **Taken** | A set point at the follow distance (0.5 m), placed with the filter's velocity |
| Navigation: Waverider RMPs (Riemannian Motion Policies) for the goal, static obstacles and moving obstacles. They're blended into one acceleration, integrated into a velocity, and sent to ANYmal's locomotion controller at 50 Hz | **Taken, adapted** | The same policies and pipeline in 2D, applied to a point ahead of the axle. The output is speed and turn rate, which go through the braking limiter to the firmware |
| Moving obstacles: YOLOv8 boxes, taken out of the depth images before mapping | **Taken, adapted** | People come from LiDAR clusters and camera boxes. They're kept out of the static map and handled by the moving-obstacle policy |
| No graph search: purely reactive, to avoid "performance bottlenecks in the mapping or planning loop" | **Changed** | A* added for goals out of line of sight (see Navigation) |
| Wavemap 3D map from four depth cameras | **Dropped** | A 2D LiDAR occupancy grid |

### RPF-Search: Field-Based Search for Robot Person Following in Unknown Dynamic Environments

IEEE/ASME Transactions on Mechatronics,
[arXiv 2503.02188](https://arxiv.org/abs/2503.02188),
[project page](https://medlartea.github.io/rpf-search/), by SUSTech and IIT. Its
code is marked "TODO". While the person is visible, an MPC drives to a
following position. When they're hidden, RPF-Search picks a goal point, and
how it picks one depends on what hid them.

| Their part | Us | How |
|---|---|---|
| Deciding what hid the person: a structure, or a passing pedestrian (from box overlap) | **Taken, simplified** | Lost just as a tracked pedestrian crossed their direction: a pedestrian. Otherwise: a structure |
| Frontier search. Candidate points sit on the edge between mapped and unmapped space, each weighted by the chance the person is there, information gain, travel cost and collision risk, and by nearness to the last point chosen | **Taken** | Frontiers taken straight from the grid (free cells next to unknown ones), instead of their edge detection on a map image |
| Predicting where the person went: a regression model fitted to their past path, spread over time | **Adapted** | Starts from the Kalman filter's prediction. Fit their model later if that isn't good enough |
| Ruling out points they couldn't have reached in the time since (Dijkstra distance on the map) | **Taken** | The same grid search the A* planner uses |
| Overtaking field and crowd-following field for pedestrian occlusion | **Dropped for now** | The robot is too slow to overtake people, and these matter in crowds. A pedestrian crossing in between is handled by the filter's prediction plus avoidance |
| MPC for following | **Dropped** | ETH's RMPs |
| Octomap, visual-inertial odometry | **Dropped** | 2D grid, wheel and gyro odometry |
| Evaluation: ablations, many runs, and go-to-last-location and go-to-predicted-location baselines | **Taken** | Those baselines match our simple-search and predictive-following conditions |

### Waverider and Wavemap

[Waverider](https://arxiv.org/abs/2405.13617) runs RMPs on Wavemap's
multi-resolution 3D occupancy map. It checks distant obstacles coarsely and
nearby ones finely. We take the idea only: RMPs that read obstacle distances
from the map. The [code](https://github.com/ethz-asl/waverider) has 3 commits
and says it's being refactored.
[Wavemap](https://github.com/ethz-asl/wavemap) is C++ with a ROS 1 interface
only, and ROS 1 doesn't target the Jetson's Ubuntu 24.04. Describe ours as "a
2D reimplementation of Waverider-style RMPs".

### Ours (in neither paper)

- **The beacon's replacement:** LiDAR leg tracking, matched to the camera's
  direction to the person.
- **A\* guidance** for goals behind walls, where purely reactive RMPs get stuck.
- **What a balancing robot needs:** a point ahead of the axle to steer, speed-up
  and braking limits, and a LiDAR tilt filter and turn correction.
- **A firmware safety stop** from the ultrasonic sensor.
- **A simulated beacon**, to measure what ETH's beacon is worth.
- **A keep-in-view term (stretch).** The idea isn't new: drone tracking has it,
  e.g. FAST Lab's Elastic Tracker. Read that work before calling ours a
  contribution.

## How it fits together

**Being hidden is not being lost.** One navigation controller runs all the
time: while following, while the person is hidden, and while searching. The
estimate of where the person is only decides where that controller goes.
ETH's estimator, goal and RMP navigation always run. RPF-Search's frontier
search takes over choosing the goal only when a structure hides the person and
the prediction has run out.

```
camera + LiDAR ─► perception & identity ─► where the person is (Kalman filter + trail + frontier weights)
                                                │
                                                ▼
                     goal selector: follow / predicted / trail / viewpoint  (with hysteresis)
                                                │
                                                ▼
        A* waypoints ─► RMPs on a point ahead of the axle ─► speed + turn rate
                                                │
                                                ▼
     speed-up/braking limiter ─► $V,<mm/s>,<deg/s># ─► firmware balance loop
```

## The robot as it is

| Part | What it is |
|---|---|
| Compute | Jetson Orin Nano Super, JetPack 7.2, Ubuntu 24.04, Python 3.12, PyTorch for CUDA 13. No ROS |
| Chassis | Yahboom STM32 balancing robot. The firmware runs the balance loop and takes `$V,<mm/s>,<deg/s>#`: at most 0.5 m/s and 120°/s. It stops 0.3 s after the last command |
| Camera | ELP USB camera on the 127 mm mast, 1280×720 at 30 fps. Field of view and height are still placeholders in `jetson/geometry.py` |
| LiDAR | LD19: 360°, 10 Hz, 4,500 points/s (0.8° apart at 10 Hz), 12 m range, 47 g, 5 V at about 180 mA. Sends one-way UART at 230400 baud through the kit's CP2102 USB adapter. The Jetson's kernel already has the `cp210x` driver |
| Other sensors | One forward ultrasonic sensor. Wheel encoders and gyro in the 200 Hz telemetry |
| Software today | yolo26n + BoT-SORT + `TargetLock`, `jetson/follow.py`, the click-to-follow page (`jetson/follow_person.py`), MuJoCo sim with 12 follow scenarios (`sim/check_follow.py`) |

These limits shape everything:
- **Speed:** the 0.5 m/s cap is below walking speed (about 1.3 m/s). In the
  sim, the robot can't keep up with walkers above 0.5 m/s.
- **Lean:** the robot has to lean to speed up or brake, about 7° when braking
  hard (`follow.py`).
- **Tilt reading:** the firmware's tilt is off by 3-4° while accelerating.
- **Yahboom's LiDAR code won't help:** `firmware/APP/APPLidar/` reads a
  different LiDAR's protocol (`0xAA 0x55` headers). The LD19 runs from the
  Jetson.

## Software decisions

- **Plain Python and numpy on the Jetson. No ROS 2 or Nav2.** Ubuntu 24.04
  would mean ROS 2 Jazzy, not Humble. The migration (TF tree, costmaps, a URDF)
  adds no behaviour, a Nav2 baseline mostly measures Nav2 tuning, and the LD19
  needs only a short packet reader.
- **Visualisation:** a top-down view on the existing follow page, showing the
  scan, map, person estimate and chosen goal, instead of RViz.
- **GPU:** YOLO, with a TensorRT export as the first speed fix (TensorRT 10.x
  vs 11.4 is untried on JetPack 7.2). **CPU:** everything else.
- **Re-identification:** keep `TargetLock`'s colour matching. OSNet x0.25 goes
  in only if it wins on recorded real runs, and then inside `TargetLock`'s
  rules for split leg boxes, not in their place. OSNet is trained on whole
  people seen from security-camera height. This camera is low and sees mostly
  legs up close.
- **Dropped:** Wavemap, C++/Eigen point-cloud code, FastAPI, Nav2 DWB.
- **Nothing is trained,** and there's no LLM or vision-language-action model.

## Method

### 1. LiDAR front end
- **Read packets** (header `0x54`, `0x2C`, speed, start angle, 12 × (distance
  mm, strength), end angle, ms timestamp, CRC-8). Find the port by USB ID
  (`10c4:ea60`), as `jetson/link.py` finds the robot.
- **Flip the angle sign.** The LD19 counts clockwise from the arrow on its case.
  The code uses left-positive. Then add the mounting angle.
- **Correct for turning.** One scan takes 0.1 s, so at 60°/s the robot turns 6°
  during it, which smears a wall 2 m away by about 20 cm. Rotate each point by
  the gyro heading at its timestamp.
- **Tilt filter.** With the LiDAR at height h, a lean of θ makes the scan
  plane meet the floor at h/tan θ. At 0.3 m: 5.7 m for 3°, 3.4 m for 5°, 2.4 m
  for 7°. Without a fix, every hard brake paints a fake wall ahead. Drop
  returns at or beyond that distance, using the pitch at each point's time and
  a margin for the tilt error. Behind the robot the plane lifts and misses low
  things.
- **Mask** the robot's own body and the mast's blind wedge, measured from the
  first scans.

### 2. Robot position
Odometry from the encoders and the gyro, with the gyro offset re-measured at
each start. Add LiDAR scan matching only if the 2 m square test fails.

### 3. Perception and identity
- **Camera:** YOLO and `TargetLock` say who the person is and in which
  direction.
- **LiDAR legs:** split the scan where the distance jumps, keep leg-sized
  clusters (about 5-20 cm wide), and pair them. These are geometric rules, not
  learned.
- **Fusion:** the leg cluster at the camera's direction gives the distance.
  This replaces the box-height estimate, with its 1.7 m height assumption and
  its field-of-view and pitch errors. It should improve today's follow app
  before any search exists. Box height stays as the fallback.
- **Out of view:** leg tracking keeps the person's position when they're beside
  or behind the robot. This is the stand-in for ETH's beacon.
- **Appearance memory:** looks of the clicked person, kept for the session,
  with updates frozen while people overlap. A clear identity match is required
  before following again.

### 4. Where the person is
- **Short gaps:** a constant-velocity Kalman filter (position, velocity,
  uncertainty) in the odometry frame. It keeps predicting while they're hidden.
- **Trail:** their recent path, timestamped. It's route guidance, not footsteps
  the robot must repeat.
- **Long gaps (RPF-Search):** weight the frontier points near where they were
  last seen, by:
  - the filter's predicted position, spread wider with time;
  - whether they could have reached that point by now (grid distance from where
    they were last seen, against their walking speed);
  - nearness to the last point chosen;
  - information gain, travel cost and collision risk.

  Pick the best. A clear look that finds nobody drops that point. A blocked
  look leaves it.

### 5. Map
A rolling occupancy grid: 5 cm cells, about 10 × 10 m. Each LiDAR beam marks
the cells it crosses as free and the cell where it ends as occupied. Cells no
beam has reached stay unknown. Tracked people stay out of this static map.
Unknown cells count as places the person may be, but never as safe for the
robot to drive into.

### 6. Goal selection (with hysteresis, so it doesn't flicker)
1. **Seen:** the set point at the follow distance.
2. **Hidden by a passing pedestrian:** keep going to the predicted position
   and avoid the pedestrian.
3. **Hidden by a structure, still predictable:** the predicted position, then
   the last point on their trail.
4. **Uncertain:** the best frontier viewpoint (section 4).
5. **Search time limit reached:** stop and say so on the page.

### 7. Navigation
**A\* (2-5 times a second, always on)** finds a route to the goal:
- Grow every occupied cell by the robot's half-width plus a margin. A* can then
  treat the robot as a point.
- Search only through free cells. Grown cells are never entered, so the route
  goes around obstacles.
- An extra cost near obstacles keeps the route off the walls. Unknown cells
  cost extra but aren't forbidden, so it can plan into the corridor the person
  walked down. The robot only drives into cells the LiDAR has seen as free.
- Cut the route to a few waypoints. Running A* all the time is simpler than
  detecting when the reactive layer is stuck. It takes milliseconds on 40,000
  cells, and corners, where reactive methods get stuck, are the main scenario.

**RMPs (every cycle, 20-50 Hz)** on a point 15-20 cm ahead of the axle. That
point can move in any direction even though the robot can't move sideways.
The policies, each with its own weighting, are:
1. pull toward a point about 0.5 m along the A* route;
2. push away from static obstacles, from the grid's distance field;
3. push away from moving people, including the person being followed;
4. turn to face the person, so the camera keeps them.

The blended result becomes speed and turn rate, goes through `follow.py`'s
speed-up and braking limits, and is sent to the robot as `$V`.

### 8. Safety
| Rule | Where | Status |
|---|---|---|
| Stop 0.3 s after the last command | Firmware | Exists |
| Bluetooth stop button | `tools/drive.py --estop` | Exists |
| Let go after 10 s without the person | `TargetLock` | Exists |
| Refuse forward speed when the ultrasonic reads under about 25 cm. It still works if the Jetson freezes, and it sees glass, which the LiDAR doesn't | Firmware | New |
| LiDAR stop zone, lower speed near obstacles | Jetson | New |
| Stop when scan, telemetry or camera data goes stale | Jetson | New |
| Time limit on searching. Identity check before following again | Jetson | New |

### 9. Stretch goals
- A keep-in-view RMP term that prefers routes keeping the person visible.
- Someone jumping over the robot: they're close, approaching fast, then leave
  through the top of the frame. Turn 180° and look, and the LiDAR sees their
  legs behind the robot.

## Models and policies at a glance

- **Learned models:**
  - YOLO26n (person boxes).
  - BoT-SORT's appearance features (taken from YOLO, so no second network).
  - OSNet x0.25 only as a candidate.
- **Hand-written models:**
  - BoT-SORT tracking and `TargetLock`.
  - The camera's pinhole geometry.
  - The LiDAR tilt and turn corrections.
  - The leg detector.
  - The firmware's tilt Kalman filter.
  - Wheel odometry.
  - The person's constant-velocity Kalman filter.
  - Frontier weighting.
  - The occupancy grid.
- **Policies:**
  - `FollowController` (today's app, the direct-following baseline).
  - The speed-up and braking limiter.
  - The goal selector.
  - Simple search.
  - Frontier search.
  - The four RMP terms.
  - A*.
  - The safety rules above.
  - Stretch: the keep-in-view term and the jump-over check.
- **Unchanged underneath:** the firmware's balance loop (upright PD, speed PI,
  turn loop). It plays the part ANYmal's locomotion controller plays for ETH.

## Build order

Each stage ends in a demo and a pass check.

| Stage | Work | Pass check |
|---|---|---|
| 0. LiDAR bring-up | Rigid mount, low on the lid, with the mast's blind wedge pointing backward. Reader, scan view on the page, angle flip, wedge mask. Log scans with telemetry while driving and braking, then add the tilt filter and turn correction. A simulated LD19 in MuJoCo: 450 rays at 10 Hz, tilting with the body. Re-run the balance push test with the LiDAR on | Wall distance right. About 4,500 points/s. No fake walls when braking hard |
| 1. Robot position | Odometry. Measure the camera's field of view and height. Calibrate the angle and offset between camera and LiDAR with a pole at a few spots | A 2 m square driven by command ends within 15 cm and 10° of the start |
| 2. The person in the world | Fusion, Kalman filter, appearance memory. Record real runs (frames, boxes, scans, telemetry). Compare colour matching with OSNet offline | Distance within 10 cm from 0.5 to 4 m. Two people cross: still on the right one 9/10. A bystander walks in first: no wrong-person follow 10/10 |
| 3. Simple search (baseline) | Drive to where they were last seen, face their direction of travel, look ±90° | Blind corner 1.5 m ahead: found again 8/10 within 10 s |
| 4. Obstacles | Grid, A*, RMPs, firmware ultrasonic stop | A chair in the way of a goal 3 m ahead: reached 10/10, never within 10 cm. Behind a pillar: keeps following without stopping |
| 5. Frontier search | Frontier weighting and viewpoint choice (method section 4) | Blind corner and a T-junction: found again more often, or sooner, than in stage 3 |
| 6. Stretch | Keep-in-view term, jump-over | Jump-over: found again behind the robot 4/5 |

**Testing:** perception is tested on recorded real runs, because the sim can't
test re-identification fairly. Navigation and search are tested in the sim
first. The sim has walls, the simulated LiDAR, and perfect detections with
dropouts and ID swaps injected. Then they go on the robot. The sim can show the
LiDAR's floor hits when the robot leans, because its rays hit the floor too.

## Evaluation

- **Conditions,** on identical trials:
  1. Direct following (today's app).
  2. Predictive following (the Kalman filter keeps predicting).
  3. Predictive following with obstacle-aware navigation.
  4. Plus simple search (stage 3).
  5. Plus frontier search (stage 5).
  6. Optional: plus the keep-in-view term.
- **Sim only, what the beacon is worth:** add a simulated beacon that gives a
  noisy direction to the person through walls, and compare it with condition 5.
- **Scenarios:** straight hallway, pillar, a pedestrian crossing in between,
  blind corner, T-junction, chair in the way, bystander.
- **Protocol:** 10 trials per scenario and condition, same course and start.
  The walker keeps under 0.5 m/s on a marked, paced course (unless the motors
  turn out to allow more).
- **Metrics:**
  - success (still on the right person at the end);
  - identity switches;
  - how often and how fast they're found again;
  - following-distance error;
  - closest approach to obstacles;
  - loop latency;
  - Jetson CPU/GPU load and fps.

## Outreach

- Write to both labs: RSL (the first author, Hutter) and ASL (Reijgwart,
  Siegwart).
- Claim an integration and ablation study on low-cost hardware: beacon-free
  following with search on a balancing robot. Don't claim new algorithms.
- Send a video, the ablation table, and the sim result on what the beacon is
  worth.

## Open issues and risks

- **Deadline:** not set yet. It decides whether stage 5 is in scope or becomes
  the stretch.
- **LiDAR mount:**
  - **Mast top:** a clear view all round, but about 70 g (LiDAR and mount)
    about 40 cm above the axle. That roughly lifts the payload's balance point
    from the estimated 18 cm to 21-22 cm.
  - **The sim's margin:** about 22 cm (18 cm on a low battery; see
    `docs/2026-12-01-balance-sim-to-real.md`).
  - **On the lid:** about 19 cm.
  - **Either way:** these numbers are rough, so check on the robot with the
    push test. Mount it rigidly, because the payload rocking on its mount was
    part of the earlier shake. Keep it off the camera's tilt pivot.
- **The LD19's size:** vendors disagree (54 × 46 mm or 38.6 × 38.9 mm). Measure
  the unit, and look for an existing mount before modelling one.
- **Speed cap:** check whether the motors can go faster than the firmware's
  0.5 m/s.
- **Compute:** YOLO takes about 40 ms a frame before TensorRT.
- **Odometry drift:** fine for one corner, not a building. Scan matching is the
  fix if needed.
- **Surfaces:** glass and very dark surfaces return poorly to the LiDAR. The
  ultrasonic covers only straight ahead.
- **Camera calibration:** field of view and height are still unmeasured.
- **Power and cables:** how the Jetson (up to about 25 W) is powered on the
  robot is still open. Cables need strain relief: a cable yank spoiled a step
  test.
- **RPF-Search's details:** read its full method (the weighting equations and
  the appendix) before stage 5.
