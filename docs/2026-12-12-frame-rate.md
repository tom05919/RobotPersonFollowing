# Why the follow loop ran at 6 Hz, and what brings it back up (2026-12-12)

On 2026-12-11 the follow loop ran at 6.5 Hz while driving (9.5 Hz standing
still). This note records where each frame's 155 ms went, what causes it, what
was changed on the branch `w16-frame-rate`, and what is still to do.

Every number is measured on the Jetson, in 25 W mode, with the follow service
running beside the test, unless it says otherwise. **The new code has not run
in the follow app on the robot yet.** Its parts were timed on recorded frames
and scans, alone and together (`exp/overlap.py`). The "Expected on the robot"
table adds the rest of the loop to that; it is not a measurement of the app.
The "Drive test" section says how to check it.

## Short version

- The loop did everything in one Python thread on one CPU core, and that
  core, not the GPU, was the limit. The core sat at 99 %; the GPU at 31 %
  (`bench_llm_20261212_124908.json`, phase "alone").
- YOLO's "inference" took 33 ms at any picture size, in fp16 as in fp32. That
  is PyTorch starting each layer's GPU work from Python. Replayed as one CUDA
  graph in fp16 it takes 6 ms with the same boxes.
- BoT-SORT's camera-motion step (GMC) took 22-30 ms a frame on the CPU,
  after YOLO. It can't be turned off or made cheaper without losing the
  person (see the replays). It now runs in a second thread while YOLO works.
- While driving, the LiDAR scan (17 ms a frame) and the A* plan (35 ms, every
  0.3 s) ran in the same loop. Both were mostly avoidable Python and NumPy
  work: now 14 ms and 17 ms. The scan now also runs in its own thread, beside
  YOLO and OSNet.
- The page's JPEG (10 ms a frame) moved to its own thread.
- The six cores were never the limit; the app only used one. But spreading
  the work over threads made the Jetson's governor drop the CPU clock from
  1.34 to 0.73 GHz, which ate most of the gain. The app now asks the kernel
  to keep the clock up for its own threads. It needs no sudo.
- The Jetson is in 25 W mode: the CPU runs at 1.34 GHz of 1.73. `MAXN_SUPER`
  needs sudo (Tom).

Track, looks and one scan a frame, on recorded frames: 77 ms before the
threads, 50 ms with them (13 to 20 Hz). Expected in the app while driving:
6.5 Hz to about 15 Hz.

## Data

| What | Where | Notes |
|---|---|---|
| The timed log of 2026-12-11 | `~/carlab-web/logs/follow_20261211_223955.csv` on the Jetson | 483,923 frames; 642 of them driving (follow on, motors on, a command sent) |
| Recorded follow sessions | `~/carlab-web/runs/follow_20261211_*` | Pictures, every box, the chosen box (`lock.csv`). No hand labels |
| The LLM bench of 2026-12-12 | `~/carlab-llm/logs/bench_llm_20261212_124908.json` | The other session's. Reads the follow log while the model talks |
| This note's timings | `~/carlab-fps/logs/` on the Jetson | `bench_yolo.py` tables and the tracker replays (`quality*.out`) |
| The experiment scripts | `~/carlab-fps/exp/` on the Jetson | Not in the repo. `tracker_quality.py` replays sessions through tracker variants; `overlap.py` times the loop's steps with and without threads |

`~/carlab-fps` is a scratch copy of this branch on the Jetson. It is not the
service's folder.

Run one heavy job at a time on the Jetson. On 2026-12-12 two replays beside
the follow service used up its memory: the service stalled from 14:05 and
the Jetson was restarted at 14:29.

## Where the 155 ms went

From the log's `ms_*` columns, medians. The timers cover the whole period:
the untimed part's median is 0.2 ms.

| Step | Standing still (follow off) | Driving | What it is |
|---|---|---|---|
| `ms_track` | 68.5 | 77.5 | `model.track`: YOLO26n, then BoT-SORT |
| `ms_looks` | 22.1 | 16.6 | OSNet looks of every box (fewer people in view while driving) |
| `ms_scan` | 0 | 17.0 | The newest LiDAR scan: clean-up, legs, map, distance field |
| `ms_lock` | 0 | 0.9 (p90 9.3) | TargetLock |
| `ms_stack` | 0.7 | 4.8 (p90 45.5) | Goal, A* plan every 0.3 s, RMPs, safety gate |
| `ms_after` | 13.6 | 16.1 | Recording, drawing, the page's JPEG, the top-down view |
| Period | 105 (9.5 Hz) | 155 (6.45 Hz) | |
| `age_ms` | 131 | 140 | Age of the picture when its boxes came out |

So the other sessions' "9 Hz standing still" is right, and it does not hold
while driving. Driving adds the scan and the plan, and `ms_track` grows by
9 ms because the LiDAR and telemetry threads share the one busy core's
interpreter.

Inside `ms_track`, from `bench_yolo.py` on 200 recorded driving frames
(`logs/bench1.out`) and `exp/predict_variants.py`:

| Part | ms | How measured |
|---|---|---|
| Resize and copy to the GPU | 1.8 | Ultralytics' own `speed["preprocess"]` |
| YOLO forward | 33.4 | `speed["inference"]`; 33.4-34.9 at 640, 512, 480, 416, 320 px and in fp16 |
| NMS | 6.0 | `speed["postprocess"]` |
| BoT-SORT's GMC | about 30 | `track` with GMC 84 ms a frame, without 54 ms |
| BoT-SORT's ReID (detector features) | about 6 | with 84 ms, without 78 ms |

## Causes

### 1. YOLO's 33 ms is CPU time, not GPU time

A smaller picture or fp16 changes the GPU's work, and the time did not move.
What stays the same is the number of layers PyTorch launches from Python,
one by one, on a 1.34 GHz core. Ultralytics' own figure for this board in
`MAXN_SUPER` is 23 ms.

A CUDA graph records those launches once and replays them in one call:

| YOLO26n forward, 384x640 | ms |
|---|---|
| As Ultralytics runs it, fp32 | 32.5 |
| As Ultralytics runs it, fp16 | 33.9 |
| One CUDA graph, fp32 | 10.8 |
| One CUDA graph, fp16 | 6.4 |

Boxes through the fp16 graph against the ordinary pass: 12 of 12 matched,
mean IoU 0.998 (`test_cuda_graph.py`, on the Jetson). OSNet already ran this
way (`appearance.py`), which is why its 22 ms did not show the same problem.

Smaller pictures also dropped boxes (480 px matched 380 of 610), so the
picture stays at 640.

### 2. BoT-SORT's camera-motion step

GMC finds up to 400 corners on a half-size picture and follows them with
optical flow, on the CPU, every frame, after YOLO has finished. Two ways to
make it cheaper were tried on recorded sessions and dropped (the replays
below):
- without GMC the tracker's numbers change whenever the camera moves, and
  the person was lost in most frames;
- on a quarter-size picture with 150 corners it took about 9 ms, but on a
  session where the robot swings fast it lost the person for good (held in
  14 of 96 frames, against 90 with GMC as it is).

GMC needs only the picture, not YOLO's boxes. So it is started in a second
thread as soon as the frame is in hand and runs while YOLO does
(`follow_person.EarlyGMC`). The tracker gets the same numbers as before, and
on three recorded sessions the same person was held in the same frames while
`track` fell from 49-52 ms to 33-34 ms (the replays below).

### 3. The stack's Python work, in the same loop

| Part | Before | After | What changed |
|---|---|---|---|
| `stack.on_scan` (one scan) | 16.5-17.3 ms | 13.7 ms | `grid.integrate` marked ray cells with `np.unique` over every cell of every ray (8 ms); now a mask (3 ms) |
| `astar.plan` (one plan) | 35.1-35.9 ms | 16.7 ms | The cost map built eight shifted, padded copies of the grid for every plan (27 ms); now one padded list and index steps |

Same routes: 914 random plans gave the same path, cost and number of
expanded cells before and after, 46 had no route both times
(`exp/astar_same.py`). Same map: 300 scans, largest difference 0.0
(`exp/grid_same.py`).

### 4. The page's picture

Drawing and JPEG-encoding the page's picture took about 10 ms of every
frame. It now runs in its own thread (`follow_person.PagePainter`). The page
gets the newest picture; if the thread is busy, the older one is dropped.

### 5. The serial readers waited out a timeout

`link.py` and `ld19.py` asked the port for 4096 bytes with a 50 ms timeout.
A telemetry row or a LiDAR packet is far smaller, so each read returned only
when the timeout ran out: rows reached the app 29 ms late (median; worst
39 ms, `test_link.py`). They now read what has arrived. This is not frame
rate; it is 29 ms less delay on the telemetry and the scans. **Tested with
the fake port only, not on the robot's ports.**

### 6. The power mode

`nvpmodel -q` says 25 W: CPU capped at 1.34 GHz of 1.73, GPU at 918 MHz of
1020. `MAXN_SUPER` would give the busy core 1.29 times the speed.
It needs sudo: `sudo nvpmodel -m 2` (Tom). Check the battery and the heat
first: the bench saw 7 W idle and 15.6 W with the LLM talking at 25 W.

### 7. One thread on one core, and a clock that drops

Why the app used one core of six, checked on the running service
(`top -H`, `taskset -p`, `/sys/devices/system/cpu`):

| Check | Found |
|---|---|
| Cores online and allowed | All 6 (`0-5`, affinity mask `3f`). Nothing pins the app |
| The app's 17 threads | Main loop 82 % of a core, camera reader 14 %, the other 15 near 0 % |
| NumPy's and PyTorch's worker threads | 10 of them, 0.06 s of CPU each in 3 hours. The arrays are too small for them to be used |
| Clock | Two groups of cores (0-3 and 4-5), each with its own clock, 0.73 to 1.34 GHz. The governor, `schedutil`, sets each by how busy its cores look |

So no setting holds the app to one core. The loop was written as one Python
thread, and Python runs one thread's Python code at a time (the GIL). A
second thread helps where the work is inside OpenCV, PyTorch or NumPy, which
let go of the GIL, or where the main thread waits for the GPU. GMC (OpenCV),
the scan (NumPy and Python) and the page's JPEG (OpenCV) fit that.

The power saving is in the clock, not the cores. Track, looks and one scan
a frame on 100 recorded frames (`exp/overlap.py`, medians of 140-300 frames
a row, several runs):

| The loop | Governor alone | Clock held up |
|---|---|---|
| All in one thread | 77 ms (13.0 Hz) | 76 ms (13.2 Hz) |
| GMC beside YOLO | 72-81 ms (12.4-13.9 Hz) | 58-59 ms (17 Hz) |
| GMC beside YOLO, the scan beside both | 58-67 ms (15-17 Hz) | 50 ms (20 Hz) |

With the governor alone, the threads gained little: once the work is spread
out, no core looks busy, and the governor ran a group of cores at 0.73 to
1.0 GHz (read from `scaling_cur_freq` during the runs). GMC then took longer
than the YOLO it was meant to hide behind.

"Clock held up" is a utilization clamp: the app tells the kernel to count
its threads as fully busy whenever they run (`sched_setattr`,
`sched_util_min` 1024; `cpu_clock.py`). It needs no root, and cores with
nothing to run still idle. Two busy helper processes, one in each group of
cores, gave the same times (59 and 50.5 ms), so the clock is the whole
effect.

Board input power during those runs, with the follow service beside them:
8.8 W all in one thread, 9.4 W with the threads and the governor alone,
9.9 W with the threads and the clock held up. Part of the rise is 1.5 times
as many frames a second.

The scan in its own thread means a turn that arrives while the people are
being found waits for the next frame: at most 0.06 s older. The safety gate
allows a scan 0.35 s old.

### Checked and not a cause

- Picture size and fp16 on their own (cause 1).
- `cudnn.benchmark` and channels-last memory: no gain for YOLO's graph
  (6.5 to 6.3 ms), a loss for OSNet's (16.0 to 19.2 ms for 4 boxes).
- The camera: 1280x720 MJPEG at 30 fps with a fixed 6 ms exposure. The loop
  takes the newest frame and never waits for one.
- TensorRT: not installed, and `pip` may not have a build for this GPU. With
  the graph at 6 ms it could save about 3 ms at most. Not tried.
- The PyTorch wheel warns it was not built for this GPU (capability 8.7). It
  runs; whether an NVIDIA build would be faster is not known.

## Changed on `w16-frame-rate`

| Change | File | Effect | How it was checked |
|---|---|---|---|
| YOLO as one fp16 CUDA graph (`--no-graph` turns it off) | `cuda_graph.py` (new), `follow_person.prepare_yolo` | YOLO forward 33 to 6 ms | Same boxes on the Jetson; the tracker's ReID features still follow the frame (`test_cuda_graph.py`); replays below |
| GMC started beside YOLO, in its own thread | `follow_person.EarlyGMC` | `track` 49-52 to 33-34 ms | Same warps as Ultralytics alone (`test_follow_person.py`); same lock in the replays below |
| The LiDAR scan in its own thread, beside YOLO and OSNet | `Follower.start_scan` | 12-14 ms a scan out of the loop | `test_follow_person.py`: the step waits for it, a click or a cleared map can't land half-way, its error ends the loop as before |
| CPU clock held up for the app's threads | `cpu_clock.py` (new) | Without it the two threads above gain 10-19 ms together, with it 26 ms | `test_cpu_clock.py`, on the Jetson's kernel too; cause 7 |
| The scan is read from the LD19's thread once | `Follower._take_scan` | A cable pulled between two reads ended the loop | `test_follow_person.py` |
| Page picture in its own thread | `follow_person.PagePainter` | About 10 ms off `ms_after` | `test_follow_person.py` |
| Ray cells by mask | `grid.py` | 3 ms off each scan | Same map on 300 scans |
| One padded cost list | `astar.py` | 18 ms off each plan | Same routes on 960 plans |
| Readers take what has arrived | `link.py`, `ld19.py` | Rows 29 ms sooner | `test_link.py` (fake port) |
| `yolo26n.pt+graph` in the timing table | `bench_yolo.py` | | |

`tools/run_tests.sh`: all pass (sim 47, jetson 436, tools 2 tests). On the Jetson:
`test_cuda_graph.py`, `test_cpu_clock.py`, `test_follow_person.py` and
`test_appearance.py` pass.

### The replays

Three recorded follow sessions were run again through the tracker, OSNet and
TargetLock (`exp/tracker_quality.py`), the lock started on the box the robot
chose that day. There are no hand labels: "agree" counts the frames where
the replay holds the same box as the robot did, "lost" those where the robot
had a box and the replay has none. Two limits: the robot's own choice was
not always right (in `202749` it followed the wrong person for 70 frames),
and a replay can't show what the robot would have done next.

| Session | Frames with a box | As it was | Graph | Graph, early GMC | Graph, cheaper GMC |
|---|---|---|---|---|---|
| `211603_2052` (fast swings) | 96 | 90 agree, 0 lost, 75 ms | 89, 1, 49-54 ms | 89, 1, 34 ms | 14, 76 |
| `212017_3671` | 171 | 156, 9, 76 ms | 158, 7, 52-54 ms | 158, 7, 33 ms | 159, 6 |
| `202749_4386` (two people) | 198 | 179, 13, 76 ms | 177, 15, 49-53 ms | 177, 15, 34 ms | 185, 6 |

The ms are `track`'s mean. "As it was" and "cheaper GMC" are from
`quality5.out`, the graph and early GMC from `quality6.out`; the Jetson was
restarted between them.

- The graph changes one or two frames in a session: the boxes differ in the
  last digits (fp16).
- Early GMC changes nothing: the same counts in every column, every session.
- The cheaper GMC (quarter-size picture, 150 corners) lost the person for
  good in the session with fast swings. Dropped.
- Without GMC (an earlier replay, `quality2.out`): 295 agree and 318 lost of
  614, against 450 and 164 as it was. Dropped.
- Without the tracker's ReID (`--tracker botsort.yaml`), on top of the graph
  and early GMC: 424 agree in all, the same as with it; 20 lost against 23;
  but the wrong person in 3 frames of the two-people session, where ReID had
  none. `track` 29 ms against 34 in two sessions. Not worth the 5 ms: the
  default keeps ReID.

## Expected on the robot

Mean ms a frame while driving, 25 W. "Before" is the log. "After" is not a
measurement of the app: track, looks and scan are from `exp/overlap.py` on
recorded frames with the clock held up, the rest from the parts above.

| Step | Before | After | Where the "after" comes from |
|---|---|---|---|
| `ms_track` | 79 | about 32 | `exp/overlap.py` 32-34 ms; the replays 33-34 ms |
| `ms_looks` | 19 | about 17 | Not changed. 16 ms in `exp/overlap.py` |
| `ms_scan` | 17 | about 0 | Now the wait for the scan's thread. It was done in time in every frame of `exp/overlap.py` |
| `ms_lock` | 2 | 2 | Not changed |
| `ms_stack` | 23 | about 8 | A plan was in 49 % of frames and added 42 ms. It is now 0.47 of that and falls in about 22 % of frames |
| `ms_after` | 17 | 7 | The page's 10 ms left the loop |
| Period | 159 (6.3 Hz) | about 66 (15 Hz) | |
| Picture to command | about 200 | about 120 | `age_ms` plus looks, scan, lock and stack |

Take 15 Hz as the middle of 13 to 17. The test ran beside the follow
service, which held a core and a third of the GPU; on the robot the app is
alone, but it also has its camera, telemetry and LiDAR threads.

In `MAXN_SUPER` the CPU parts shrink by about 1.29 and the GPU parts by 1.11:
about 54 ms (18 Hz). A guess from the clock ratios, not measured.

Standing still with Follow off, expect about 17 Hz (period 105 ms to about
58: track 68 to 30, the page's 10 ms gone).

## Not fixed

### 1. The search stops the loop for 0.3-0.5 s, once a second

Fixed 2026-12-13, after the robot showed it again (0.37 s a second while
searching): the walk search now runs a slice a frame and the distance fields
are capped. See `docs/2026-12-13-afternoon-run.md`.

Five of the 642 driving frames took longer than 300 ms (worst 560 ms). The
firmware stops the robot 0.3 s after the last `$V`, so each of those is a
stop. They are all in search. `search.score` runs every `REPLAN_S` (1 s) and
calls, measured alone on the Jetson:

| Call | ms |
|---|---|
| `astar.travel_distance` (a Dijkstra in Python over the 200x200 grid) | 228 |
| `grid.distance_field()` over the whole grid, uncapped, called twice | 32 each |

This branch's planner change does not touch them. Ways to fix it, best
first:
- do both in compiled code: `cv2.distanceTransform` for the two distance
  fields and `scipy.sparse.csgraph.dijkstra` for the walk. Both libraries are
  already installed with Ultralytics. Expect about 30 ms in place of 290;
- or score in a thread and let the loop use the last score;
- a padded-list rewrite like `astar.py`'s would only halve it.

### 2. OSNet is now the largest single step

19 ms a frame, about 4 ms a box, and it is real GPU work (the graph is
already there). Ideas, none tried: looks every other frame (Tom's note), or
looks only for the boxes TargetLock has no evidence for yet.

### 3. The power mode

25 W. `sudo nvpmodel -m 2` for `MAXN_SUPER` (Tom).

The governor could also be set to `performance` for the whole board (sudo):
`echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor`.
The app no longer needs it for itself (cause 7). It would help the LLM's
CPU threads, which the app's clamp does not cover. It lasts until the next
restart.

### 4. The top-down recording is still on

The service still runs with `--record-world`. Its file
(`logs/topdown_20261211_223954.jsonl`) was 2.9 GB on 2026-12-12 and grows
by about 20 MB a minute. It costs about 2 ms a frame (snapshot 1.5 ms, JSON
0.7 ms). Take it out of the systemd override when the recording is no longer
needed (sudo, Tom).

### 5. The LLM beside it

The bench of 2026-12-12 (old code): with Qwen3 1.7B talking, `ms_track` went
from 70 to 88 ms and the loop from 9.3 to 7.8 Hz; the GPU from 31 % to
83-91 %. Not measured with the new loop. The model's cost was nearly all in
`ms_track`, which is now mostly waiting for GMC's thread, so it may weigh
less or more. The bench needs to be run again once this branch is on the
robot (drive test, step 7).

### 6. Numbers tuned per frame

These count camera frames, so at 15 Hz they act 2.3 times as fast as they
did at 6.5 Hz. The sim runs its camera at 11 fps. Watch them on the drive
test:
- BoT-SORT's `track_buffer` (30 frames a lost track is kept: 4.6 s at
  6.5 Hz, 2.0 s at 15 Hz). If the person's number changes more often after
  they were hidden, raise it in `botsort_reid.yaml` (70 keeps 4.6 s);
- `target_lock.EVIDENCE` (0.6 of a track number's evidence kept each frame);
- `person.BOX_SCALE_RATE` (0.1 a frame).

The replays can't show this: they run the recorded frames, at the recorded
rate.

### 7. What else could leave the loop

From a read of every thread and lock in the app. None of these is done.

| Work | ms | What it needs |
|---|---|---|
| The search's scoring (1 above) | 290, once a second | A copy of the grid, and the loop using the last score until the new one is ready. Changes behaviour slightly |
| The top-down snapshot, and its JSON with `--record-world` | about 2 a frame | A copy of the grid under the lock, then a newest-wins thread like `PagePainter`. A cleared map must go through the same thread |
| The A* plan | 17, every 0.3 s | The loop would follow the last cycle's route. The goal is only known after the tracker's step. Not worth it before the search is fixed |

The app's threads now: the loop, the camera reader, the telemetry reader,
the LD19 reader, the web server (one a request), the page's picture, GMC,
the scan, and the recorder's JPEG writer during a session. All but the loop
are waiting most of the time.

## Drive test

1. Put this branch's `jetson/` in the service's folder and restart the
   service. At start it must print
   `CPU clock: held up for this program's threads` and
   `YOLO: one CUDA graph, fp16; the tracker's camera-motion step runs beside it`.
   If the first says `left to the governor`, expect 12-13 Hz, not 15, and
   use the `performance` line in "Not fixed" 3.
2. Stand still in view for a minute with Follow off, then follow for a few
   minutes with turns, then:

       python3 jetson/loop_timing.py logs/follow_<newest>.csv

   Compare with the "Expected on the robot" table. `ms_track` near 32 says
   the graph and the early GMC work; `ms_scan` near 0 says the scan's thread
   keeps up. A count above 0 on the last line (frames later than 0.3 s)
   while driving is cause 1 of "Not fixed".
3. If the picture's boxes look wrong or the lock is lost more than before:
   restart with `--no-graph` and compare. That takes the graph out and keeps
   everything else. Then see "Not fixed" 6.
4. Unplug nothing new: the telemetry and LiDAR readers changed
   (`link.py`, `ld19.py`). If telemetry or scans stop, that change is the
   first suspect: `python3 jetson/ld19.py` and the page's telemetry row show it.
5. Watch the battery and the heat: the app draws about 1 W more than before.
6. Then `sudo nvpmodel -m 2` and step 2 again.
7. Run the LLM bench again (`bench_llm.py` on `w15-jetson-llm-bench`) to see
   what the model costs the new loop.
