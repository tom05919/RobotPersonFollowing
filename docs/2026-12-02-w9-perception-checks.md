# W9 perception checks: what to run on the Jetson and the robot

Workstream W9 of the beacon-free following plan
(`docs/superpowers/specs/2026-12-02-beacon-free-following-and-search-plan.md`):
record real runs, measure YOLO with TensorRT, compare `TargetLock`'s colour
matching with OSNet, and measure the camera for `jetson/geometry.py`. Since
2026-12-11 OSNet means OSNet-AIN x1.0 (`jetson/appearance.py`), not x0.25.
The scripts are written and tested off the robot; everything below needs
the Jetson, the camera, the robot or people. About 2 hours in all, with
one helper for the recordings.

| Part | Needs | Time | Send back |
|---|---|---|---|
| 1. Setup | Jetson online | 10 min | nothing |
| 2. TensorRT | Jetson + camera | 20 min | `models/export_*.json`, `logs/bench_*.json` |
| 3. Camera field of view and height | robot, camera, wall, tape measure | 15 min | the two HFOV numbers, the height |
| 4. Recordings | robot balancing, 2 people besides the driver | 45 min | nothing yet (runs stay on the Jetson) |
| 5. Labels | Mac | 5 min a clip | nothing |
| 6. Colour vs OSNet | Jetson (or Mac) | 10 min | `reid_*.md`, `reid_*.json` |

## 1. Setup

On the Mac: `bash jetson/sync.sh`. On the Jetson:

```
~/carlab/.venv/bin/pip install lap scipy
```

- **Don't `pip install torchreid`.** PyPI's `torchreid` is a third party's
  repackaging, not the authors' package.
- **The OSNet model file is already in the repo:** `jetson/osnet_ain.py`,
  copied from the authors' repo. It needs only torch.
- **The weights** (`osnet_ain_x1_0_msmt17.pth`) go in `~/carlab/models/`.
  `docs/superpowers/specs/2026-12-11-osnet-look-design.md` says where they
  come from, with their SHA-256.

## 2. TensorRT (Jetson only, robot not needed)

```
sudo nvpmodel -q                       # note the power mode; the bench records it too
cd ~/carlab/jetson
../.venv/bin/python bench_yolo.py export          # builds ~/carlab/models/yolo26n.engine
../.venv/bin/python bench_yolo.py bench           # camera frames, .pt vs .engine
```

- **If the export fails:** that's the "ruled out" result. Send
  `~/carlab/models/export_*.json` (it holds the error and the versions). Then
  try `bench_yolo.py export --onnx-only` to see whether ONNX works, which
  narrows it to TensorRT.
- **Pass:** the engine's inference is faster than the `.pt`'s, and its boxes
  match: "Boxes vs first" should show nearly all boxes matched with IoU above
  0.9.
- **The ReID catch.** The app's tracker config (`botsort_reid.yaml`, ReID
  "auto") reads features from inside the PyTorch model. With a `.engine`,
  Ultralytics silently loads `yolo26n-cls.pt` as a second network for every
  box (it downloads it on first use, so the Jetson needs internet then).
  On a laptop CPU this halved track() speed for an ONNX model (31 → 14 fps),
  while plain `botsort.yaml` (no ReID) kept 26 fps. The bench times both
  configs and names the ReID each model got. If the engine only wins without
  ReID, that's a decision for the app (W12): engine plus `botsort.yaml`,
  leaving identity to `TargetLock`.

Once part 4 has a run, time on recorded frames as well (repeatable between
sessions): `bench_yolo.py bench --run ~/carlab/runs/crossing_01`.

## 3. Camera field of view and height

Robot balancing on its own, square to a wall, the lens D (about 1.5 m) from
the wall. On the Jetson: `python3 jetson/camera_check.py snap` saves a
picture with a centre cross and a pixel scale along the top.

1. **Wall edges.** Tape a mark where each side of the picture meets the wall
   (move a pen until it just shows at the edge). W = the marks' distance.
   `camera_check.py hfov-wall --width W --distance D`.
2. **Two marks.** Two marks S (about 0.8 m) apart on the wall, either side of
   the centre. Snap, read their pixel columns off the picture.
   `camera_check.py hfov-marks --columns X1 X2 --separation S --distance D`.
   This one goes into `geometry.HFOV_DEG` and `--hfov`; the wall-edge one is
   wider because of the lens's barrel distortion.
3. **Height.** Floor to the middle of the lens, robot balancing. Goes into
   `geometry.CAM_HEIGHT_M` and `--cam-height`.

## 4. Recordings

The robot balances (KEY1) with the USB cable to the Jetson; someone drives
it over Bluetooth from the Mac (`python3 tools/drive.py`) or it holds still.
`record_run.py` never drives. It records the camera, the follow app's own
YOLO and BoT-SORT boxes, and the robot's telemetry. One clip at a time, 20 to
30 s each:

```
cd ~/carlab/jetson
../.venv/bin/python record_run.py crossing_01 --seconds 30 --note "A blue top, B black; cross at 2 m"
```

| Clip names | How many | What happens | Plan's pass check it feeds |
|---|---|---|---|
| `crossing_NN` | 6 | The target (A) walks across; B crosses between A and the robot. Half of them with A and B in similar clothes (both in jeans, say) | Two people cross: still on the right one 9/10 |
| `bystander_NN` | 5 | B is in view first, then A walks in and is the one to follow; B stays in view | A bystander walks in first: no wrong-person follow 10/10 |
| `outview_NN` | 3 | A walks out of the picture for 3 to 5 s and comes back; B in view the whole time | Re-finding after a gap |
| `close_NN` | 3 | A comes within 0.5 m so only legs show, then backs off | Split leg boxes |
| `drive_NN` | 2 | Robot driven after A over Bluetooth, B wandering | Camera moving and leaning |

Start each clip with A in plain view, whole, for a second or two: that's
where the label "click" goes. Write who wore what in `--note`.

## 5. Labels (Mac)

```
rsync -a jetson:carlab/runs/ runs/
python3 jetson/label_run.py runs/crossing_01
```

Every 10th frame comes up with the boxes: click A (their middle), `n` if A
isn't in view, space for "same as last", `b` back, `q` save and quit. About
60 clicks for a 30 s clip. Copy the labelled runs back for part 6 on the
Jetson: `rsync -a runs/ jetson:carlab/runs/`.

## 6. Colour vs OSNet

On the Jetson, so the OSNet time is the real one:

```
cd ~/carlab/jetson
../.venv/bin/python reid_compare.py ~/carlab/runs/* --device cuda --out ~/carlab/logs/reid_1
```

It prints one row per clip and method:

- **colour:** today's `TargetLock`.
- **osnet:** `TargetLock`'s same rules, with OSNet looks.
- **tracker:** BoT-SORT's number alone.

The columns: right person while in view, wrong-person frames, lost frames,
switches, how often the target ranks first against the clicked look, and
milliseconds per frame. OSNet's thresholds are matched to colour's
acceptance on the same clips. The table prints them: fix them with
`--osnet-thresholds` for any later clips.

**OSNet goes in only if it wins:** fewer wrong-person frames and switches on
the crossing and bystander clips, at a cost per frame the loop can afford
(see part 2's fps).
