# OSNet as TargetLock's look

## Why

On 2026-12-11, with several people in view, the robot took other people and
sometimes objects for the person it was following. TargetLock tells people
apart by a colour histogram of each box's middle (`look()`), and colour is weak:
in the realistic sim a woman in different clothes scored 0.96 like the man.
OSNet is a small network trained to tell people apart across cameras. Tom chose
to build it in now rather than measure it first, and to collect the evidence
from ordinary robot tests instead.

## Goals

1. **OSNet look.** Each box's look is an OSNet embedding, and likeness is the
   cosine between embeddings. TargetLock's rules stay as they are: split leg
   boxes, feet, where a box first turns up, swaps, and the position check.
2. **A switch.** `--look osnet|colour` on `follow_person.py` and
   `sim/run_app.py`. Colour stays available. OSNet becomes the default once it
   passes the sim check below.
3. **Gallery hygiene.** This already exists, so there's nothing to build:
   with the stack, `person.freeze_looks()` stops new looks while someone else
   overlaps the person.
4. **Record the app's own runs.** With `follow_person.py --record`, each
   follow session (from Follow on to Follow off) is saved to
   `runs/follow_<date>_<time>/` in `run_files.py`'s format: every picture,
   every box, the telemetry, and the box the app chose (`lock.csv`). Recording
   only while following keeps the always-on service from filling the disk. `jetson/run_video.py`
   draws a run as a video, with every box in grey and the chosen one in green,
   so a slip can be seen. `label_run.py` and `reid_compare.py` work on these
   runs as they are.
5. **Thresholds from data.** Cosine scores sit elsewhere than colour ones, so
   LOOK_NEAR, LOOK_FAR and LOOK_MARGIN are set per look. They are first set
   from the sim: `run_app.py --record` writes labels from the truth, and
   `reid_compare.py`'s matched acceptance picks them. They are later refit on
   labelled real runs.

## Non-goals

- Training or fine-tuning OSNet.
- Changing BoT-SORT or its ReID.
- Joint appearance and position matching. That's the next step after this.
- TensorRT for OSNet.

## Anti-goals

These would count as failure even if OSNet works:
- the app drops below 8 fps on the Jetson (9.5 fps today);
- the person is lost more often up close, where only their legs or a cropped
  body show. OSNet was trained on whole people seen from security-camera
  height.

## Constraints

- **Model:** OSNet-AIN x1.0 trained on MSMT17 (torchreid model zoo). On the
  zoo's cross-camera test (trained on MSMT17, tested on Market1501) it gets
  Rank-1 70.1%, against 59.9% for x0.25 and 66.6% for x1.0. 2.2 M parameters,
  0.98 GFLOPs per 256×128 crop. Its row in the zoo uses cosine distance.
- **No pip package.** PyPI's `torchreid` is a third party's repackaging, not
  the authors'. The one model file `osnet_ain.py` (MIT) is copied from
  `KaiyangZhou/deep-person-reid` into `jetson/`, with its licence header.
  Preprocessing (resize to 256×128, ImageNet mean and std) is written here.
  Nothing new is installed. torch is already in both venvs.
- **Weights:** `osnet_ain_x1_0_msmt17.pth`, kept in `models/` (Mac) and
  `~/carlab/models` (Jetson), not in git. Loaded with
  `torch.load(weights_only=True)`.
  - Size: 17,293,009 bytes, downloaded 2026-12-11. That's more than the
    2.2 M parameters alone (about 9 MB), so the checkpoint holds more than
    the weights.
  - SHA-256:
    `8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f`.
- **Speed:** about 5 crops a frame is about 5 GFLOPs, a few ms on the Orin's
  GPU. To be timed on the Jetson.
- **Disk:** JPEG frames at about 10 fps come to roughly 60 MB a minute. The
  Jetson has 93 GB free.
- **Ty's service** runs its own copy of the app (`carlab-web`). The changed
  files are copied in as on 2026-12-11, and `follow_person.py` gets a patch
  to keep his password code.

## Approaches

| Approach | Trade-off | Verdict |
|---|---|---|
| OSNet as TargetLock's look, rules unchanged | The smallest change. The rules already handle legs, feet and position | **Picked** |
| OSNet inside BoT-SORT (BoxMOT's tracker) | A new tracker dependency. BoT-SORT only compares looks for a box already overlapping its prediction, so it still wouldn't find anyone again | Rejected |
| Colour and OSNet scores combined | Two sets of thresholds to tune, and colour adds little once OSNet works | Rejected for now. Colour stays a switch away |
| Measure first, on dedicated recorded clips | Slower: about an hour of recording and labelling before any change | Tom chose to build now and record during normal tests |

## Design

- **`jetson/appearance.py`:**
  - `Colour`: today's `look()`, Bhattacharyya likeness, today's thresholds.
  - `OSNet`: batched crops to embeddings (L2-normalised), cosine likeness, its
    own thresholds. Crops under 8 px a side get no look, as today.

  Both have `looks(image, boxes)`, `similarity(a, b)` and
  `near, far, margin`.
- **`TargetLock(appearance=Colour())`:** it uses `appearance.similarity` and
  its thresholds instead of the module's globals.
- **`follow_person.py`:**
  - `--look` builds the appearance and computes every box's look in one batch
    a frame.
  - `--record` opens a `RunWriter`/`FrameSaver` when Follow turns on and
    closes it when Follow turns off. It writes the chosen box to `lock.csv`.
- **`sim/run_app.py`:**
  - `--look` as above.
  - `--record` writes a run folder with `labels.csv` from the truth
    (`box_on_person`).
- **`reid_compare.py`:** uses `appearance.OSNet` and drops its torchreid
  import.

## Pass checks

1. **Tests:** all tests pass (`bash tools/run_tests.sh`), with new tests for:
   - the appearance objects;
   - TargetLock with a stub appearance;
   - recording.
2. **Sim:** realistic sim, 5 scenes × 3 seeds, with `--look osnet`. Every run
   succeeds, and switch time in crossing and lookalike is no worse than colour
   (today: crossing s2 0.8 s, lookalike s1 0.2 s, lookalike s2 0.1 s).
3. **Speed:** on the Jetson, the app with OSNet stays at or above 8 fps.
4. **Robot:** Tom's multi-person tests with `--record`. Each slip can be seen
   in `run_video.py`'s video.

## Left to the builder

- Batch size and whether to run OSNet in fp16.
- JPEG quality for recorded frames (`record_run.py` uses its own default).
- How to show the look in use on the follow page (a line in the status text
  is enough).
