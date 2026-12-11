# OSNet look: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** TargetLock tells people apart with OSNet-AIN embeddings instead of
colour histograms, behind a `--look` switch. The follow app records each
follow session so slips can be seen.

**Architecture:**
- **`jetson/appearance.py`** holds two looks with one interface: `Colour`
  (today's) and `OSNet`.
- **`TargetLock`** takes a look object for its likeness and thresholds. Its
  rules don't change.
- **`follow_person.py`** and **`sim/run_app.py`** pick the look with
  `--look`.
- **Recording:** `follow_person.py` saves each follow session in
  `run_files.py`'s format. `run_video.py` draws a session as a video.

**Tech stack:** Python 3.12, numpy, OpenCV, torch (already in both venvs),
stdlib unittest.

**Spec:** `docs/superpowers/specs/2026-12-11-osnet-look-design.md`

## Global Constraints

- **Nothing new is installed with pip.**
  - torch is already in the Jetson's `~/carlab/.venv` (2.14.1+cu130) and the
    Mac's `~/.venvs/carlab-sim` (2.15.0).
  - The Mac's base `python3` (used by `tools/run_tests.sh`) can't import
    torch. So `appearance.py` imports torch only inside `OSNet`, and the OSNet
    tests skip when torch or the weights are missing.
- **`jetson/osnet_ain.py` is copied unchanged** from
  `KaiyangZhou/deep-person-reid` at commit
  `f8cd150fdf77e8d9e1ed143b7f308c2c609ded50`. Its MIT notice goes on top.
- **The weights** are `models/osnet_ain_x1_0_msmt17.pth` (Mac) and
  `~/carlab/models/` (Jetson), not in git (`models/` is ignored). Load them
  only with `torch.load(..., weights_only=True)`.
- **Anti-goals:** the app stays at or above 8 fps on the Jetson (9.5 today),
  and it doesn't lose the person more often up close.
- **Git:** commits are local and carry no `Co-Authored-By` line. Nothing is
  pushed without Tom's OK.
- **Docs:** short sentences, units, and where each number came from. Add new
  tools to the README.

## Review Focus

1. **Boxes at or past the frame edge.** Up close, the person's box is about
   700 of 720 px tall and touches the frame. The crop is clipped to the frame
   and still gets a look. Covered by Task 1:
   `test_box_partly_outside_is_clipped`.
2. **Weights file missing** (a fresh Jetson, Ty's copy). The app exits at
   start, naming the path and how to get the file, instead of failing
   mid-run. Covered by Task 1: `test_missing_weights_says_how_to_get_them`.
3. **Follow switched on and off twice within one second.** These are
   separate run folders, not a `FileExistsError` crash. Covered by Task 4:
   `test_run_names_unique_within_a_second`.
4. **The app stopped while recording** (Ctrl-C, or a service restart). The run
   is closed, its frames flushed and `meta.json` gets its frame count.
   Covered by Task 4: `test_close_finishes_the_run`.
5. **A machine without CUDA** (the Mac sim, the tests). OSNet runs on the
   CPU. Covered by Task 1: `test_picks_cpu_without_cuda`.

---

### Task 1: The two looks (`appearance.py`) and the OSNet files

**Files:**
- Create: `jetson/osnet_ain.py` (downloaded), `jetson/appearance.py`,
  `jetson/test_appearance.py`
- Local only: `models/osnet_ain_x1_0_msmt17.pth`

**Interfaces:**
- Produces:
  - `appearance.DEFAULT_WEIGHTS: Path` (`<repo>/models/osnet_ain_x1_0_msmt17.pth`)
  - `class Colour`:
    - `name = "colour"`
    - `near, far, margin` (= `target_lock.LOOK_NEAR, LOOK_FAR, LOOK_MARGIN`)
    - `thresholds -> (near, far, margin)`
    - `looks(image, boxes) -> list[np.ndarray | None]`
    - `similarity(a, b) -> float | None` (staticmethod)
  - `class OSNet`:
    - `name = "osnet"`
    - `near, far, margin` (class attributes, `GUESS` until Task 7)
    - `MIN_SIDE_PX = 8`
    - `__init__(weights=DEFAULT_WEIGHTS, device=None, half=False)`
    - `thresholds`, `looks(image, boxes)`, and `similarity(a, b)` (cosine)
    - `pick_device() -> str` (staticmethod)
  - `make(name: str, **kwargs) -> Colour | OSNet`. Raises `ValueError` on
    an unknown name.

- [ ] **Step 1: Fetch the files (Tom approved both downloads on 2026-12-11)**

```bash
curl -fL -o jetson/osnet_ain.py https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/f8cd150fdf77e8d9e1ed143b7f308c2c609ded50/torchreid/models/osnet_ain.py
curl -fL -o "$TMPDIR/LICENSE" https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/f8cd150fdf77e8d9e1ed143b7f308c2c609ded50/LICENSE
mkdir -p models && curl -fL -o models/osnet_ain_x1_0_msmt17.pth "https://drive.usercontent.google.com/download?id=1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal&export=download&confirm=t"
file models/osnet_ain_x1_0_msmt17.pth && shasum -a 256 models/osnet_ain_x1_0_msmt17.pth
```

Expected:
- `osnet_ain.py` is 17,731 bytes.
- The `.pth` is a Zip archive or data of about 9 MB, not HTML. If it is
  HTML, Google Drive asked for a confirm: stop and report.

Then:
- Read `osnet_ain.py` in full before keeping it.
- Prepend the LICENSE's copyright and permission lines as a comment, plus
  `# Copied unchanged from KaiyangZhou/deep-person-reid @ f8cd150 (torchreid/models/osnet_ain.py).`
- Put the SHA-256 under the design doc's Constraints.

- [ ] **Step 2: Write the failing tests** (`jetson/test_appearance.py`)

```python
# Colour (always runs)
def test_colour_matches_target_lock(self):      # looks == target_lock.look, similarity == target_lock.similarity
    img = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    np.testing.assert_allclose(Colour().looks(img, [(100, 100, 300, 600)])[0], look(img, (100, 100, 300, 600)))
def test_colour_thresholds_are_todays(self):
    self.assertEqual(Colour().thresholds, (LOOK_NEAR, LOOK_FAR, LOOK_MARGIN))
def test_make(self):                             # make("colour") is a Colour; make("nope") raises ValueError

# OSNet: @skipUnless(torch imports and DEFAULT_WEIGHTS exists); device="cpu"
def test_embedding_is_unit_length_512(self):    # shape (512,), norm 1 +/- 1e-5
def test_same_crop_scores_one(self):            # similarity(a, a) == approx 1.0 (places=5)
def test_tiny_box_gets_no_look(self):           # looks(img, [(10,10,15,200), BIG]) -> [None, array]
def test_box_partly_outside_is_clipped(self):   # looks(img,[(-50,-20,200,800)])[0] ~= looks(img,[(0,0,200,720)])[0], atol 1e-4
def test_batch_matches_single(self):            # looks(img,[A,B]) ~= [looks(img,[A])[0], looks(img,[B])[0]], atol 1e-4
def test_no_boxes(self):                        # looks(img, []) == []
def test_missing_weights_says_how_to_get_them(self):  # OSNet(weights="/nope.pth") raises FileNotFoundError; "osnet_ain_x1_0" in str(e)
def test_picks_cpu_without_cuda(self):          # patch torch.cuda.is_available -> False: pick_device() == "cpu"
```

- [ ] **Step 3: Run them and see them fail**

```bash
~/.venvs/carlab-sim/bin/python -m unittest jetson/test_appearance.py
```

Expected: an `ImportError` (no `appearance` module).

- [ ] **Step 4: Implement `jetson/appearance.py`**

- **`Colour`** delegates to `target_lock.look` and `target_lock.similarity`.
- **`OSNet`:**
  - It imports torch only in `__init__`.
  - Each crop is clipped to the image, skipped when a side is under 8 px,
    converted BGR to RGB, and resized to 128 wide by 256 high (`cv2.INTER_LINEAR`).
  - Then it is scaled to 0..1 and normalised with ImageNet's mean
    (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225).
  - All crops of a frame go through the model in one batch, in `eval()`
    under `torch.no_grad()`. The output is L2-normalised to float32 numpy.
- **Loading the weights** (the one part the tests don't pin down):

```python
ckpt = torch.load(weights, map_location="cpu", weights_only=True)
state = {k.removeprefix("module."): v for k, v in ckpt.get("state_dict", ckpt).items()}
model = osnet_ain.osnet_ain_x1_0(num_classes=1, pretrained=False)
missing, unexpected = model.load_state_dict(
    {k: v for k, v in state.items() if not k.startswith("classifier.")}, strict=False)
bad = [k for k in missing if not k.startswith("classifier.")] + list(unexpected)
if bad:
    raise RuntimeError(f"{weights}: not OSNet-AIN x1.0 weights ({bad[:3]} ...)")
```

  - If `torch.load` raises `UnicodeDecodeError`, retry with
    `encoding="latin1"` (still `weights_only=True`).
  - If it refuses the file as unsafe, stop and report. Never pass
    `weights_only=False`.
- **A missing file** raises `FileNotFoundError` naming the path and "OSNet-AIN
  x1.0 (osnet_ain_x1_0, MSMT17) from the torchreid model zoo, see
  docs/superpowers/specs/2026-12-11-osnet-look-design.md".
- **The OSNet thresholds** start as `near, far, margin = 0.5, 0.7, 0.1`,
  marked `# GUESS: fitted in Task 7`.

- [ ] **Step 5: Run the tests in both Pythons**

```bash
~/.venvs/carlab-sim/bin/python -m unittest jetson/test_appearance.py
python3 -m unittest jetson/test_appearance.py
```

Expected:
- The sim venv runs all of them, OK.
- Base `python3` reports OK, with the OSNet class skipped.

- [ ] **Step 6: Commit:** `git add jetson/osnet_ain.py jetson/appearance.py jetson/test_appearance.py docs/superpowers/specs/2026-12-11-osnet-look-design.md && git commit -m "Appearance: colour and OSNet-AIN looks behind one interface"`

### Task 2: TargetLock takes a look

**Files:** Modify `jetson/target_lock.py` and `jetson/test_target_lock.py`.

**Interfaces:**
- Consumes: any object with `near, far, margin` and `similarity(a, b)`.
- Produces:
  - `TargetLock(appearance=None)`, with attributes `near, far, margin`.
  - `None` means today's module constants and `similarity`.

- [ ] **Step 1: Write the failing tests** (new class `TestAppearance`)

```python
class Stub:                     # looks are numbers; likeness 1 - |a - b|
    near, far, margin = 0.8, 0.9, 0.05
    similarity = staticmethod(lambda a, b: None if a is None or b is None else 1 - abs(a - b))

def test_default_uses_colour_thresholds(self):   # (lock.near, lock.far, lock.margin) == (LOOK_NEAR, LOOK_FAR, LOOK_MARGIN)
def test_stub_decides_near(self):                 # lock((1, WHOLE, 0.0)); 0.5 s later number 2 at WHOLE, look 0.15 -> update returns a box (0.85 >= near)
def test_stub_decides_far(self):                  # 3.0 s later (past NEAR_GAP_S) number 3 at (100,120,260,690):
                                                  #   look 0.15 -> None (0.85 < far); look 0.05 -> box (0.95 >= far)
def test_clear_keeps_the_appearance(self):        # lock.clear(); lock.far == 0.9
```

- [ ] **Step 2: Run and see them fail**

```bash
python3 -m unittest jetson/test_target_lock.py
```

Expected: a `TypeError` (unexpected argument `appearance`).

- [ ] **Step 3: Implement**
  - `__init__` stores `near/far/margin/_similarity` from the appearance or
    the module.
  - Every `LOOK_NEAR`, `LOOK_FAR` and `LOOK_MARGIN` inside methods becomes
    `self.near`, `self.far` or `self.margin`.
  - `likeness` uses `self._similarity`.
  - The module constants stay, because the tests and the docstring use them.

- [ ] **Step 4: Run all of `jetson/`.**

```bash
python3 -m unittest discover -s jetson -p 'test_*.py'
```

Expected: OK.

- [ ] **Step 5: Commit:** `"TargetLock: likeness and thresholds from the look it's given"`

### Task 3: The follow app picks its look (`--look`)

**Files:** Modify `jetson/follow_person.py` and `jetson/test_follow_person.py`.

**Interfaces:**
- Consumes: `appearance.make`, `appearance.Colour`, `TargetLock(appearance)`.
- Produces:
  - `Follower.appearance`: `args.appearance` if given, else `Colour()`.
  - `Follower.target = TargetLock(self.appearance)`.
  - `--look {colour,osnet}`, default `colour` (Task 7 flips it).

- [ ] **Step 1: Write the failing tests**

```python
def test_default_look_is_colour(self):      # TestFollower's app: isinstance(app.appearance, Colour)
def test_uses_the_look_given(self):         # args.appearance = Stub (Task 2's) -> app.target.far == 0.9
```

- [ ] **Step 2: Run and see them fail**

```bash
python3 -m unittest jetson/test_follow_person.py
```

Expected: an `AttributeError` on `appearance`.

- [ ] **Step 3: Implement**
  - **In `Follower.__init__`:** set `self.appearance` and pass it to
    `TargetLock`.
  - **In `main()`:**
    - add `--look`;
    - `args.appearance = make(args.look)`, catching `FileNotFoundError` as
      `SystemExit(str(e))`;
    - print `Look: <name>`.
  - **In the frame loop:** one batched call per frame.
    `boxes = track_boxes(result); looks = app.appearance.looks(frame, [b for _, b in boxes]); people = [(i, b, lk) for (i, b), lk in zip(boxes, looks)]`.
  - Drop the `look` import if it becomes unused.

- [ ] **Step 4: Run `jetson/`.**

```bash
python3 -m unittest discover -s jetson -p 'test_*.py'
```

Expected: OK.

- [ ] **Step 5: Commit:** `"follow_person: --look colour|osnet"`

### Task 4: Record each follow session (`--record`)

**Files:**
- Modify: `jetson/run_files.py`, `jetson/record_run.py`,
  `jetson/follow_person.py`, `jetson/test_perception_checks.py`,
  `jetson/test_follow_person.py`

**Interfaces:**
- **Moved:** `FrameSaver(run, quality)` and `SAVE_QUEUE` move from
  `record_run.py` to `run_files.py`. `record_run.py` imports them from there.
- **`run_files`:**
  - `LOCK_COLUMNS = ["frame", "x1", "y1", "x2", "y2"]`.
  - `RunWriter.lock(frame, box_or_None)` writes `lock.csv`, with empty
    fields when there is no box.
  - `Run.lock: dict[int, tuple | None]`, `{}` when `lock.csv` is missing.
- **`follow_person.SessionRecorder(runs_dir, meta, telemetry_columns, quality=85)`:**
  - `frame(frame_id, t, image, boxes, inference_ms, chosen_box, following)`:
    - opens a run at `runs_dir / f"follow_{time.strftime('%Y%m%d_%H%M%S')}_{frame_id}"`
      when `following` turns true;
    - writes while following;
    - closes when it turns false.
  - `telemetry(t, row)`: written only while a run is open.
  - `close()`: closes any open run. `meta.json` gets `frames` and
    `dropped_frames`.
  - `path`: the open run, or `None`.
- **`Follower.row_sink`** (default `None`): `_on_row` calls `row_sink(now, row)`
  when it is set.
- **`main()`** adds `--record` and `--runs` (default `HERE.parent / "runs"`),
  and boxes from `record_run.tracked_boxes(result)`.

- [ ] **Step 1: Write the failing tests**

```python
# test_perception_checks.py
def test_lock_round_trip(self):              # RunWriter.lock(1, (1,2,3,4)); .lock(2, None) -> Run(...).lock == {1: (1.0,2.0,3.0,4.0), 2: None}
def test_run_without_lock_csv(self):         # an old run -> Run.lock == {}
# test_follow_person.py, class TestSessionRecorder (tempdir, 48x64 images)
def test_records_only_while_following(self): # following F,T,T,F,T then close() -> 2 folders; the first has 2 rows in frames.csv and lock.csv
def test_run_names_unique_within_a_second(self):  # T,F,T in the same second -> 2 folders
def test_telemetry_only_while_open(self):    # telemetry before any run is dropped; during one -> 1 row in telemetry.csv
def test_close_finishes_the_run(self):       # T,T then close() -> meta.json frames == 2, both JPEGs exist
```

- [ ] **Step 2: Run and see them fail**

```bash
python3 -m unittest jetson/test_perception_checks.py jetson/test_follow_person.py
```

- [ ] **Step 3: Implement** to the interfaces above.
  - `main()` creates the recorder when `--record` is given, and sets
    `app.row_sink = rec.telemetry`.
  - Each frame it calls
    `rec.frame(frame_id, now, frame, tracked_boxes(result), result.speed["inference"], view["box"], follow)`.
  - `finally:` calls `rec.close()`.
  - `meta` holds:
    - look, model, tracker, controller, condition;
    - `frame_size`;
    - `platform_info()`;
    - `started`.

- [ ] **Step 4: Run all of `jetson/`.**

```bash
python3 -m unittest discover -s jetson -p 'test_*.py'
```

Expected: OK. `record_run.py --help` still works.

- [ ] **Step 5: Commit:** `"follow_person --record: save each follow session as a run"`

### Task 5: Draw a run as a video (`run_video.py`)

**Files:** Create `jetson/run_video.py`. Modify `jetson/test_perception_checks.py`.

**Interfaces:**
- Consumes: `run_files.Run` (`frames`, `boxes`, `lock`, `labels`,
  `read_frame`).
- Produces:
  - `render(run_dir, out_path=None, fps=None) -> int` (frames written).
  - The default `out_path` is `run_dir/"video.mp4"`.
  - The default `fps` is 1 / the median frame spacing.
  - CLI: `python3 jetson/run_video.py RUN [--out PATH]`.

Drawing:
- every box in grey, with its track number;
- `lock.csv`'s box in green, 3 px;
- a label point, if there is one, as a red dot;
- the frame number and t at the top left;
- codec `mp4v`.

- [ ] **Step 1: Write the failing test**

```python
def test_render_writes_every_frame(self):    # a 3-frame run (RunWriter + 48x64 JPEGs, lock rows):
                                              # render() == 3 and cv2.VideoCapture reads 3 frames from video.mp4
```

- [ ] **Step 2: Run the test and see it fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the test and see it pass.**
- [ ] **Step 5: Commit:** `"run_video.py: draw a recorded run with the chosen box"`

### Task 6: `reid_compare.py` uses the shared looks

**Files:**
- Modify: `jetson/reid_compare.py`, `jetson/test_perception_checks.py`,
  `docs/2026-12-02-w9-perception-checks.md` (part 1's install line and
  part 6)

**Interfaces:**
- Consumes: `appearance.Colour` and `appearance.OSNet`, `TargetLock(appearance)`.
- Produces:
  - `replay_lock(run, looks, method)` uses `TargetLock(method)`.
  - `look_rules` is deleted.
  - Matched thresholds are set as `method.near, method.far, method.margin`.
  - `--osnet-weights` defaults to `appearance.DEFAULT_WEIGHTS`.

- [ ] **Step 1: Replace `test_rules_restored_after_replay`** with
  `test_replay_leaves_module_constants_alone`: replay with a Stub (Task 2's
  shape) and assert `target_lock.LOOK_FAR` is unchanged.
- [ ] **Step 2: Run and see it fail.**
- [ ] **Step 3: Implement:**
  - delete reid_compare's own `Colour` and `OSNet` classes and the torchreid
    import;
  - update the docstring: OSNet-AIN x1.0, no torchreid;
  - update the W9 doc:
    - part 1 no longer runs `pip install torchreid`;
    - the weights line points to the design doc.
- [ ] **Step 4: Run `jetson/`.**

```bash
python3 -m unittest discover -s jetson -p 'test_*.py'
```

Expected: OK.

- [ ] **Step 5: Commit:** `"reid_compare: use appearance.py's looks"`

### Task 7: Sim, thresholds and the sim check

**Files:** Modify `sim/run_app.py`, `jetson/appearance.py` (thresholds) and
`jetson/follow_person.py` (default look).

**Interfaces:**
- Produces:
  - `run(scene_name, seed=0, record=True, device="mps", look="colour", run_dir=None)`.
  - `make_app(world, appearance)`.
  - Two new options: `--look {colour,osnet}` and `--record-run`. The second
    writes `runs/sim_<scene>_s<seed>_<look>/`:
    - frames and every box;
    - `lock.csv`;
    - `labels.csv` from the truth: person 0's (x, y, 1.0 m) projected
      while they're in sight, else empty.

- [ ] **Step 1: Implement** the options above.
  - The looks come from `app.appearance.looks(image, boxes)`, one batch a
    frame.
  - OSNet runs on `cpu` in the sim.
- [ ] **Step 2: Record the colour runs and fit the thresholds:**

```bash
~/.venvs/carlab-sim/bin/python sim/run_app.py crossing bystander lookalike --seed 0 --look colour --record-run
~/.venvs/carlab-sim/bin/python jetson/reid_compare.py runs/sim_crossing_s0_colour runs/sim_bystander_s0_colour runs/sim_lookalike_s0_colour --out logs/reid_sim
```

Expected: the table, with OSNet thresholds `near / far / margin`.
- Put those three values in `OSNet` with
  `# fitted <date>: reid_compare matched acceptance on sim crossing/bystander/lookalike s0`.
- Read the "Ranked first" column. If OSNet ranks the person first less often
  than colour does, stop and report.

- [ ] **Step 3: The sim check, both looks, 5 scenes × seeds 0-2:**

```bash
for s in 0 1 2; do for l in colour osnet; do ~/.venvs/carlab-sim/bin/python sim/run_app.py --seed $s --look $l --no-video; done; done
```

Pass:
- every osnet line says `SUCCESS` (15/15);
- per scene and seed, osnet's `wrong-person` seconds are at most colour's.

If it fails, stop and report the table. Don't tune the thresholds by hand.

- [ ] **Step 4:** Flip `--look`'s default to `osnet` in `follow_person.py` and
  `run_app.py`. Run all tests:

```bash
bash tools/run_tests.sh
```

Expected: exit 0.
- [ ] **Step 5: Commit:** `"OSNet thresholds from the sim; OSNet becomes the default look"`

### Task 8: Jetson speed, Ty's copy and docs

**Files:**
- Modify: `README.md`, `AGENTS.md` ("Where it stands"), the design doc
  (results)
- Ty's copy is changed on the Jetson only, not in git.

- [ ] **Step 1: Put the code and weights on the Jetson, then test there:**

```bash
bash jetson/sync.sh
scp models/osnet_ain_x1_0_msmt17.pth jetson:carlab/models/
ssh jetson 'cd ~/carlab/jetson && ../.venv/bin/python -m unittest test_appearance test_target_lock'
```

Expected: OK, with nothing skipped.

- [ ] **Step 2: Time OSNet on the Jetson's GPU.** Run
  `appearance.OSNet(device="cuda").looks` on a 1280×720 frame with 5 person
  boxes: 10 warm-up calls, then 50 timed.

  Pass: a mean of 20 ms or less per frame. At 9.5 fps today a frame takes
  about 105 ms, and 1 / (0.105 + 0.020) = 8 fps.

  If it misses, repeat with `half=True`. If that misses too, stop and report.
- [ ] **Step 3: Update Ty's copy.**
  - Back up the files that will change into `~/carlab-web-backup-<date>/`.
  - Copy the new and changed files, except `follow_person.py`, into
    the `jetson/` folder of Ty's copy.
  - Apply `git diff a11abaf HEAD -- jetson/follow_person.py` with
    `patch -p2`. Check it with `--dry-run` first.
  - Copy the weights to the `models/` folder of Ty's copy.
  - Run the same tests there.
- [ ] **Step 4: Give Tom the one sudo command.** It adds `--record` to
  `drive.conf`'s ExecStart, then runs `daemon-reload` and restarts the
  service. Present it as a `text` block, so it gets no Run button.

  After the restart:
  - check the log for `Look: osnet`;
  - check that fps is at or above 8.
- [ ] **Step 5: Docs.**
  - README: `--look`, `--record`, `run_video.py`, and where the weights come
    from.
  - AGENTS.md: a row for the OSNet look.
  - Design doc: the sim table, the Jetson timing and the SHA-256.
- [ ] **Step 6: Commit:** `"Docs: OSNet look, recording and run videos"`. Ask Tom
  before any push.
