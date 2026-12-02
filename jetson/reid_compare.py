"""Compare TargetLock's colour matching with OSNet x0.25 on labelled real runs.

    python3 jetson/reid_compare.py runs/crossing_01 runs/bystander_01 ... \
        [--osnet-weights models/osnet_x0_25_msmt17.pth] [--device cuda] [--out results.md]

Runs on the Mac or the Jetson. Each run needs labels.csv (label_run.py).

What is compared, on the same recorded boxes:
  colour   today's TargetLock: look() colour histograms, Bhattacharyya likeness
  osnet    the same TargetLock rules (split leg boxes, feet, "where a box first
           turns up", swaps), with OSNet x0.25 embeddings and cosine likeness
           as the look. Only the look changes: the plan keeps TargetLock's rules
  tracker  no TargetLock: follow the clicked track number until it disappears
           (what BoT-SORT alone would do; a floor for the other two)

Two measures per method and run:
  1. Lock replay. The first label is the click; every recorded frame goes
     through TargetLock as the app would. At each later label: right person,
     wrong person, lost (nothing while they're in view), or a wrong lock
     while they're out of view. Switches = right -> wrong.
  2. Ranking. At each label with other people in view: is the target's box
     more like the clicked look than every other box? (No TargetLock.)
Plus the time each method takes per frame on this computer.

Thresholds. TargetLock's LOOK_NEAR / LOOK_FAR / LOOK_MARGIN are tuned for
colour histograms; cosine scores sit elsewhere. By default OSNet gets the
thresholds that let through the same share of the target's own boxes as the
colour thresholds do on these runs (matched acceptance), so the comparison
is about how well each rejects other people. That calibrates on the runs it
scores: fix them with --osnet-thresholds NEAR FAR MARGIN, from the table
printed on earlier runs, before scoring new ones.

OSNet needs torchreid (pip install torchreid scipy gdown tensorboard; it
leaves torch alone) and Re-ID weights (--osnet-weights, a .pth from the
torchreid model zoo, e.g. osnet_x0_25 trained on MSMT17). Without weights it
runs on ImageNet features only, which says little: the table marks it.
"""
import argparse
import json
import statistics
import sys
import time
from contextlib import contextmanager

import numpy as np

import geometry
import target_lock
from run_files import Run
from target_lock import TargetLock, whole_people

RIGHT, WRONG, LOST, CLEAR, WRONG_HIDDEN = "right", "wrong", "lost", "clear", "wrong_hidden"


# --- looks ------------------------------------------------------------------

class Colour:
    name = "colour"
    thresholds = (target_lock.LOOK_NEAR, target_lock.LOOK_FAR, target_lock.LOOK_MARGIN)

    def looks(self, image, boxes):
        return [target_lock.look(image, box) for box in boxes]

    @staticmethod
    def similarity(a, b):
        if a is None or b is None:
            return None
        return float(np.sum(np.sqrt(a * b)))


class OSNet:
    name = "osnet"
    MIN_SIDE_PX = 8                   # smaller crops get no look (as look() does)

    def __init__(self, weights=None, device="cpu"):
        try:
            from torchreid.reid.utils import FeatureExtractor
        except ImportError:
            from torchreid.utils import FeatureExtractor
        self.weights = weights
        self.extract = FeatureExtractor(model_name="osnet_x0_25", model_path=weights or "",
                                        device=device, verbose=False)
        self.thresholds = None

    def looks(self, image, boxes):
        crops, keep = [], []
        h, w = image.shape[:2]
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            xa, ya, xb, yb = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
            if xb - xa >= self.MIN_SIDE_PX and yb - ya >= self.MIN_SIDE_PX:
                crops.append(np.ascontiguousarray(image[ya:yb, xa:xb, ::-1]))   # BGR -> RGB
                keep.append(k)
        out = [None] * len(boxes)
        if crops:
            feats = self.extract(crops).detach().cpu().numpy().astype(np.float64)
            feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
            for k, f in zip(keep, feats):
                out[k] = f
        return out

    @staticmethod
    def similarity(a, b):
        if a is None or b is None:
            return None
        return float(np.dot(a, b))


@contextmanager
def look_rules(method):
    """TargetLock with method's likeness and thresholds; target_lock.py itself is untouched."""
    names = ("similarity", "LOOK_NEAR", "LOOK_FAR", "LOOK_MARGIN")
    saved = {n: getattr(target_lock, n) for n in names}
    near, far, margin = method.thresholds
    target_lock.similarity = method.similarity
    target_lock.LOOK_NEAR, target_lock.LOOK_FAR, target_lock.LOOK_MARGIN = near, far, margin
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(target_lock, n, v)


# --- scoring ----------------------------------------------------------------

def contains(box, point):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def outcome(box, label):
    """One labelled frame: the lock's box (or None) against the label ((x, y) or None)."""
    if label is None:
        return CLEAR if box is None else WRONG_HIDDEN
    if box is None:
        return LOST
    return RIGHT if contains(box, label) else WRONG


def summarise(outcomes):
    """Counts and rates from a list of outcomes in time order."""
    n = len(outcomes)
    counts = {k: outcomes.count(k) for k in (RIGHT, WRONG, LOST, CLEAR, WRONG_HIDDEN)}
    in_view = counts[RIGHT] + counts[WRONG] + counts[LOST]
    switches = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a == RIGHT and b in (WRONG, WRONG_HIDDEN))
    return dict(labels=n, **counts, switches=switches,
                right_pct=100.0 * counts[RIGHT] / in_view if in_view else None,
                wrong_pct=100.0 * (counts[WRONG] + counts[WRONG_HIDDEN]) / n if n else None)


def target_box(people, label, frame_w):
    """The box a label means: as a click on the follow page would pick it."""
    whole = whole_people(people)
    k = geometry.pick_track([(k, p[1]) for k, p in enumerate(whole)], label[0], label[1], frame_w)
    return None if k is None else whole[k]


def first_click(run):
    """(frame, (x, y)) of the first label with the target in view, or None."""
    return next(((f, p) for f, p in sorted(run.labels.items()) if p is not None), None)


def frame_people(run, frame, looks):
    """[(track_id, box, look)] for one frame; boxes with no track number get a unique negative id."""
    out = []
    for k, ((tid, box, _), lk) in enumerate(zip(run.boxes.get(frame, []), looks)):
        out.append((tid if tid is not None else -(frame * 100 + k + 1), box, lk))
    return out


def compute_looks(run, method):
    """{frame: [look per box]} and seconds per frame spent on looks."""
    looks, spent = {}, []
    for frame, _, _ in run.frames:
        boxes = [b[1] for b in run.boxes.get(frame, [])]
        if not boxes:
            looks[frame] = []
            continue
        image = run.read_frame(frame)
        t0 = time.perf_counter()
        looks[frame] = method.looks(image, boxes)
        spent.append(time.perf_counter() - t0)
    return looks, (statistics.mean(spent) if spent else 0.0)


def replay_lock(run, looks, method):
    """Lock replay (measure 1): outcomes at each label after the click."""
    click = first_click(run)
    if click is None:
        return []
    frame0, point = click
    times = run.times()
    lock, outcomes = TargetLock(), []
    with look_rules(method):
        for frame, t, _ in run.frames:
            if frame < frame0:
                continue
            people = frame_people(run, frame, looks[frame])
            if frame == frame0:
                chosen = target_box(people, point, run.size[0])
                if chosen is None:
                    return []
                lock.lock(chosen, times[frame])
                continue
            box = lock.update(people, t)
            if frame in run.labels:
                outcomes.append(outcome(box, run.labels[frame]))
    return outcomes


def replay_tracker(run):
    """The tracker alone: the clicked track number, until it's gone."""
    click = first_click(run)
    if click is None:
        return []
    frame0, point = click
    people0 = frame_people(run, frame0, [None] * len(run.boxes.get(frame0, [])))
    chosen = target_box(people0, point, run.size[0])
    if chosen is None:
        return []
    outcomes = []
    for frame, _, _ in run.frames:
        if frame <= frame0 or frame not in run.labels:
            continue
        box = next((b for tid, b, _ in run.boxes.get(frame, []) if tid == chosen[0]), None)
        outcomes.append(outcome(box, run.labels[frame]))
    return outcomes


def ranking(run, looks, method):
    """Measure 2: (target ranked first count, frames with others in view, same-person
    likenesses, other-person likenesses), each against the clicked look."""
    click = first_click(run)
    if click is None:
        return 0, 0, [], []
    frame0, point = click
    ref = target_box(frame_people(run, frame0, looks[frame0]), point, run.size[0])
    if ref is None or ref[2] is None:
        return 0, 0, [], []
    first = tested = 0
    same, other = [], []
    for frame, label in sorted(run.labels.items()):
        if frame <= frame0 or label is None or frame not in looks:
            continue
        people = frame_people(run, frame, looks[frame])
        mine = target_box(people, label, run.size[0])
        if mine is None or mine[2] is None:
            continue
        s = method.similarity(mine[2], ref[2])
        same.append(s)
        rivals = [method.similarity(p[2], ref[2]) for p in whole_people(people)
                  if p is not mine and p[2] is not None and not contains(p[1], label)]
        other.extend(rivals)
        if rivals:
            tested += 1
            first += s > max(rivals)
    return first, tested, same, other


def matched_thresholds(colour_same, colour_other, osnet_same, osnet_other):
    """OSNet thresholds that accept the same share of the target's own boxes as
    colour's thresholds do; the margin scaled by how far apart each method puts
    same and other people."""
    def share_at_least(values, threshold):
        return sum(v >= threshold for v in values) / len(values)

    near_c, far_c, margin_c = Colour.thresholds
    if not colour_same or not osnet_same:
        return None
    q = np.asarray(osnet_same)
    near = float(np.quantile(q, 1 - share_at_least(colour_same, near_c)))
    far = float(np.quantile(q, 1 - share_at_least(colour_same, far_c)))
    gap_c = statistics.median(colour_same) - (statistics.median(colour_other) if colour_other else 0)
    gap_o = statistics.median(osnet_same) - (statistics.median(osnet_other) if osnet_other else 0)
    margin = margin_c * gap_o / gap_c if gap_c > 0 else margin_c
    return near, far, max(margin, 0.0)


def pct(values, q):
    return float(np.percentile(values, q)) if values else None


# --- report -------------------------------------------------------------------

def fmt(v, digits=0, suffix=""):
    if v is None:
        return "-"
    return f"{v:.{digits}f}{suffix}"


def report(results, notes):
    lines = ["| Run | Method | Right (in view) | Wrong frames | Lost | Switches | Ranked first | ms / frame |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["lock"]
        lines.append(
            f"| {r['run']} | {r['method']} | {fmt(s['right_pct'], 0, '%')} ({s[RIGHT]}) "
            f"| {s[WRONG] + s[WRONG_HIDDEN]} | {s[LOST]} | {s['switches']} "
            f"| {r['rank_first']}/{r['rank_tested']} | {fmt(r['ms_per_frame'], 1)} |")
    lines.append("")
    lines.append("| Method | Same person: p10 / median | Others: median / p90 | Thresholds near / far / margin |")
    lines.append("|---|---|---|---|")
    for name, d in notes["likeness"].items():
        th = notes["thresholds"].get(name)
        lines.append(f"| {name} | {fmt(pct(d['same'], 10), 2)} / {fmt(pct(d['same'], 50), 2)} "
                     f"| {fmt(pct(d['other'], 50), 2)} / {fmt(pct(d['other'], 90), 2)} "
                     f"| {' / '.join(f'{v:.2f}' for v in th) if th else '-'} |")
    lines.extend([""] + [f"- {n}" for n in notes["lines"]])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", help="labelled run folders")
    p.add_argument("--no-osnet", action="store_true", help="colour and tracker only")
    p.add_argument("--osnet-weights", default=None, help="torchreid .pth Re-ID weights for osnet_x0_25")
    p.add_argument("--osnet-thresholds", type=float, nargs=3, metavar=("NEAR", "FAR", "MARGIN"),
                   help="fixed OSNet thresholds (default: matched acceptance on these runs)")
    p.add_argument("--device", default="cpu", help="OSNet device: cpu or cuda")
    p.add_argument("--out", default=None, help="also write the table (.md) and numbers (.json) here")
    args = p.parse_args()

    runs = [Run(r) for r in args.runs]
    for run in runs:
        if first_click(run) is None:
            sys.exit(f"{run.run}: no labels with the target in view (run label_run.py first)")
    methods = [Colour()]
    notes = {"lines": [], "likeness": {}, "thresholds": {"colour": Colour.thresholds}}
    if not args.no_osnet:
        methods.append(OSNet(args.osnet_weights, args.device))
        if not args.osnet_weights:
            notes["lines"].append("OSNet ran WITHOUT Re-ID weights (ImageNet features only): "
                                  "not a fair test of OSNet.")

    looks, ms, rank = {}, {}, {}
    for m in methods:
        same_all, other_all = [], []
        for run in runs:
            looks[m.name, run.run], spent = compute_looks(run, m)
            ms[m.name, run.run] = 1000 * spent
            rank[m.name, run.run] = ranking(run, looks[m.name, run.run], m)
            same_all += rank[m.name, run.run][2]
            other_all += rank[m.name, run.run][3]
        notes["likeness"][m.name] = {"same": same_all, "other": other_all}
    if len(methods) > 1:
        osnet = methods[1]
        if args.osnet_thresholds:
            osnet.thresholds = tuple(args.osnet_thresholds)
            notes["lines"].append("OSNet thresholds fixed by --osnet-thresholds.")
        else:
            c, o = notes["likeness"]["colour"], notes["likeness"]["osnet"]
            osnet.thresholds = matched_thresholds(c["same"], c["other"], o["same"], o["other"]) \
                or (0.6, 0.75, 0.05)
            notes["lines"].append("OSNet thresholds matched to colour's acceptance of the target "
                                  "on these same runs (optimistic for OSNet: fix them for new runs).")
        notes["thresholds"]["osnet"] = osnet.thresholds

    results = []
    for run in runs:
        for m in methods:
            first, tested, _, _ = rank[m.name, run.run]
            results.append({"run": run.run.name, "method": m.name,
                            "lock": summarise(replay_lock(run, looks[m.name, run.run], m)),
                            "rank_first": first, "rank_tested": tested,
                            "ms_per_frame": ms[m.name, run.run]})
        results.append({"run": run.run.name, "method": "tracker", "lock": summarise(replay_tracker(run)),
                        "rank_first": "-", "rank_tested": "-", "ms_per_frame": None})
    device = args.device if not args.no_osnet else "cpu"
    notes["lines"].append(f"ms / frame: looks for every box in a frame, on this computer ({device} for OSNet).")
    table = report(results, notes)
    print(table)
    if args.out:
        base = args.out[:-3] if args.out.endswith(".md") else args.out
        with open(base + ".md", "w") as f:
            f.write(table + "\n")
        with open(base + ".json", "w") as f:
            json.dump({"results": results, "thresholds": notes["thresholds"],
                       "osnet_weights": args.osnet_weights}, f, indent=2)
        print(f"\nSaved {base}.md and {base}.json")


if __name__ == "__main__":
    sys.exit(main())
