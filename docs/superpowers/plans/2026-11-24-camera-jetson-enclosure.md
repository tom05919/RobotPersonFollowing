# Camera + Jetson enclosure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Printable camera enclosure, 5" tilting stand, and ventilated Jetson Orin Nano dev-kit case, assembled into one unit.

**Architecture:** `cad/enclosure.py` holds all dimensions as module-level constants and one function per part. Each function returns a `cq.Workplane` already placed in assembly coordinates (lid top = z 0, camera faces +Y). `main()` exports per-part STL/STEP plus an assembly STEP and PNG previews. `cad/test_enclosure.py` checks fit numerically against the real camera STEP.

**Tech Stack:** CadQuery 2.8 in `cad/.venv`, pytest, matplotlib (previews).

**Spec:** `docs/superpowers/specs/2026-11-24-camera-jetson-enclosure-design.md`

## Global Constraints
- Lens axis 127 mm above the lid top surface (±1 mm).
- Camera board 38×38×1.5, M2 holes at (±14, ±14) mm, lens Ø14 protruding to y=21.25 (STEP frame).
- Every part fits a 256×256×256 mm bed and prints without supports in its export orientation.
- Hardware: M2×20 (camera, ×4), M3×20 + nut (tilt), M3×10 + nut (stand base, ×4), M2.5 (Jetson board), M3 (lid).

## Review Focus
- Camera model intersecting the shell/back cover → `test_camera_clears_enclosure` (volume of intersection < 1 mm³).
- Lens can't be unscrewed/focused because the hole is too small → `test_lens_hole_clears_lens`.
- Tilt range: enclosure hitting the fork when pitched −30°…+15° → `test_tilt_range_clear`.
- Fan intake blocked by the stand base → `test_stand_clear_of_fan`.
- Jetson board standoffs not matching the hole pattern → `test_jetson_standoffs_on_holes`.

---

### Task 1: Camera shell, back cover, stand
**Files:** Create `cad/enclosure.py`, `cad/test_enclosure.py`, `cad/.gitignore`
**Interfaces:** Produces `camera_model()`, `camera_front()`, `camera_back()`, `stand()`, `camera_pose(tilt_deg)` → `cq.Location`.
- [ ] Write tests: camera clears both shell parts; lens hole radius > 7.0; standoff axes at (±14, ±14); lens axis z = 127; tilt range clear.
- [ ] Run, expect import failure. Implement. Run, expect PASS.

### Task 2: Jetson tray + lid
**Interfaces:** Produces `jetson_tray()`, `jetson_lid()`, constants `JETSON_HOLES`, `FAN_CENTER`, `FAN_D`.
- [ ] Tests: standoffs on holes; the stand base footprint doesn't overlap the fan circle; lid bolts align with tray bosses.
- [ ] Implement; PASS.

### Task 3: Assembly, export, previews
- [ ] `main()` writes `cad/out/*.stl`, `*.step`, `assembly.step`, `preview_*.png`; check them visually; commit.
