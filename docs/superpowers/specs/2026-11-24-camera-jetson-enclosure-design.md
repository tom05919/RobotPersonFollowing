# Camera + Jetson Orin Nano enclosure — design

## Intent
Mount the ELP-USBFHD01M-L21 USB camera about 5" (127 mm) above a ventilated
case for the Jetson Orin Nano Developer Kit, on the Yahboom balance car.
All parts are FDM-printable (Bambu, PLA/PETG) and fasten with ordinary metric hardware.

## Goals / non-goals
- Goals: protect the camera board, aim it with an adjustable tilt, keep the
  Jetson cool (fan intake + side vents), and give access to every Jetson port.
- Non-goals: waterproofing, a pan joint, mounting the case to the car chassis
  (the case floor gets plain M3 holes for that, nothing more).
- Anti-goals: covering the Jetson fan, or needing supports to print.

## Approach
One parametric CadQuery script (`cad/enclosure.py`) builds every part and
exports STL + STEP to `cad/out/`. It also builds an assembly with the real
camera STEP model so interference can be checked numerically.
Alternatives were OpenSCAD (no STEP import, so no fit check against the
camera model) and hand-drawing in a GUI CAD tool (not reproducible from the repo).

## Parts
1. **Camera front shell**: front plate with a Ø15 lens hole, 4 standoffs at
   the board's 28 mm-square M2 holes, and side walls around the 38×38 board.
   It has a tongue on its underside for the tilt pivot.
2. **Camera back cover**: closes the back with ~13 mm of room for the
   connectors. 4 posts clamp the PCB, and there is a cable slot at the bottom.
   4 × M2×20 screws go in from the front, through the standoffs and PCB, into the
   back-cover posts (self-tapping into the plastic).
3. **Stand**: a U-channel post with an open rear slot that the cable presses
   into. A fork at the top takes the tongue on one M3 bolt + nut (friction tilt).
   The base flange bolts to the lid with 4 × M3 bolts and nuts.
   The lens axis sits 127 mm above the lid top.
4. **Jetson tray**: floor with M2.5 standoffs at the dev-kit mounting holes,
   walls with port cutouts, and side vent slots.
5. **Jetson lid**: hex grille over the fan, plus a thicker pad with nut traps
   where the stand bolts on. It screws onto the tray at the corners.

## Calls made by the builder (correct if wrong)
- The camera faces the lid's long-edge direction (+Y), and the stand sits at the
  front edge of the lid, clear of the fan.
- Clearances: 0.5 mm around PCBs, 0.3 mm on sliding fits.
- Camera "up" follows the STEP model's +Z. If the image comes out upside down,
  flip it in software or rotate the board 180° in the shell (the holes are symmetric).

## Revision 2026-11-27: Jetson case redone
The first tray was sized for the bare 100 x 79 board, so the kit on its stock
base (103 x 90.5) did not go in. The tray and lid now follow a proven case
(makerworld.com/en/models/3445740, built against NVIDIA's dev-kit STEP and
printed on a real kit): the kit stays on its base, the base rests on four posts
under the mounting holes (86 x 58 pattern), and lid pegs press the stock screws
down. Port heights, base pocket and fan grille match that case; ours adds 0.5 mm
on the port tops, 0.25 mm a side in the pocket, a 3 mm lid with nut bosses for
the camera stand, and no SSD-heatsink bay. Camera parts and stand unchanged.
