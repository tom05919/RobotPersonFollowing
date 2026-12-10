"""Battery riser: holds the 288 g power bank flat under the Jetson case.

Run:  cad/.venv/bin/python cad/battery_riser.py   -> cad/out/battery_riser.*
Test: cad/.venv/bin/python -m pytest cad -q

Why here: the balance sim puts the pack under the case, centred, as the best
place (docs/2026-12-09-battery-placement.md).

Units are mm, in the Jetson case's frame (enclosure.py): X along the I/O edge
(the robot's left-right), -Y is the I/O edge = the robot's front (the camera
looks out over it), Z up. The riser sits right under the tray: its top is the
tray's underside (enclosure.FLOOR_BOT), and it lifts the case RISER_H.

Shape: a frame in the tray's footprint. The pack lies front to back in a
channel through it, sticking out PACK_OUT at each end so its ports can be
reached and it can slide out. The tray is taped or tied to the robot today
(Tom), so: the tray screws down onto the riser (M3 self-tapping screws through
its four foot slots into pilot holes in full-height posts), and the riser is
taped (flat underside, for double-sided tape) and tied to the robot (cable-tie
slot pairs in the floor that straddle the top plate's side edges). The
channel is exactly as tall as the pack on a squashed foam pad, so screwing the
tray down clamps the pack and it can't rattle. A rattling load shakes the balance
(docs/2026-12-01-balance-sim-to-real.md). A stop at the back has a gap for a
cable.
"""
from pathlib import Path

import cadquery as cq

import enclosure as E

OUT = Path(__file__).parent / "out"

# ---- the pack (Tom, 2026-12-09): 288 g, 138 x 62 x 21 mm. PORT SIDE UNKNOWN.
PACK = (62.0, 138.0, 21.0)      # x (across), y (front-back), z
PACK_CLR = 0.4                  # a side, across
FOAM = 1.2                      # a 2 mm self-adhesive EVA/neoprene pad, squashed to this
FLOOR = 2.0
RISER_H = FLOOR + FOAM + PACK[2]                       # 24.2: the tray's underside presses the pack
WALL = 2.5                      # outer walls
RAIL = 3.0                      # walls each side of the channel
POST = (12.0, 22.0)             # x, y of a screw post under each tray foot slot
PILOT = (E.M3_PILOT_D, 14.0)    # M3 self-tapping pilot: diameter, depth from the top
PLATE_HALF_W = 46.0             # MEASURE: the chassis top plate's half-width, left-right (sim/meshes/body.stl)
TIE_SLOT = (2.2, 5.5)           # a slot for a cable tie up to 4.8 mm wide: x, y
TIE_STRADDLE = 5.0              # each slot this far inside / outside the plate edge (+-4 mm of plate error)
TIE_Y = (-25.0, 25.0)           # tie positions front to back, from the riser's centre
STOP_H = 6.0                    # back stop height above the floor
STOP_GAP = 30.0                 # gap in the stop for a cable

X0, X1 = E.OUT_X
Y0, Y1 = E.OUT_Y
CX = (X0 + X1) / 2
CY = (Y0 + Y1) / 2
TOP = E.FLOOR_BOT               # the tray's underside
BOT = TOP - RISER_H
CH_X = (CX - PACK[0] / 2 - PACK_CLR, CX + PACK[0] / 2 + PACK_CLR)
PACK_OUT = (PACK[1] - (Y1 - Y0)) / 2          # pack past the riser, each end (~21)


def _box(x0, x1, y0, y1, z0, z1):
    return E._box(x0, x1, y0, y1, z0, z1)


def tray_slots():
    """(x, y) of the tray's four foot slots (enclosure.jetson_tray)."""
    return [(xe + s * E.FOOT_W / 2, yc) for s, xe in ((-1, X0), (1, X1))
            for yc in (Y0 + 20, Y1 - 20)]


def tie_slots():
    """(x, y) of the cable-tie slots: pairs straddling each side edge of the top plate."""
    return [(CX + side * (PLATE_HALF_W + d), CY + ty) for side in (-1, 1)
            for d in (-TIE_STRADDLE, TIE_STRADDLE) for ty in TIE_Y]


def pack_box():
    """The pack in place: centred across, sticking out front and back."""
    z0 = BOT + FLOOR + FOAM
    return _box(CX - PACK[0] / 2, CX + PACK[0] / 2, CY - PACK[1] / 2, CY + PACK[1] / 2, z0, z0 + PACK[2])


def riser():
    r = _box(X0, X1, Y0, Y1, BOT, BOT + FLOOR)                               # floor
    for x0, x1 in ((X0, X0 + WALL), (X1 - WALL, X1),                          # outer side walls
                   (CH_X[0] - RAIL, CH_X[0]), (CH_X[1], CH_X[1] + RAIL)):     # channel rails
        r = r.union(_box(x0, x1, Y0, Y1, BOT, TOP))
    for xa, xb in ((X0, CH_X[0] - RAIL), (CH_X[1] + RAIL, X1)):              # front/back walls beside the channel
        for ya, yb in ((Y0, Y0 + WALL), (Y1 - WALL, Y1)):
            r = r.union(_box(xa, xb, ya, yb, BOT, TOP))
    for x, y in tray_slots():                                                # screw posts
        r = r.union(_box(x - POST[0] / 2, x + POST[0] / 2, y - POST[1] / 2, y + POST[1] / 2, BOT, TOP))
        r = r.cut(E._cyl_z(PILOT[0], TOP - PILOT[1], TOP + 1, x, y))
    for x, y in tie_slots():                                                 # cable ties round the plate edges
        r = r.cut(_box(x - TIE_SLOT[0] / 2, x + TIE_SLOT[0] / 2, y - TIE_SLOT[1] / 2, y + TIE_SLOT[1] / 2,
                       BOT - 1, BOT + FLOOR + 1))
    for xa, xb in ((CH_X[0], CX - STOP_GAP / 2), (CX + STOP_GAP / 2, CH_X[1])):    # back stop, cable gap between
        r = r.union(_box(xa, xb, CY + PACK[1] / 2, CY + PACK[1] / 2 + 3, BOT, BOT + FLOOR + FOAM + STOP_H))
    # the stop sits at the pack's back end, past the riser: a tongue of floor reaches it
    # (it only carries the pack's overhanging end)
    r = r.union(_box(CH_X[0], CH_X[1], Y1 - 0.1, CY + PACK[1] / 2 + 3, BOT, BOT + FLOOR))
    return r


def main():
    import render
    OUT.mkdir(exist_ok=True)
    part = riser().val()
    bb = part.BoundingBox()
    placed = part.moved(cq.Location(cq.Vector(-bb.center.x, -bb.center.y, -bb.zmin)))   # print flat, floor down
    cq.exporters.export(cq.Workplane().add(placed), str(OUT / "battery_riser.stl"), tolerance=0.02, angularTolerance=0.1)
    cq.exporters.export(cq.Workplane().add(placed), str(OUT / "battery_riser.step"))
    E.write_3mf(OUT / "battery_riser.3mf", [("battery_riser", placed)])
    # for the balance sim's viewer: robot frame (x forward = the case's -Y, y left
    # = the case's +X), origin at the middle of the riser's underside, mm
    robot = (part.moved(cq.Location(cq.Vector(-CX, -CY, -BOT)))
             .rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 90))
    cq.exporters.export(cq.Workplane().add(robot), str(OUT / "battery_riser_robot.stl"),
                        tolerance=0.05, angularTolerance=0.2)
    tray = E.jetson_tray().val()
    pack = pack_box().val()
    view = [(part, (1.0, 0.55, 0.1)), (pack, (0.15, 0.15, 0.2)), (tray, (0.6, 0.6, 0.65))]
    render.render(view, OUT / "preview_battery_riser.png", elev=22, azim=-60)
    render.render(view, OUT / "preview_battery_riser_back.png", elev=25, azim=125)
    render.render([(part, (1.0, 0.55, 0.1))], OUT / "preview_battery_riser_alone.png", elev=35, azim=-50)
    print(f"battery_riser {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:6.1f} mm, "
          f"{part.Volume() / 1000:.1f} cm3 (about {part.Volume() / 1000 * 1.24 * 0.55:.0f} g in PLA at 20% infill, 3 walls)")
    print(f"pack sticks out {PACK_OUT:.1f} mm front and back; case lifted {RISER_H:.1f} mm")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
