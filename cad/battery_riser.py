"""Battery holder: a frame that keeps the 3S 18650 pack flat under the Jetson case.

Run:  cad/.venv/bin/python cad/battery_riser.py   -> cad/out/battery_riser.*
Test: cad/.venv/bin/python -m pytest cad -q

Why here: the balance sim puts the pack under the case, centred, as the best
place (docs/2026-12-09-battery-placement.md).

Units are mm, in the Jetson case's frame (enclosure.py): X along the I/O edge
(the robot's left-right), -Y is the I/O edge = the robot's front (the camera
looks out over it), Z up. The holder sits right under the tray: its top is the
tray's underside (enclosure.FLOOR_BOT), and it lifts the case RISER_H. Inside
this file positions are (u, v, z): u = X and v = Y from the case centre, z up
from the holder's underside (_blk).

The pack (NYI BP016, seller's numbers, MEASURE): 3 x 18650 side by side, 57.9
across, 69.1 front to back (the cells lie front to back), 18.0 thick.

Shape: a U-shaped frame in the tray's footprint, open at the back, as thin as
the pack allows. There is NO floor under the pack: it lies on the chassis top
plate, and the case is lifted only the pack's thickness + SLACK. A 2 mm foam
pad on the pack's top fills the slack, so the tray's underside clamps the
pack.

What holds the pack:
- sideways: two full-height rails, PACK_CLR a side. The pack's long edges are
  round (cell radius about 9), so it touches the flat rails along a line at
  mid-height. Flat rails are enough: the rail runs above and below that line,
  and the plate and the tray stop the pack climbing. A hollowed rail would
  need supports and would only fit one pack.
- forward: a full-height stop, the datum. The pack sits against it, which
  puts its centre under the case centre.
- back: the gate, a separate printed bar across the open end. One end hooks
  into a pocket (the keeper), the other takes one M3 x 12 machine screw, driven
  from behind the robot, into a nut held in a slot. A foam pad on its tab
  fills END_SLACK and pushes the pack on the stop. A screw and nut survive
  any number of battery changes; a self-tapped hole, a cable tie (cut every
  time) or a strap (stretches) would not hold the pack as hard.
- up and down: the plate below, the foam pad and the tray above.

Changing the pack: undo the gate screw, slide the gate out of the keeper, pull
the pack straight out of the back. The tray stays on.

Cables: all four pack corners are open for CORNER along the end face, and the
front two also along the side. What a lead has to cross (the gate's bar, the
gate seats, the front rib) is no taller than LOW_H, so a 6 mm lead and its
12 mm socket pass over it under the tray. Put the pack's lead at the back. It leaves over the gate's low bar, turns and comes
forward into a side bay, where the socket is strapped to the saddle (a bar
over a slot in the floor). The Jetson's DC jack is on the I/O edge at case
x = -2.7..6.5 (enclosure.IO_PORTS), which is right above the front of the -X
bay: a plug-to-plug lead runs from the socket forward along that bay, out
under the tray's front edge and up into the jack. Flip the pack over to put
its lead on the far (+X) corner: the lead then crosses behind the gate with
gentle bends instead of a tight U.

Fixing: the tray screws down onto the holder (M3 x 12 self-tapping screws
through its four foot slots into pilot holes in full-height posts), and the
holder is taped (flat underside, thin double-sided tape) and tied to the
robot (cable-tie slot pairs that straddle the top plate's side edges). The
left and right halves join only at the front (floor strip, low rib and the
stop); the tray ties the four posts together once it is screwed on.

Two things follow from having no floor under the pack:
- the pack stands on the plate but the holder stands on its tape, so the tape's
  thickness adds to SLACK and to the lift. Use thin tape (0.25 mm or less), or
  a thicker pad on the pack.
- the foam's push goes through the tape and ties, not round a closed printed
  loop: it lifts the tray, the tray lifts the holder. Keep it to a few newtons
  (two 10 x 30 mm strips of soft 2 mm sponge), less than the case weighs.
"""
from pathlib import Path

import cadquery as cq

import enclosure as E

OUT = Path(__file__).parent / "out"

# ---- the pack (NYI BP016 listing, 158.8 g). MEASURE all three before printing.
PACK = (57.9, 69.1, 18.0)       # x (across), y (front-back, along the cells), z
SLACK = 1.5                     # over the pack: a 2 mm foam pad squashed to this; a pack bulged to 19 still fits
RISER_H = PACK[2] + SLACK                              # 19.5: how far the case is lifted
PACK_CLR = 0.75                 # a side, across: shrink-wrapped packs vary by about a millimetre
END_SLACK = 1.5                 # pack's back end to the gate: a 2 mm foam pad squashed to this
CORNER = 15.0                   # open at each pack corner, for a lead of LEAD_D with a bend radius of 15
LEAD_D = 6.0                    # GUESS: the pigtail's sheath
SOCKET_D = 12.0                 # GUESS: the moulded barrel socket on the pigtail (about 30 long)
LOW_H = 7.0                     # tallest thing a lead crosses: the socket still passes under the tray

FLOOR = 2.0                     # floor webs beside the pocket (none under the pack)
WALL = 2.5                      # ribs
RAIL = 3.0                      # rails, the stop
POST = (E.FOOT_W, 12.0)         # x, y of a screw post under each tray foot slot
PILOT = (E.M3_PILOT_D, 14.0)    # M3 self-tapping pilot: diameter, depth from the top
TRAY_SCREW_L = 12.0             # M3 x 12: goes 9.5 into the post, through the tray's 2.5 mm tab
PLATE_HALF_W = 46.0             # MEASURE: the chassis top plate's half-width, left-right (sim/meshes/body.stl)
PLATE_HALF_L = 40.0             # MEASURE: its half-length, front-back (same mesh)
PLATE_T = 3.0                   # GUESS: drawn only
TIE_SLOT = (2.2, 5.5)           # a slot for a cable tie up to 4.8 mm wide: x, y
TIE_STRADDLE = 5.0              # each slot this far inside / outside the plate edge (+-4 mm of plate error)

GATE_T = 6.0                    # the gate's thickness, front-back
GATE_LIFT = 0.3                 # the gate's underside above the plate
GATE_TAB = (20.0, 15.0)         # the tab that meets the pack: width, top above the plate
GATE_SCREW_Z = 3.8              # the gate screw's axis: an M3 nut, corner down, just fits under LOW_H
GATE_SCREW_L = 12.0             # M3 x 12 machine screw
BOSS_W = 10.0                   # the low blocks the gate's ends sit against (the gate seats)
LEAD_IN = 2.5                   # chamfer on the gate seats, and 1 less on the rails' ends, so the pack finds the pocket
BUTTRESS = 5.0                  # at each rail's front end; its back end runs into the gate seat
NUT_WALL = 2.5                  # plastic between the gate and the nut
NUT_AF = E.M3_NUT_AF - 0.4      # an M3 nut across flats, without enclosure's print clearance
KEEP = 6.0                      # how far the gate's hooked end goes into the keeper
SLIDE = E.FORK_GAP              # sliding fit

SADDLE_AT = (39.5, 0.0)         # MEASURE the pigtail's length: where the socket is strapped, u (each side), v
SADDLE_BAR = (8.0, 13.0, 1.8)   # the bar the strap goes under: x, y, thickness
SADDLE_SLOT = (13.0, 9.0)       # the floor slot under it, for a releasable tie or hook-and-loop up to 8 mm wide

X0, X1 = E.OUT_X
Y0, Y1 = E.OUT_Y
CX = (X0 + X1) / 2
CY = (Y0 + Y1) / 2
HX = (X1 - X0) / 2              # the tray's half-width
HY = (Y1 - Y0) / 2              # and half-depth
TOP = E.FLOOR_BOT               # the tray's underside
BOT = TOP - RISER_H             # the top plate's top face
CH = PACK[0] / 2 + PACK_CLR     # the pocket's half-width
PY = PACK[1] / 2                # the pack's ends from the centre
RAIL_END = PY - CORNER          # the rails stop here, front and back
GATE_V = PY + END_SLACK         # the gate's inner face
GATE_HALF = CH + BOSS_W - SLIDE             # the gate's ends
GATE_SCREW_U = CH + BOSS_W / 2
NUT_SEAT = GATE_SCREW_Z - NUT_AF / 3 ** 0.5     # the nut's lowest corner
KEEP_V = GATE_V + GATE_T + SLIDE                # the keeper wall's inner face


def _blk(u0, u1, v0, v1, z0, z1):
    """Box given from the case centre (u across, v front-back) and the holder's underside."""
    return E._box(CX + u0, CX + u1, CY + v0, CY + v1, BOT + z0, BOT + z1)


def _span(side, a, b):
    """u from a to b on one side (+1 = the case's +X), low end first."""
    return (a, b) if side > 0 else (-b, -a)


def _prism(side, pts, z0, z1):
    """Upright prism over the (u, v) outline pts, mirrored onto side."""
    return (cq.Workplane("XY", origin=(CX, CY, BOT + z0)).polyline([(side * u, v) for u, v in pts]).close()
            .extrude(z1 - z0))


def _web(side, pts, v0, v1):
    """Upright wall from v0 to v1 with the (u, z) outline pts, mirrored onto side."""
    return (cq.Workplane("XZ", origin=(CX, CY + v1, BOT)).polyline([(side * u, z) for u, z in pts]).close()
            .extrude(v1 - v0))


def tray_slots():
    """(x, y) of the tray's four foot slots (enclosure.jetson_tray)."""
    return [(xe + s * E.FOOT_W / 2, yc) for s, xe in ((-1, X0), (1, X1))
            for yc in (Y0 + 20, Y1 - 20)]


def tie_slots():
    """(x, y) of the cable-tie slots: pairs straddling each side edge of the top plate, level with the posts."""
    return [(CX + side * (PLATE_HALF_W + d), y) for side in (-1, 1)
            for d in (-TIE_STRADDLE, TIE_STRADDLE) for y in (Y0 + 20, Y1 - 20)]


def pack_box():
    """The pack in place: on the plate, against the front stop, centred under the case."""
    return _blk(-PACK[0] / 2, PACK[0] / 2, -PY, PY, 0, PACK[2])


def plate_box():
    """The chassis top plate under the holder (assumed centred under the case, MEASURE)."""
    return _blk(-PLATE_HALF_W, PLATE_HALF_W, -PLATE_HALF_L, PLATE_HALF_L, -PLATE_T, 0)


def _post_web(side, v0, v1):
    """Gusset from the floor up to a post's top: the posts hang past the plate's edge."""
    run = RISER_H - FLOOR
    return _web(side, [(HX - run, 0), (HX + 0.5, 0), (HX + 0.5, RISER_H), (HX, RISER_H), (HX - run, FLOOR)], v0, v1)


def riser():
    r = _blk(-HX, HX, -HY, -PY, 0, FLOOR)                                    # front floor strip: joins the halves
    r = r.union(_blk(-HX, HX, -HY, -HY + WALL, 0, LOW_H))                    # low rib along it
    stop_w = PACK[0] / 2 - CORNER
    r = r.union(_blk(-stop_w, stop_w, -PY - RAIL, -PY, 0, RISER_H))          # front stop, a corner gap each side
    r = r.union(_blk(-WALL / 2, WALL / 2, -HY, -PY - RAIL + 0.1, 0, RISER_H))    # and its buttress
    for side in (-1, 1):
        r = r.union(_blk(*_span(side, CH, HX), -HY, GATE_V, 0, FLOOR))       # bay floor (taped to the plate)
        r = r.union(_blk(*_span(side, CH, CH + RAIL), -RAIL_END, RAIL_END, 0, RISER_H))    # rail
        r = r.union(_web(side, [(CH + RAIL - 0.5, 0), (CH + RAIL + BUTTRESS, 0), (CH + RAIL + BUTTRESS, FLOOR),
                                (CH + RAIL, FLOOR + BUTTRESS), (CH + RAIL - 0.5, FLOOR + BUTTRESS)],
                         -RAIL_END, -RAIL_END + WALL))                   # buttress at the rail's front end
        r = r.union(_blk(*_span(side, CH, CH + BOSS_W), RAIL_END, GATE_V, 0, LOW_H))       # low block: gate seat
        for v, c, z0, z1 in ((GATE_V, LEAD_IN, -1, LOW_H + 1), (RAIL_END, LEAD_IN - 1, LOW_H, RISER_H + 1)):
            r = r.cut(_prism(side, [(CH - 1, v + 1), (CH + c, v + 1), (CH + c, v), (CH, v - c), (CH - 1, v - c)],
                             z0, z1))                                        # lead-ins for the pack
        # the socket saddle: a bar on the floor, over a slot the strap dips through
        su, sv = SADDLE_AT
        r = r.cut(_blk(*_span(side, su - SADDLE_SLOT[0] / 2, su + SADDLE_SLOT[0] / 2),
                       sv - SADDLE_SLOT[1] / 2, sv + SADDLE_SLOT[1] / 2, -1, FLOOR + 1))
        r = r.union(_blk(*_span(side, su - SADDLE_BAR[0] / 2, su + SADDLE_BAR[0] / 2),
                         sv - SADDLE_BAR[1] / 2, sv + SADDLE_BAR[1] / 2, FLOOR, FLOOR + SADDLE_BAR[2]))
    # the gate's screw end (+X): a nut dropped into a slot, the screw comes in from behind
    r = r.cut(_blk(GATE_SCREW_U - E.M3_NUT_AF / 2, GATE_SCREW_U + E.M3_NUT_AF / 2,
                   GATE_V - NUT_WALL - E.M3_NUT_H - SLIDE, GATE_V - NUT_WALL, NUT_SEAT, LOW_H + 1))
    r = r.cut(E._cyl_y(E.M3_CLEAR_D, CY + GATE_V - GATE_SCREW_L + GATE_T - 2, CY + GATE_V + 1,
                       CX + GATE_SCREW_U, BOT + GATE_SCREW_Z))
    # the gate's hooked end (-X): a pocket closed behind and at the end
    r = r.union(_blk(-CH - BOSS_W - RAIL, -CH - BOSS_W, GATE_V - RAIL, KEEP_V + RAIL, 0, LOW_H))
    r = r.union(_blk(-CH - BOSS_W - RAIL, -CH - BOSS_W + KEEP, KEEP_V, KEEP_V + RAIL, 0, LOW_H))
    for x, y in tray_slots():                                                # screw posts and their gussets
        side, v = (1 if x > CX else -1), y - CY
        r = r.union(_blk(*_span(side, HX, HX + POST[0]), v - POST[1] / 2, v + POST[1] / 2, 0, RISER_H))
        for v0 in (v - POST[1] / 2, v + POST[1] / 2 - WALL):
            r = r.union(_post_web(side, v0, v0 + WALL))
        r = r.cut(E._cyl_z(PILOT[0], TOP - PILOT[1], TOP + 1, x, y))
    for x, y in tie_slots():                                                 # cable ties round the plate edges
        r = r.cut(E._box(x - TIE_SLOT[0] / 2, x + TIE_SLOT[0] / 2, y - TIE_SLOT[1] / 2, y + TIE_SLOT[1] / 2,
                         BOT - 1, BOT + FLOOR + 1))
    return r


def gate():
    """The retainer across the open end, where it sits when fitted."""
    g = _blk(-GATE_HALF, GATE_HALF, GATE_V, GATE_V + GATE_T, GATE_LIFT, LOW_H)             # low bar: leads pass over
    g = g.union(_blk(-GATE_TAB[0] / 2, GATE_TAB[0] / 2, GATE_V, GATE_V + GATE_T, GATE_LIFT, GATE_TAB[1]))
    return g.cut(E._cyl_y(E.M3_CLEAR_D, CY + GATE_V - 1, CY + GATE_V + GATE_T + 1, CX + GATE_SCREW_U,
                          BOT + GATE_SCREW_Z))


def pla_grams(shape):
    """ESTIMATE: 1.24 g/cm3 at 55% (20% infill, 3 walls). Thin walls print solid, so the real part is heavier,
    up to 1.24 g/cm3 of the whole volume."""
    return shape.Volume() / 1000 * 1.24 * 0.55


def print_parts():
    """[(name, shape)] as printed: the holder floor down at the origin, the gate on its back face behind it."""
    part = riser().val()
    bb = part.BoundingBox()
    part = part.moved(cq.Location(cq.Vector(-bb.center.x, -bb.center.y, -bb.zmin)))
    bar = gate().val().rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 90)
    gb = bar.BoundingBox()
    bar = bar.moved(cq.Location(cq.Vector(-gb.center.x, bb.ylen / 2 + 10 - gb.ymin, -gb.zmin)))
    return [("battery_riser", part), ("battery_gate", bar)]


def robot_frame():
    """Holder and gate for the balance sim's viewer: the robot's frame (x forward = the case's -Y, y left =
    the case's +X), origin under the case centre on the holder's underside, mm."""
    return (cq.Compound.makeCompound([riser().val(), gate().val()]).moved(cq.Location(cq.Vector(-CX, -CY, -BOT)))
            .rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 90))


def main():
    import render
    OUT.mkdir(exist_ok=True)
    part, bar = riser().val(), gate().val()
    printed = print_parts()
    for name, shp in printed:
        cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
        cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.step"))
    E.write_3mf(OUT / "battery_riser.3mf", printed)
    robot = robot_frame()
    cq.exporters.export(cq.Workplane().add(robot), str(OUT / "battery_riser_robot.stl"),
                        tolerance=0.05, angularTolerance=0.2)
    orange, red, dark, grey, steel = (1.0, 0.55, 0.1), (0.85, 0.2, 0.15), (0.15, 0.5, 0.2), (0.6, 0.6, 0.65), (0.4, 0.42, 0.45)
    tray, pack, plate = E.jetson_tray().val(), pack_box().val(), plate_box().val()
    fitted = [(plate, steel), (part, orange), (bar, red), (pack, dark)]
    render.render(fitted + [(tray, grey)], OUT / "preview_battery_riser.png", elev=22, azim=-60)
    render.render(fitted + [(tray, grey)], OUT / "preview_battery_riser_back.png", elev=8, azim=100)
    render.render(fitted, OUT / "preview_battery_riser_open.png", elev=35, azim=115)
    render.render(fitted, OUT / "preview_battery_riser_top.png", elev=90, azim=-90)
    render.render([(part, orange)], OUT / "preview_battery_riser_alone.png", elev=35, azim=125)
    render.render([(part, orange)], OUT / "preview_battery_riser_front.png", elev=30, azim=-55)
    bb, gb, rb = printed[0][1].BoundingBox(), printed[1][1].BoundingBox(), robot.BoundingBox()
    print(f"battery_riser {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:6.1f} mm, {part.Volume() / 1000:.1f} cm3 "
          f"(about {pla_grams(part):.0f} g in PLA at 20% infill, 3 walls; {part.Volume() / 1000 * 1.24:.0f} g if solid)")
    print(f"battery_gate  {gb.xlen:6.1f} x {gb.ylen:6.1f} x {gb.zlen:6.1f} mm, {bar.Volume() / 1000:.1f} cm3 "
          f"(about {pla_grams(bar):.0f} g; {bar.Volume() / 1000 * 1.24:.0f} g if solid)")
    print(f"case lifted {RISER_H:.1f} mm = pack {PACK[2]:.1f} + slack {SLACK:.1f}; no floor under the pack")
    print(f"hardware: 4 x M3 x {TRAY_SCREW_L:.0f} self-tapping (tray), 1 x M3 x {GATE_SCREW_L:.0f} machine screw + M3 nut "
          f"(gate), 2 mm soft foam (pack top, gate tab), thin double-sided tape, 4 cable ties up to "
          f"{TIE_SLOT[1] - 0.7:.1f} mm wide; drawn for a {LEAD_D:.0f} mm lead and a {SOCKET_D:.0f} mm socket")
    print(f"robot frame (x forward, y left, z up from the underside), holder + gate: "
          f"x {rb.xmin:.2f}..{rb.xmax:.2f}, y {rb.ymin:.2f}..{rb.ymax:.2f}, z {rb.zmin:.2f}..{rb.zmax:.2f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
