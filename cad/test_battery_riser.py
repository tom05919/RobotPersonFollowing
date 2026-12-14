import cadquery as cq
import numpy as np
import pytest

import battery_riser as B
import enclosure as E
from test_enclosure import overlap

EPS = 0.05          # mm: "just inside" / "just past" a clearance
BED = 256.0         # Bambu plate


@pytest.fixture(scope="module")
def riser():
    return B.riser()


@pytest.fixture(scope="module")
def gate():
    return B.gate()


@pytest.fixture(scope="module")
def tray():
    return E.jetson_tray()


def shifted(shape, du=0.0, dv=0.0, dz=0.0):
    return shape.translate((du, dv, dz))


def hits(shape, others):
    """{name: mm3 shared with shape} for the parts shape runs into."""
    found = {name: overlap(shape, other) for name, other in others.items()}
    return {name: round(v, 4) for name, v in found.items() if v > 1e-6}


def downward_area(shape, z_bed):
    """mm2 of faces that overhang by more than 45 degrees and are not on the bed."""
    verts, faces = shape.tessellate(0.05, 0.2)
    t = np.array([p.toTuple() for p in verts])[np.array(faces)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    steep = (n[:, 2] / (2 * area + 1e-12) < -0.7072) & (t[:, :, 2].min(axis=1) > z_bed + 0.01)
    return float(area[steep].sum())


# ---------------------------------------------------------------- the lift
def test_lift_is_pack_thickness_plus_slack(riser, tray):
    assert B.RISER_H == pytest.approx(19.5)
    assert B.RISER_H == pytest.approx(B.PACK[2] + B.SLACK), (B.PACK[2], B.SLACK)      # no skin under the pack
    bb = riser.val().BoundingBox()
    assert bb.zlen == pytest.approx(B.RISER_H), bb.zlen
    assert bb.zmax == pytest.approx(E.FLOOR_BOT) == pytest.approx(tray.val().BoundingBox().zmin)
    assert bb.zmin == pytest.approx(B.plate_box().val().BoundingBox().zmax)            # stands on the plate


def test_pack_centred_under_the_case_and_on_the_plate():
    pack = B.pack_box().val().BoundingBox()
    assert (B.CX, B.CY) == pytest.approx((sum(E.OUT_X) / 2, sum(E.OUT_Y) / 2))
    assert (pack.center.x, pack.center.y) == pytest.approx((B.CX, B.CY)), (pack.center.x, pack.center.y)
    assert (pack.xlen, pack.ylen, pack.zlen) == pytest.approx(B.PACK)                 # long side front to back
    assert pack.ylen > pack.xlen
    plate = B.plate_box().val().BoundingBox()
    assert pack.zmin == pytest.approx(plate.zmax)                                      # lies on the plate itself
    assert plate.ymin < pack.ymin and pack.ymax < plate.ymax, (pack.ymin, pack.ymax, plate.ymin, plate.ymax)
    assert plate.xmin < pack.xmin and pack.xmax < plate.xmax


def test_parts_are_single_valid_solids(riser, gate):
    for name, part in (("riser", riser), ("gate", gate)):
        assert part.val().isValid(), name
        assert len(part.solids().vals()) == 1, (name, len(part.solids().vals()))     # nothing floating


# ---------------------------------------------------------------- the pack's fit
def test_pack_fits_with_its_clearances(riser, gate, tray):
    parts = {"riser": riser, "gate": gate, "tray": tray, "plate": B.plate_box()}
    assert hits(B.pack_box(), parts) == {}
    # the pack grown to just inside every stated clearance still touches nothing
    grown = B._blk(-B.CH + EPS, B.CH - EPS, -B.PY, B.PY + B.END_SLACK - EPS, 0, B.PACK[2] + B.SLACK - EPS)
    assert hits(grown, parts) == {}
    # and there is no floor under it: the pocket is open down to the plate
    pocket = B._blk(-B.CH + EPS, B.CH - EPS, -B.PY + EPS, B.PY, -1, B.RISER_H - EPS)
    assert hits(pocket, {"riser": riser}) == {}


@pytest.mark.parametrize("axis, sign, clearance, stop", [
    ("u", +1, B.PACK_CLR, "riser"), ("u", -1, B.PACK_CLR, "riser"),       # the rails
    ("v", -1, 0.0, "riser"),                                             # the front stop (the datum)
    ("v", +1, B.END_SLACK, "gate"),                                      # the gate (foam fills the slack)
    ("z", -1, 0.0, "plate"),                                             # the top plate
    ("z", +1, B.SLACK, "tray"),                                          # the tray (foam fills the slack)
])
def test_pack_cannot_move_past_its_clearance(riser, gate, tray, axis, sign, clearance, stop):
    parts = {"riser": riser, "gate": gate, "tray": tray, "plate": B.plate_box()}
    move = lambda d: shifted(B.pack_box(), **{"d" + axis: sign * d})
    past = hits(move(clearance + EPS), parts)
    assert stop in past, f"{axis}{sign:+d}: nothing stops the pack {clearance + EPS} mm away, hits {past}"
    if clearance > EPS:
        inside = hits(move(clearance - EPS), parts)
        assert inside == {}, f"{axis}{sign:+d}: stopped before the stated {clearance} mm by {inside}"


def test_pack_slides_out_of_the_back_with_the_tray_on(riser, gate, tray):
    # everything the pack (grown to its side clearance, and as tall as the pocket) passes through on the way out
    path = B._blk(-B.CH + EPS, B.CH - EPS, -B.PY, B.HY + B.PACK[1] + 10, 0, B.RISER_H - EPS)
    assert hits(path, {"riser": riser, "tray": tray, "plate": B.plate_box()}) == {}
    assert hits(path, {"gate": gate}) != {}                       # the gate is what closes that path
    # the way in is wider than the pocket: lead-ins on the gate seats
    mouth = B._blk(-B.CH - B.LEAD_IN + 0.5, B.CH + B.LEAD_IN - 0.5, B.GATE_V - 0.4, B.GATE_V - 0.1, B.FLOOR, B.LOW_H)
    assert hits(mouth, {"riser": riser}) == {}


# ---------------------------------------------------------------- the tray on top
def test_tray_sits_flat_on_the_holder(riser, tray):
    assert overlap(riser, tray) == pytest.approx(0, abs=1e-3)
    contact = B._blk(-200, 200, -200, 200, B.RISER_H - 0.01, B.RISER_H)
    area = overlap(riser, contact) / 0.01
    assert area > 800, f"tray rests on {area:.0f} mm2"            # posts, rails and the front stop
    for part in E.jetson_dummy():
        assert overlap(riser, part) == pytest.approx(0, abs=1e-6)


def test_tray_screws_down_into_the_posts(riser, tray):
    depth = B.TRAY_SCREW_L - E.FLOOR_T                            # screw in the post, below the tray's tab
    assert 8.0 <= depth <= B.PILOT[1] - 2.0, f"M3 x {B.TRAY_SCREW_L:.0f} goes {depth} mm into a {B.PILOT[1]} mm hole"
    assert B.RISER_H - B.PILOT[1] >= 3.0, f"{B.RISER_H - B.PILOT[1]} mm of post under the pilot hole"
    assert len(B.tray_slots()) == 4
    for x, y in B.tray_slots():
        shank = E._cyl_z(3.0, B.TOP, B.TOP + E.FLOOR_T + 5, x, y)                    # M3 through the tray's foot slot
        assert overlap(tray, shank) == pytest.approx(0, abs=1e-6), (x, y)
        hole = E._cyl_z(B.PILOT[0] - 0.1, B.TOP - B.PILOT[1] + 0.1, B.TOP, x, y)
        assert overlap(riser, hole) == pytest.approx(0, abs=1e-6), (x, y)            # the pilot hole is there
        # 3 mm of plastic all round the hole, over the screw's whole depth
        ring = E._cyl_z(B.PILOT[0] + 6.0, B.TOP - depth, B.TOP, x, y).cut(
            E._cyl_z(B.PILOT[0] + 0.1, B.TOP - depth - 1, B.TOP + 1, x, y))
        got, want = overlap(riser, ring), ring.val().Volume()
        assert got == pytest.approx(want, rel=1e-3), f"post at {(x, y)}: {got:.1f} of {want:.1f} mm3 round the screw"
        foot = E._cyl_z(8.0, B.BOT + 0.1, B.TOP - B.PILOT[1] - 0.1, x, y)             # solid below the hole
        assert overlap(riser, foot) == pytest.approx(foot.val().Volume(), rel=1e-3), (x, y)


# ---------------------------------------------------------------- fixing to the robot
def test_tie_slots_straddle_the_plate_edges_and_are_reachable(riser):
    slots = B.tie_slots()
    assert len(slots) == 8
    w, l = B.TIE_SLOT
    for x, y in slots:
        through = E._box(x - w / 2 + EPS, x + w / 2 - EPS, y - l / 2 + EPS, y + l / 2 - EPS, B.BOT - 1, B.TOP)
        assert overlap(riser, through) == pytest.approx(0, abs=1e-6), (x, y)         # through the floor, open above
        rim = E._box(x - w / 2 - 1, x + w / 2 + 1, y - l / 2 - 1, y + l / 2 + 1, B.BOT + 0.1, B.BOT + B.FLOOR - 0.1)
        rim = rim.cut(E._box(x - w / 2, x + w / 2, y - l / 2, y + l / 2, B.BOT, B.TOP))
        got, want = overlap(riser, rim), rim.val().Volume()
        assert got == pytest.approx(want, rel=1e-3), f"slot at {(x, y)} breaks out of the floor: {got:.1f}/{want:.1f}"
    for side in (-1, 1):
        us = sorted(abs(x - B.CX) for x, _ in slots if (x - B.CX) * side > 0)
        assert us[0] < B.PLATE_HALF_W < us[-1], (us, B.PLATE_HALF_W)                  # one each side of the edge
        assert B.PLATE_HALF_W - us[0] == pytest.approx(B.TIE_STRADDLE) == pytest.approx(us[-1] - B.PLATE_HALF_W)
    assert {round(abs(y - B.CY), 3) for _, y in slots} == {round(B.HY - 20, 3)}       # front and back pairs
    assert B.HY - 20 + l / 2 < B.PLATE_HALF_L                                         # beside the plate, not past its ends


def test_flat_underside_for_tape(riser):
    assert riser.val().BoundingBox().zmin == pytest.approx(B.BOT)                     # nothing hangs below
    whole = overlap(riser, B._blk(-200, 200, -200, 200, 0, 0.01)) / 0.01
    on_plate = overlap(riser, B._blk(-B.PLATE_HALF_W, B.PLATE_HALF_W, -B.PLATE_HALF_L, B.PLATE_HALF_L, 0, 0.01)) / 0.01
    assert whole > 5500, f"flat underside {whole:.0f} mm2"
    assert on_plate > 2400, f"flat underside over the top plate {on_plate:.0f} mm2"


def test_halves_are_joined_at_the_front(riser):
    # with no floor under the pack, the front strip and its rib are all that join the two sides
    cut = B._blk(-0.5, 0.5, -200, 200, -1, B.RISER_H + 1)                             # a slice down the middle
    section = overlap(riser, cut)                                                     # mm3 of a 1 mm slice = mm2
    behind_stop = overlap(riser, B._blk(-0.5, 0.5, -B.PY + EPS, 200, -1, B.RISER_H + 1))
    assert behind_stop == pytest.approx(0, abs=1e-6)
    assert section > 80, f"only {section:.0f} mm2 of plastic joins the halves"


# ---------------------------------------------------------------- cables
def test_cable_gaps_at_all_four_pack_corners(riser, gate):
    parts = {"riser": riser, "gate": gate}
    stop_w = B.PACK[0] / 2 - B.CORNER
    assert B.CORNER >= 2 * B.LEAD_D
    assert B.GATE_TAB[0] / 2 <= stop_w                                                # the gate's tab leaves them open too
    assert B.RISER_H - B.LOW_H >= B.SOCKET_D, (B.RISER_H, B.LOW_H)                   # the socket passes over low parts
    for side in (-1, 1):
        u = B._span(side, stop_w + EPS, B.CH)
        # front end face: clear above the floor strip, and above the low rib right out of the front
        assert hits(B._blk(*u, -B.HY + B.WALL + EPS, -B.PY - EPS, B.FLOOR + EPS, B.RISER_H), parts) == {}, side
        assert hits(B._blk(*u, -B.HY - 10, -B.PY - EPS, B.LOW_H + EPS, B.RISER_H), parts) == {}, side
        # front, out of the pack's side: clear from the floor up, into the bay
        assert hits(B._blk(*B._span(side, B.CH - 1, B.CH + 10), -B.PY, -B.RAIL_END - EPS,
                           B.FLOOR + EPS, B.RISER_H), parts) == {}, side
        # back end face, with the gate fitted: clear over the gate's low bar, right out of the back
        assert hits(B._blk(*u, B.PY + EPS, B.HY + 10, B.LOW_H + EPS, B.RISER_H), parts) == {}, side
        # back, out of the pack's side: clear over the gate seat, into the bay
        assert hits(B._blk(*B._span(side, B.CH - 1, B.CH + B.BOSS_W + B.LEAD_D), B.RAIL_END + EPS, B.PY,
                           B.LOW_H + EPS, B.RISER_H), parts) == {}, side


def test_lead_can_run_from_the_back_to_the_front_of_a_bay(riser, gate, tray):
    # a lead-sized lane just above the tallest thing it crosses, the whole length of each side bay
    for side in (-1, 1):
        lane = B._blk(*B._span(side, B.CH + B.RAIL + EPS, B.CH + B.RAIL + B.LEAD_D), -B.HY - 5, B.HY + 5,
                      B.LOW_H + EPS, B.LOW_H + B.LEAD_D)
        assert hits(lane, {"riser": riser, "gate": gate, "tray": tray}) == {}, side


def test_socket_saddle(riser, tray):
    su, sv = B.SADDLE_AT
    top = B.FLOOR + B.SADDLE_BAR[2]
    assert top + B.SOCKET_D + 1.5 <= B.RISER_H, top                                   # socket + a strap, under the tray
    for side in (-1, 1):
        bar = B._blk(*B._span(side, su - B.SADDLE_BAR[0] / 2 + EPS, su + B.SADDLE_BAR[0] / 2 - EPS),
                     sv - B.SADDLE_BAR[1] / 2 + EPS, sv + B.SADDLE_BAR[1] / 2 - EPS, B.FLOOR + EPS, top - EPS)
        assert overlap(riser, bar) == pytest.approx(bar.val().Volume(), rel=1e-3), side
        tunnel = B._blk(*B._span(side, su - B.SADDLE_SLOT[0] / 2 + EPS, su + B.SADDLE_SLOT[0] / 2 - EPS),
                        sv - B.SADDLE_SLOT[1] / 2 + EPS, sv + B.SADDLE_SLOT[1] / 2 - EPS, -1, B.FLOOR - EPS)
        assert hits(tunnel, {"riser": riser}) == {}, side                             # the strap passes under the bar
        gap = (B.SADDLE_SLOT[0] - B.SADDLE_BAR[0]) / 2
        assert gap >= 2.0, gap
        for edge in (su - B.SADDLE_SLOT[0] / 2, su + B.SADDLE_BAR[0] / 2):            # and comes up each side of it
            up = B._blk(*B._span(side, edge + EPS, edge + gap - EPS), sv - B.SADDLE_SLOT[1] / 2 + EPS,
                        sv + B.SADDLE_SLOT[1] / 2 - EPS, -1, B.RISER_H)
            assert hits(up, {"riser": riser}) == {}, (side, edge)
        socket = E._cyl_y(B.SOCKET_D, B.CY + sv - 15, B.CY + sv + 15, B.CX + side * su, B.BOT + top + B.SOCKET_D / 2)
        assert hits(socket, {"riser": riser, "tray": tray}) == {}, side
    # the DC jack is over the -X bay, so the lead to it comes straight out of that bay's front
    jack = E.IO_PORTS["dc_jack"]
    assert B.CX - B.HX < jack[0] and jack[1] < B.CX - B.CH, jack


# ---------------------------------------------------------------- the gate
def test_gate_fits_and_clears(riser, gate, tray):
    parts = {"riser": riser, "tray": tray, "plate": B.plate_box(), "pack": B.pack_box()}
    assert hits(gate, parts) == {}
    bb = gate.val().BoundingBox()
    assert bb.zmin == pytest.approx(B.BOT + B.GATE_LIFT) and bb.zmax < B.BOT + B.PACK[2]
    assert bb.ymax + 3.0 < B.CY + B.HY, bb.ymax                                       # screw head stays under the tray
    assert bb.ymin == pytest.approx(B.CY + B.PY + B.END_SLACK)
    # it bears on both gate seats
    for side in (-1, 1):
        seat = B._blk(*B._span(side, B.CH + B.LEAD_IN + EPS, B.GATE_HALF - EPS), B.GATE_V - 0.1, B.GATE_V + 0.1,
                      B.FLOOR, B.LOW_H - EPS)
        assert overlap(riser, seat) > 0 and overlap(gate, seat) > 0, side


def test_gate_screw_and_nut(riser, gate):
    x, z = B.CX + B.GATE_SCREW_U, B.BOT + B.GATE_SCREW_Z
    y0 = B.CY + B.GATE_V
    screw = E._cyl_y(3.0, y0 + B.GATE_T - B.GATE_SCREW_L, y0 + B.GATE_T + 5, x, z)   # M3 x 12 from behind
    assert hits(screw, {"riser": riser, "gate": gate}) == {}
    grip = B.GATE_SCREW_L - B.GATE_T - B.NUT_WALL
    assert grip >= 2.4 + 0.5, f"screw goes {grip} mm past the nut's seat (nut is 2.4)"
    nut_y = (y0 - B.NUT_WALL - E.M3_NUT_H, y0 - B.NUT_WALL - EPS)
    nut = (cq.Workplane("XZ", origin=(x, nut_y[1], z)).polygon(6, B.NUT_AF / 0.8660254).extrude(nut_y[1] - nut_y[0])
           .rotate((x, 0, z), (x, 1, z), 30))                                        # flats upright, a corner down
    nb = nut.val().BoundingBox()
    assert nb.xlen == pytest.approx(B.NUT_AF, abs=0.01) and nb.zmin == pytest.approx(B.BOT + B.NUT_SEAT, abs=0.01)
    assert hits(nut, {"riser": riser}) == {}                                          # the nut has its slot
    assert nb.zmax <= B.BOT + B.LOW_H and nb.zmin >= B.BOT + 0.5, (nb.zmin - B.BOT, nb.zmax - B.BOT)
    drop = B._blk(B.GATE_SCREW_U - B.NUT_AF / 2, B.GATE_SCREW_U + B.NUT_AF / 2, B.GATE_V - B.NUT_WALL - E.M3_NUT_H,
                  B.GATE_V - B.NUT_WALL - EPS, B.GATE_SCREW_Z, B.RISER_H)
    assert hits(drop, {"riser": riser}) == {}                                         # and drops in from above
    for du in (-1, 1):                                                                # walls that stop it turning
        cheek = B._blk(*sorted((B.GATE_SCREW_U + du * (E.M3_NUT_AF / 2 + EPS), B.GATE_SCREW_U + du * (B.BOSS_W / 2 - EPS))),
                       B.GATE_V - B.NUT_WALL - E.M3_NUT_H, B.GATE_V - B.NUT_WALL, B.FLOOR, B.LOW_H - EPS)
        assert overlap(riser, cheek) == pytest.approx(cheek.val().Volume(), rel=1e-3), du
        assert (B.BOSS_W - E.M3_NUT_AF) / 2 >= 2.0
    wall = B._blk(B.CH + B.LEAD_IN + EPS, B.GATE_SCREW_U + 4, B.GATE_V - B.NUT_WALL + EPS, B.GATE_V - EPS,
                  0.1, B.LOW_H - EPS)                              # from the lead-in chamfer outwards
    wall = wall.cut(E._cyl_y(E.M3_CLEAR_D + 0.1, y0 - 10, y0 + 10, x, z))
    assert overlap(riser, wall) == pytest.approx(wall.val().Volume(), rel=1e-3)       # the nut pulls on solid plastic


def test_gate_hooked_end_is_caught_and_comes_out_sideways(riser, gate):
    hook = B._blk(-B.GATE_HALF, -B.GATE_HALF + B.KEEP, B.GATE_V, B.GATE_V + B.GATE_T, B.GATE_LIFT, B.LOW_H)
    assert overlap(gate, hook) == pytest.approx(hook.val().Volume(), rel=1e-3)        # that end of the gate
    back = hits(shifted(hook, dv=B.SLIDE + EPS), {"riser": riser})
    assert back, "nothing behind the gate's hooked end"                               # the keeper holds it
    assert hits(shifted(hook, dv=B.SLIDE - EPS), {"riser": riser}) == {}
    assert hits(shifted(hook, du=-(B.SLIDE + EPS)), {"riser": riser})                 # and it can't go further in
    # out: slide it towards the screw end until the hook is clear, then straight back
    for du in (1.0, B.KEEP / 2, B.KEEP + 1.0):
        assert hits(shifted(gate, du=du), {"riser": riser}) == {}, du
    for dv in (2.0, 8.0, 20.0):
        assert hits(shifted(gate, du=B.KEEP + 1.0, dv=dv), {"riser": riser}) == {}, dv
    assert hits(shifted(gate, dv=2.0), {"riser": riser}), "the gate pulls straight off without unhooking"


# ---------------------------------------------------------------- printing and exports
def test_prints_without_supports(riser):
    # floor down: the only overhangs are the two saddle bars (9 mm bridges) and the roof of the 3.3 mm screw hole
    area = downward_area(riser.val(), B.BOT)
    bridges = 2 * B.SADDLE_BAR[0] * B.SADDLE_SLOT[1]
    assert area < bridges + 25, f"{area:.0f} mm2 overhangs, {bridges:.0f} of it the saddle bridges"
    assert B.SADDLE_SLOT[1] <= 10.0                                                   # a short bridge
    for wall in (B.FLOOR, B.WALL, B.RAIL, B.GATE_T, B.SADDLE_BAR[2]):
        assert wall >= 1.6, wall                                                      # at least 4 lines of a 0.4 nozzle


def test_print_layout(riser, gate):
    parts = B.print_parts()
    assert [name for name, _ in parts] == ["battery_riser", "battery_gate"]
    boxes = [shp.BoundingBox() for _, shp in parts]
    for (name, shp), bb in zip(parts, boxes):
        assert bb.zmin == pytest.approx(0, abs=1e-6), name                            # on the bed
        assert max(bb.xlen, bb.ylen) < BED - 10 and bb.zlen < BED, (name, bb.xlen, bb.ylen, bb.zlen)
    assert parts[0][1].Volume() == pytest.approx(riser.val().Volume())
    assert parts[1][1].Volume() == pytest.approx(gate.val().Volume())
    assert boxes[0].zlen == pytest.approx(B.RISER_H) and boxes[1].zlen == pytest.approx(B.GATE_T)   # gate lies flat
    assert downward_area(parts[1][1], 0) == pytest.approx(0, abs=1e-6)                # the gate has no overhang at all
    assert boxes[1].ymin - boxes[0].ymax == pytest.approx(10)                         # laid apart
    both = max(b.ymax for b in boxes) - min(b.ymin for b in boxes)
    assert both < BED - 10 and max(b.xlen for b in boxes) < BED - 10, both


def test_robot_frame_export():
    bb = B.robot_frame().BoundingBox()
    # x forward = the case's -Y, y left = the case's +X, origin under the case centre on the underside
    assert (bb.xmin, bb.xmax) == pytest.approx((-(B.KEEP_V + B.RAIL), B.HY)), (bb.xmin, bb.xmax)
    assert (bb.ymin, bb.ymax) == pytest.approx((-(B.HX + B.POST[0]), B.HX + B.POST[0])), (bb.ymin, bb.ymax)
    assert (bb.zmin, bb.zmax) == pytest.approx((0, B.RISER_H), abs=1e-6), (bb.zmin, bb.zmax)
    assert len(B.robot_frame().Solids()) == 2                                         # holder and gate


def test_light_enough(riser, gate):
    grams = B.pla_grams(riser.val()) + B.pla_grams(gate.val())
    solid = (riser.val().Volume() + gate.val().Volume()) / 1000 * 1.24
    assert grams < 30, f"{grams:.1f} g by the 55% estimate"                           # the 2026-12-09 riser was 55 g
    assert solid < 55, f"{solid:.1f} g if printed solid"                              # even solid it is no heavier
