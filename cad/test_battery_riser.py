import cadquery as cq
import pytest

import battery_riser as B
import enclosure as E
from test_enclosure import overlap


@pytest.fixture(scope="module")
def riser():
    return B.riser()


def test_single_valid_solid(riser):
    assert riser.val().isValid()
    assert len(riser.solids().vals()) == 1


def test_pack_fits_channel_without_touching_walls(riser):
    assert overlap(riser, B.pack_box()) == pytest.approx(0, abs=1e-6)
    grown = B._box(B.CX - B.PACK[0] / 2 - B.PACK_CLR + 0.05, B.CX + B.PACK[0] / 2 + B.PACK_CLR - 0.05,
                   B.CY - B.PACK[1] / 2, B.CY + B.PACK[1] / 2, B.BOT + B.FLOOR + 0.05, B.TOP - 0.05)
    assert overlap(riser, grown) == pytest.approx(0, abs=1e-6)     # the clearance really is there


def test_tray_clamps_the_pack():
    pack = B.pack_box().val().BoundingBox()
    assert pack.zmax == pytest.approx(B.TOP)                      # pack top = tray underside
    assert pack.zmin - B.FOAM == pytest.approx(B.BOT + B.FLOOR)   # on the squashed foam


def test_tray_sits_flat_on_the_riser(riser):
    tray = E.jetson_tray()
    assert overlap(riser, tray) == pytest.approx(0, abs=1e-3)
    assert riser.val().BoundingBox().zmax == pytest.approx(tray.val().BoundingBox().zmin)
    # the tray's underside rests on the riser over a real area, not a line
    skin = cq.Workplane().add(tray.val()).faces("<Z").val()
    contact = B._box(B.X0 - 20, B.X1 + 20, B.Y0 - 30, B.Y1 + 30, B.TOP - 0.01, B.TOP)
    assert overlap(riser, contact) > 2000 * 0.01                  # > 2000 mm2 of support
    assert skin.Area() > 0


def test_tray_screws_down_into_the_posts(riser):
    tray = E.jetson_tray()
    for x, y in B.tray_slots():
        shank = E._cyl_z(3.0, B.TOP, B.TOP + E.FLOOR_T + 5, x, y)     # M3 through the tray's foot slot
        assert overlap(tray, shank) == pytest.approx(0, abs=1e-6), (x, y)
        hole = E._cyl_z(B.PILOT[0] - 0.1, B.TOP - B.PILOT[1] + 0.1, B.TOP, x, y)
        assert overlap(riser, hole) == pytest.approx(0, abs=1e-6), (x, y)    # pilot hole is there
        bite = E._cyl_z(3.0, B.TOP - B.PILOT[1] + 0.5, B.TOP - 0.5, x, y)
        assert overlap(riser, bite) > 0, (x, y)                              # and the thread has plastic to cut


def test_tie_slots_straddle_the_plate_edges_and_are_reachable(riser):
    slots = B.tie_slots()
    assert len(slots) == 8
    for x, y in slots:
        w, l = B.TIE_SLOT
        through = B._box(x - w / 2 + 0.05, x + w / 2 - 0.05, y - l / 2 + 0.05, y + l / 2 - 0.05, B.BOT - 1, B.TOP)
        assert overlap(riser, through) == pytest.approx(0, abs=1e-6), (x, y)     # through the floor, open above
    for side in (-1, 1):
        xs = sorted(abs(x - B.CX) for x, _ in slots if (x - B.CX) * side > 0)
        assert xs[0] < B.PLATE_HALF_W < xs[-1]                                  # one each side of the edge


def test_flat_underside_for_tape(riser):
    skin = B._box(B.X0 - 20, B.X1 + 20, B.Y0 - 40, B.Y1 + 40, B.BOT, B.BOT + 0.01)
    assert overlap(riser, skin) / 0.01 > 8000                     # mm2 of flat face on the plate


def test_back_stop_behind_the_pack_with_a_cable_gap(riser):
    behind = B._box(B.CH_X[0], B.CH_X[1], B.CY + B.PACK[1] / 2, B.CY + B.PACK[1] / 2 + 3,
                    B.BOT + B.FLOOR, B.BOT + B.FLOOR + B.FOAM + B.STOP_H)
    assert overlap(riser, behind) > 0                             # something stops it
    gap = B._box(B.CX - B.STOP_GAP / 2 + 0.1, B.CX + B.STOP_GAP / 2 - 0.1, B.CY + B.PACK[1] / 2 - 1,
                 B.CY + B.PACK[1] / 2 + 5, B.BOT + B.FLOOR + 0.1, B.TOP)
    assert overlap(riser, gap) == pytest.approx(0, abs=1e-6)      # room for the plug or cable


def test_front_end_open_for_the_pack_to_slide_out(riser):
    path = B._box(B.CH_X[0] + 0.05, B.CH_X[1] - 0.05, B.Y0 - 40, B.CY,
                  B.BOT + B.FLOOR + 0.05, B.TOP - 0.05)
    assert overlap(riser, path) == pytest.approx(0, abs=1e-6)


def test_jetson_clears_the_riser(riser):
    for part in E.jetson_dummy():
        assert overlap(riser, part) == pytest.approx(0, abs=1e-6)


def test_light_enough(riser):
    assert riser.val().Volume() < 90_000                          # mm3: about 60 g printed at most
