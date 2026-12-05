"""Fit checks for the LD19 bracket, against LDROBOT's own 3D model of the sensor."""
import math
import sys
from pathlib import Path

import cadquery as cq
import pytest

import enclosure as E
import lidar_mount as L
from test_enclosure import overlap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jetson"))
import geometry  # noqa: E402  camera field of view (placeholder until measured)


@pytest.fixture(scope="module")
def stack():
    parts = {name: shp for name, shp, _ in E.assembly_parts()}
    parts["jetson"] = [d.val() for d in E.jetson_dummy()]
    return parts


@pytest.fixture(scope="module")
def bracket():
    return L.bracket()


@pytest.fixture(scope="module")
def sensor():
    return L.ld19_model()


def test_model_is_the_one_measured(sensor):
    """The constants in lidar_mount.py come from this STEP; fail loudly if it changes."""
    bb = sensor.BoundingBox()
    x, y, z = L.SENSOR_AT
    assert len(sensor.Solids()) == 7
    assert (bb.xmin - x, bb.xmax - x) == pytest.approx((-27.0, 27.0), abs=0.01)
    assert (bb.ymin - y, bb.ymax - y) == pytest.approx((-27.0, L.HOUSING_HALF), abs=0.01)
    assert (bb.zmin - z, bb.zmax - z) == pytest.approx((L.LD19_BOTTOM_Z, L.LD19_TOP_Z), abs=0.01)


def test_bracket_is_one_valid_solid(bracket):
    assert bracket.val().isValid()
    assert len(bracket.solids().vals()) == 1


def test_sensor_and_bracket_do_not_intersect(bracket, sensor):
    for i, s in enumerate(sensor.Solids()):
        assert overlap(bracket, s) < 0.001, f"sensor solid {i}"


def test_sensor_sits_flat_on_the_shelf(bracket, sensor):
    assert sensor.BoundingBox().zmin == pytest.approx(L.SHELF_TOP, abs=0.01)  # bbox slack
    # its bottom face touches the shelf over most of its area
    skin = E._box(L.SENSOR_AT[0] - 30, L.SENSOR_AT[0] + 30, L.SENSOR_AT[1] - 30, L.SENSOR_AT[1] + 30,
                  L.SHELF_TOP, L.SHELF_TOP + 0.05)
    contact = overlap(skin, sensor) / 0.05
    under = overlap(E._box(L.SENSOR_AT[0] - 30, L.SENSOR_AT[0] + 30, L.SENSOR_AT[1] - 30,
                           L.SENSOR_AT[1] + 30, L.SHELF_TOP - 0.05, L.SHELF_TOP), bracket) / 0.05
    assert contact > 1000                               # mm^2 of the sensor's flat bottom
    assert under > 0.9 * contact - 150                  # and the shelf is under it (less the cable slot)


def test_pegs_sit_in_the_ear_recesses_and_bolts_pass(bracket, sensor):
    for x, y in L.ear_holes_board():
        # peg reaches into the recess, and stays clear of it (tested above)
        peg_top = cq.Workplane("XY", origin=(x, y, L.SHELF_TOP + 0.3)).circle(1.5).extrude(0.5)
        assert overlap(peg_top, bracket) > 0
        # an M2.5 bolt down from the ear's top through the shelf touches neither part
        bolt = E._cyl_z(2.4, L.FLANGE_TOP - 1, L.SENSOR_AT[2] + L.EAR_TOP_Z + 0.5, x, y)
        assert overlap(bolt, bracket) < 0.001
        for s in sensor.Solids():
            assert overlap(bolt, s) < 0.001
        # the bolt head sits on the ear's top face, clear of the housing
        head = E._cyl_z(4.5, L.SENSOR_AT[2] + L.EAR_TOP_Z + 0.01, L.SENSOR_AT[2] + L.EAR_TOP_Z + 2.5, x, y)
        for s in sensor.Solids():
            assert overlap(head, s) < 0.001


def test_nut_traps_are_open_underneath(stack):
    """Nuts go in from below: nothing of the robot is under the three ears."""
    for x, y in L.ear_holes_board():
        assert y < E.OUT_Y[0] - 5                       # in front of the case's lid
        under = E._cyl_z(8, E.FLOOR_BOT - 30, L.FLANGE_TOP, x, y)
        for name, shp in stack.items():
            assert overlap(under, shp) < 0.001, name


def test_sensor_and_bracket_touch_nothing_on_the_robot(stack, bracket, sensor):
    for name, shp in stack.items():
        assert overlap(bracket, shp) < 0.01, name
        assert overlap(sensor, shp) < 0.01, name


def test_connector_plug_has_room(stack, bracket, sensor):
    plug = L.plug_dummy()
    assert overlap(plug, bracket) < 0.001
    for name, shp in stack.items():
        assert overlap(plug, shp) < 0.001, name
    # the plug's back end still has a few mm before the stand's gusset
    bb = plug.val().BoundingBox()
    assert L.gusset_front_y(bb.zmin) - bb.ymax >= 3.5
    # and the cable slot is right behind the connector, as wide as the plug
    slot = E._box(bb.xmin, bb.xmax, bb.ymin + 1, bb.ymin + 8, L.FLANGE_TOP - 0.5, L.SHELF_TOP + 0.5)
    assert overlap(slot, bracket) < 0.001


@pytest.mark.parametrize("tilt", [-30, -20, -10, 0, 15])
def test_camera_tilt_range_clears_sensor(sensor, tilt):
    cam = E.stand_mount() * E.camera_pose(tilt)
    bb = sensor.BoundingBox()                           # the sensor's whole box, to be safe
    box = E._box(bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax)
    for part in (E.camera_front(), E.camera_back()):
        assert overlap(part.val().moved(cam), box) < 0.01


def test_saddle_sits_on_the_flange_and_shares_its_bolts(bracket):
    bb = bracket.val().BoundingBox()
    assert bb.zmin == pytest.approx(L.FLANGE_TOP)
    stand_bolts = E._stand_bolts_board()
    for x, y in L.front_bolts():
        assert any(math.dist((x, y), b) < 1e-6 for b in stand_bolts)
        hole = E._cyl_z(E.M3_CLEAR_D - 0.2, L.FLANGE_TOP - 1, L.SHELF_TOP + 1, x, y)
        assert overlap(hole, bracket) < 0.01            # the bolt passes
    flange = E._box(E.STAND_AT[0] - E.BASE_X, E.STAND_AT[0] + E.BASE_X,
                    L.STAND_FRONT_Y, E.STAND_AT[1] + E.BASE_Y, L.FLANGE_TOP - 0.05, L.FLANGE_TOP + 0.05)
    assert overlap(flange, bracket) / 0.05 > 200       # mm^2 of contact


def test_usb_plugs_fit_under_the_shelf():
    tallest_port = max(h for _, _, h, _ in E.IO_PORTS.values()) + E.PCB_TOP
    plug_overmold = 5.0                                 # a plug's body is taller than the socket
    assert L.FLANGE_TOP - (tallest_port + plug_overmold) > 10


def test_scan_plane_clears_everything_but_the_post():
    _, _, z = L.lidar_pose()
    assert z > L.FLANGE_TOP + E.GUSSET_H + 3           # gussets stay under the scan (GUESS SCAN_Z)
    cam_bottom = min(p.val().moved(E.stand_mount() * E.camera_pose(-30)).BoundingBox().zmin
                     for p in (E.camera_front(), E.camera_back()))
    assert cam_bottom > z + 20                          # the camera stays above it, even aimed down
    # nothing of the bracket rises near the turret's window
    assert L.bracket().val().BoundingBox().zmax < L.SENSOR_AT[2] + 21.8


def test_blind_wedge_is_behind_and_small():
    assert L.blind_wedge_deg() < 40


def test_sensor_is_out_of_the_cameras_view(sensor):
    """The lowest ray in the picture (camera aimed 10 deg down, the assembly's
    default; 16:9 with geometry.py's placeholder field of view) passes above
    every point of the sensor."""
    hfov = math.radians(geometry.HFOV_DEG)
    vfov = 2 * math.atan(math.tan(hfov / 2) * 9 / 16)
    lens = E.stand_mount() * E.camera_pose(-10.0) * cq.Location(cq.Vector(0, E.PLATE_OUT_Y, 0))
    (lx, ly, lz), _ = lens.toTuple()
    verts, _ = sensor.tessellate(0.5, 0.5)
    shallowest = min(math.degrees(math.atan2(lz - p.z, ly - p.y)) for p in verts if p.y < ly)
    lowest_ray = 10 + math.degrees(vfov) / 2
    assert shallowest > lowest_ray + 5


def test_bracket_is_light():
    assert L.mass_g() < 25
