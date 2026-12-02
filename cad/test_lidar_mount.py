"""Fit checks for the LD19 bracket, for both published sensor sizes."""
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

VARIANTS = list(L.LD19_VARIANTS)


@pytest.fixture(scope="module")
def stack():
    parts = {name: shp for name, shp, _ in E.assembly_parts()}
    parts["jetson"] = [d.val() for d in E.jetson_dummy()]
    return parts


@pytest.fixture(scope="module", params=VARIANTS)
def variant(request):
    return request.param


@pytest.fixture(scope="module")
def bracket(variant):
    return L.bracket(variant)


def test_bracket_is_one_valid_solid(bracket):
    assert bracket.val().isValid()
    assert len(bracket.solids().vals()) == 1


def test_bracket_and_sensor_touch_nothing(stack, bracket, variant):
    body = L.lidar_dummy(variant)
    for name, shp in stack.items():
        assert overlap(bracket, shp) < 0.01, name
        assert overlap(body, shp) < 0.01, name
    assert overlap(bracket, body) < 0.01


@pytest.mark.parametrize("tilt", [-30, -20, -10, 0, 15])
def test_camera_tilt_range_clears_sensor(variant, tilt):
    cam = E.stand_mount() * E.camera_pose(tilt)
    for part in (E.camera_front(), E.camera_back()):
        assert overlap(part.val().moved(cam), L.lidar_dummy(variant)) < 0.01


def test_saddle_sits_on_the_flange_and_shares_its_bolts(bracket):
    bb = bracket.val().BoundingBox()
    assert bb.zmin == pytest.approx(L.FLANGE_TOP)
    stand_bolts = E._stand_bolts_board()
    for x, y in L.front_bolts():
        assert any(math.dist((x, y), b) < 1e-6 for b in stand_bolts)
        hole = E._cyl_z(E.M3_CLEAR_D - 0.2, L.FLANGE_TOP - 1, L.FLANGE_TOP + L.PLATE_T + 1, x, y)
        assert overlap(hole, bracket) < 0.01            # the bolt passes
    # it rests on the flange's top face over a real area, not an edge
    flange = E._box(E.STAND_AT[0] - E.BASE_X, E.STAND_AT[0] + E.BASE_X,
                    L.STAND_FRONT_Y, E.STAND_AT[1] + E.BASE_Y, L.FLANGE_TOP - 0.05, L.FLANGE_TOP + 0.05)
    assert overlap(flange, bracket) / 0.05 > 200       # mm^2 of contact


def test_usb_plugs_fit_under_the_shelf():
    tallest_port = max(h for _, _, h, _ in E.IO_PORTS.values()) + E.PCB_TOP
    plug_overmold = 5.0                                 # a plug's body is taller than the socket
    assert L.FLANGE_TOP - (tallest_port + plug_overmold) > 10


def test_scan_plane_clears_everything_but_the_post(variant):
    (_, _, z), yaw = L.lidar_pose(variant)
    assert yaw == 0
    gusset_top = L.FLANGE_TOP + E.GUSSET_H
    assert z > gusset_top + 3                           # gussets stay under the scan (GUESS scan_z)
    cam_bottom = min(p.val().moved(E.stand_mount() * E.camera_pose(-30)).BoundingBox().zmin
                     for p in (E.camera_front(), E.camera_back()))
    assert cam_bottom > z + 20                          # the camera stays above it, even aimed down
    assert z - L.FLANGE_TOP < L.body_box(variant)[5] - L.FLANGE_TOP  # plane inside the body's height


def test_blind_wedge_is_behind_and_small(variant):
    assert L.blind_wedge_deg(variant) < 50


def test_sensor_is_out_of_the_cameras_view(variant):
    """The lowest ray in the picture (camera aimed 10 deg down, the assembly's
    default; 16:9 with geometry.py's placeholder field of view) passes above
    the sensor's front top edge."""
    hfov = math.radians(geometry.HFOV_DEG)
    vfov = 2 * math.atan(math.tan(hfov / 2) * 9 / 16)
    lens = E.stand_mount() * E.camera_pose(-10.0) * cq.Location(cq.Vector(0, E.PLATE_OUT_Y, 0))
    (lx, ly, lz), _ = lens.toTuple()
    x0, x1, y0, y1, z0, z1 = L.body_box(variant)
    below = math.degrees(math.atan2(lz - z1, ly - y0))  # looking -Y
    lowest_ray = 10 + math.degrees(vfov) / 2
    assert below > lowest_ray + 5


def test_bracket_is_light(variant):
    assert L.mass_g(variant) < 25
