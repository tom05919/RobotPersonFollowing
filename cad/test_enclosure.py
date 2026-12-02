import math

import cadquery as cq
import pytest

import enclosure as E



def overlap(a, b):
    """Volume shared by two shapes (Workplane / Shape / list of Solids)."""
    def shp(x):
        if isinstance(x, list):
            return cq.Compound.makeCompound(x)
        return x.val() if isinstance(x, cq.Workplane) else x
    return shp(a).intersect(shp(b)).Volume()


@pytest.fixture(scope="module")
def cam():
    return E.camera_model_solids()


@pytest.fixture(scope="module")
def front():
    return E.camera_front()


@pytest.fixture(scope="module")
def back():
    return E.camera_back()


def test_parts_are_single_valid_solids(front, back):
    for part in (front, back, E.stand()):
        assert part.val().isValid()
        assert len(part.solids().vals()) == 1


def test_camera_clears_enclosure(cam, front, back):
    # the board's own corners touch nothing: 0.5 mm edge clearance, standoffs on pads
    assert overlap(cam, front) < 1.0
    assert overlap(cam, back) < 1.0


def test_lens_hole_clears_lens():
    assert E.LENS_HOLE_D / 2 > E.LENS_R + 0.4
    assert E.PLATE_IN_Y > E.LENS_HOLDER_TOP          # plate sits past holder + lock screw


def test_board_is_clamped(front, back):
    # standoffs end on the PCB front face, posts on its back face
    pcb = E._box(-E.PCB / 2, E.PCB / 2, -E.PCB_T / 2 - 0.05, E.PCB_T / 2 + 0.05, -E.PCB / 2, E.PCB / 2)
    assert overlap(pcb, front) > 0          # contacts (within 0.05)
    assert overlap(pcb, back) > 0
    assert E.BACK_IN_Y < -E.BACK_PARTS - 5  # >= 5 mm for the plugs behind the connectors


def test_lens_height():
    # lens axis passes through the camera-local origin
    p = (E.camera_pose() * cq.Location(cq.Vector(0, 0, 0))).toTuple()[0]
    assert p[2] == pytest.approx(E.LENS_HEIGHT, abs=1e-6)


@pytest.mark.parametrize("tilt", [-35, -20, -10, 0, 10, 20])
def test_tilt_range_clear(front, back, tilt):
    loc = E.camera_pose(tilt)
    st = E.stand()
    for part in (front, back):
        assert overlap(part.val().moved(loc), st) < 0.5, f"collides at {tilt} deg"


def test_tilt_bolt_aligned(front):
    _, py, pz = E.pivot_world()
    lx, ly, lz = E.PIVOT_LOCAL
    p = (E.camera_pose(-25) * cq.Location(cq.Vector(lx, ly, lz))).toTuple()[0]
    assert p == pytest.approx((0, py, pz), abs=1e-6)


# ---------------------------------------------------------------- Jetson case
@pytest.fixture(scope="module")
def tray():
    return E.jetson_tray()


@pytest.fixture(scope="module")
def lid():
    return E.jetson_lid()


def test_jetson_parts_valid(tray, lid):
    for part in (tray, lid):
        assert part.val().isValid()
        assert len(part.solids().vals()) == 1


def test_base_posts_on_holes(tray):
    # each stock-base support post is under a mounting hole and ends exactly at the base underside
    for x, y in E.J_HOLES:
        disc = E._cyl_z(E.BASE_POST_D - 0.5, E.BASE_BOT - 0.5, E.BASE_BOT - 0.1, x, y)
        assert overlap(disc, tray) == pytest.approx(disc.val().Volume(), rel=1e-3)
        assert overlap(E._cyl_z(E.BASE_POST_D + 4, E.BASE_BOT, E.BASE_BOT + 3, x, y), tray) == 0


def test_lid_pegs_rest_on_stock_screws(lid):
    for x, y in E.J_HOLES:
        disc = E._cyl_z(E.PEG_D - 0.5, E.SCREW_TOP + 0.1, E.SCREW_TOP + 0.5, x, y)
        assert overlap(disc, lid) == pytest.approx(disc.val().Volume(), rel=1e-3)
        assert overlap(E._cyl_z(E.PEG_D + 2, E.SCREW_TOP - 2, E.SCREW_TOP, x, y), lid) == 0


def test_devkit_fits(tray, lid):
    for part in E.jetson_dummy():
        assert overlap(part, tray) < 0.01, part.val().BoundingBox().center
        assert overlap(part, lid) < 0.01, part.val().BoundingBox().center


def test_ports_reachable(tray, lid):
    # a plug-sized box in front of every I/O connector clears the tray wall and the lid skirt
    for name, (x0, x1, h, _) in E.IO_PORTS.items():
        plug = E._box(x0 - 0.3, x1 + 0.3, -40, E.PORT_FACE_Y, E.PCB_TOP + 0.2, E.PCB_TOP + h + 0.4)
        assert overlap(plug, tray) == 0, name
        assert overlap(plug, lid) == 0, name


# ---- against the MakerWorld case that was printed and tested on a real kit
REF_CASE = E.HERE.parent / "vendor" / "ref_cases" / "makerworld_3445740" / "jetson_orin_nano_case.step"
needs_ref = pytest.mark.skipif(not REF_CASE.exists(), reason="reference case STEP not downloaded")


@pytest.fixture(scope="module")
def ref():
    tray_ref, lid_ref = cq.importers.importStep(str(REF_CASE)).solids().vals()
    return tray_ref, lid_ref


@needs_ref
def test_kit_space_no_tighter_than_reference(ref, tray, lid):
    # the space the kit occupied in the proven case: our parts may not take any more of it
    kit_space = E._box(-6.25, 98.25, -17.3, 72.75, E.BASE_BOT, E.FAN_TOP)
    tray_ref, lid_ref = ref
    assert overlap(tray, kit_space) <= overlap(tray_ref, kit_space) + 0.5
    assert overlap(lid, kit_space) <= overlap(lid_ref, kit_space) + 0.5


@needs_ref
def test_port_openings_no_smaller_than_reference(ref, tray, lid):
    tray_ref, lid_ref = ref
    for x0, x1, zb in E.PORT_WINDOWS:
        opening = E._box(x0 + 0.2, x1 - 0.2, -23, -17.3, E.BASE_BOT + 0.1, zb - 0.1)
        assert overlap(opening, tray_ref) + overlap(opening, lid_ref) == 0   # it is open in the reference
        assert overlap(opening, tray) == 0 and overlap(opening, lid) == 0


@needs_ref
def test_posts_pegs_grille_where_reference_has_them(ref):
    tray_ref, lid_ref = ref
    for x, y in E.J_HOLES:
        assert overlap(E._cyl_z(5.0, E.BASE_BOT - 1, E.BASE_BOT - 0.1, x, y), tray_ref) > 15
        assert overlap(E._cyl_z(4.0, E.SCREW_TOP + 0.1, E.SCREW_TOP + 1, x, y), lid_ref) > 10
    # reference grille is open over our fan centre
    core = E._cyl_z(20.0, E.LID_UNDER + 0.2, E.LID_UNDER + 1.8, *E.FAN_CENTER)
    assert overlap(core, lid_ref) < 0.6 * core.val().Volume()

def test_fan_grille_open(lid):
    # at least half the fan disc is open to the air
    disc = E._cyl_z(E.FAN_D, E.LID_UNDER, E.LID_TOP, *E.FAN_CENTER)
    assert overlap(disc, lid) < 0.5 * disc.val().Volume()


def test_stand_clear_of_fan_and_on_lid(lid):
    st = E.stand().val().moved(E.stand_mount())
    fan_zone = E._cyl_z(E.GRILLE_D + 2, E.LID_TOP - 1, E.LID_TOP + 30, *E.FAN_CENTER)
    assert overlap(st, fan_zone) == 0
    assert overlap(st, lid) < 0.01                       # sits on top, no interpenetration
    bb = st.BoundingBox()
    assert bb.zmin == pytest.approx(E.LID_TOP, abs=1e-6)
    # every stand bolt lands on lid material (with nut boss) under it
    for x, y in E._stand_bolts_board():
        ring = E._cyl_z(9.0, E.LID_UNDER - 2.5, E.LID_UNDER - 0.5, x, y).cut(E._cyl_z(7.0, 0, 100, x, y))
        assert overlap(ring, lid) == pytest.approx(ring.val().Volume(), rel=1e-3)


def test_lens_127mm_above_lid():
    cam = E.stand_mount() * E.camera_pose(0)
    p = (cam * cq.Location(cq.Vector(0, 0, 0))).toTuple()[0]
    assert p[2] - E.LID_TOP == pytest.approx(127.0, abs=1e-6)


def test_assembly_no_collisions():
    parts = {n: s for n, s, _ in E.assembly_parts(-10)}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert overlap(parts[a], parts[b]) < 0.5, (a, b)


def test_parts_fit_bed():
    for name, shp in E.print_parts().items():
        bb = shp.BoundingBox()
        assert max(bb.xlen, bb.ylen) < 250 and bb.zlen < 250, name


def test_plate_layout_fits_256_bed_without_overlap():
    boxes = {n: s.BoundingBox() for n, s in E.plate_parts().items()}
    for n, b in boxes.items():
        assert 0 < b.xmin and b.xmax < 256 and 0 < b.ymin and b.ymax < 256, n
        assert b.zmin == pytest.approx(0, abs=1e-6), n
    names = list(boxes)
    for i, a in enumerate(names):
        for c in names[i + 1:]:
            A, B = boxes[a], boxes[c]
            apart = A.xmax + 3 < B.xmin or B.xmax + 3 < A.xmin or A.ymax + 3 < B.ymin or B.ymax + 3 < A.ymin
            assert apart, (a, c)


def test_3mf_roundtrip(tmp_path):
    import xml.etree.ElementTree as ET
    import zipfile
    shp = E.camera_back().val()
    p = tmp_path / "t.3mf"
    E.write_3mf(p, [("camera_back", shp)])
    with zipfile.ZipFile(p) as z:
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    obj = root.find("m:resources/m:object", ns)
    assert obj.get("name") == "camera_back" and root.get("unit") == "millimeter"
    vs = [(float(v.get("x")), float(v.get("y")), float(v.get("z"))) for v in obj.iter(f"{{{ns['m']}}}vertex")]
    tris = [(int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))) for t in obj.iter(f"{{{ns['m']}}}triangle")]
    # closed, consistently wound mesh: every edge appears once in each direction; volume matches the solid
    edges = {}
    for a, b, c in tris:
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    assert all(edges.get((b, a)) == 1 for (a, b) in edges)
    vol = sum((vs[a][0] * (vs[b][1] * vs[c][2] - vs[b][2] * vs[c][1])
               - vs[a][1] * (vs[b][0] * vs[c][2] - vs[b][2] * vs[c][0])
               + vs[a][2] * (vs[b][0] * vs[c][1] - vs[b][1] * vs[c][0])) for a, b, c in tris) / 6
    assert vol == pytest.approx(shp.Volume(), rel=0.01)


def test_camera_parts_unchanged():
    # the camera holder and stand were signed off; case edits must not move them
    assert E.camera_front().val().Volume() == pytest.approx(8589.8, abs=0.5)
    assert E.camera_back().val().Volume() == pytest.approx(8754.1, abs=0.5)
    assert E.stand().val().Volume() == pytest.approx(21665.6, abs=0.5)
