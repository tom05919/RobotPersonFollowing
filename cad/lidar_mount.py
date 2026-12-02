"""LD19 LiDAR bracket: holds the sensor low, just in front of the camera mast.

Run:  cad/.venv/bin/python cad/lidar_mount.py      -> cad/out/lidar_bracket_<variant>.stl/.step/.3mf + previews
Test: cad/.venv/bin/python -m pytest cad -q

Same frame as enclosure.py: mm, the Jetson dev-kit board frame, lid top at
z = enclosure.LID_TOP, the camera (and the robot's front) looks along -Y.

The bracket is one printed part. Its back end is a saddle that sits on the
front half of the camera stand's base flange and shares the stand's two front
M3 bolts (4 mm longer bolts, nothing else changes: the stand, lid and camera
keep their positions). Its front end is a shelf that reaches forward over the
Jetson's port edge, so the sensor sits low, on the robot's centre line, with
the mast straight behind it. The mast is the only thing in the scan plane, so
its blind wedge points straight back (the plan's "mast's blind wedge pointing
backward"). The shelf is 4 mm plus side rails, about 140 Hz on its own
(well above the 6-19 Hz shakes the payload had), and the USB plugs fit under it.

THE LD19 HAS NOT BEEN MEASURED. Vendors disagree on its size, so the bracket
is built for both published sizes (LD19_VARIANTS). Every number marked GUESS
must be measured on the unit before printing for real; see
docs/2026-12-02-lidar-mount-power-speed.md for the checklist.
"""
import math
from pathlib import Path

import cadquery as cq

import enclosure as E

OUT = Path(__file__).parent / "out"

# ---------------------------------------------------------------- the sensor
# length runs along the sensor's own 0 deg axis (its front, the arrow on the
# case), width across it, height from the bottom face to the top.
#   v26: LDROBOT LD19 datasheet v2.6 (2022-08-06), "54*46.29*34.80 (L*W*H)".
#   v25: datasheet v2.5 (DFRobot copy), Elecrow v1.0 and Waveshare, "38.59*38.59*33.50".
# GUESS: that v2.6's 54 mm runs along the front axis (the datasheet's L*W
# order suggests it; the drawing wasn't readable).
# scan_z: height of the scan plane (the ranging unit's optical centre) above
# the sensor's bottom face. GUESS for both: not in any datasheet's text.
LD19_VARIANTS = {
    "v26": dict(length=54.0, width=46.29, height=34.80, scan_z=26.0),
    "v25": dict(length=38.59, width=38.59, height=33.50, scan_z=25.0),
}
LD19_MASS_G = 47.0          # all datasheets, without its cable
BODY_CLR = 0.3              # each side, between the body and the rails

# ---------------------------------------------------------------- the bracket
PLATE_T = 4.0               # shelf + saddle thickness
RAIL_T = 3.0                # side rails that locate the body (and stiffen the shelf)
RAIL_H = 6.0                # GUESS: kept below the optical window; check on the unit
CORNER_STOP = 6.0           # front/back stops at the rail ends, this long across
SIDE_MARGIN = 2.0           # shelf past the rails
FRONT_LIP = 9.0             # shelf in front of the body, carries the FRONT arrow
GUSSET_CLEAR = 2.0          # body back face to the stand's front gusset, at the shelf top
SADDLE_EAR = 6.0            # saddle past each bolt in x
SADDLE_BACK = 5.0           # saddle behind the bolt centres in y
POST_CLR = 0.5              # around the stand's post and gusset
ARROW_DEPTH = 0.8
# set screws that pinch the body against the far rail (until the real hole
# pattern is known): M3 x 8 set screw + nut trapped in the +x rail
SET_SCREW_D = E.M3_CLEAR_D
SET_SCREW_Z = 3.0           # above the shelf top
# radial slots in the shelf for screws into the sensor's bottom holes. GUESS:
# the holes' pattern isn't in any datasheet's text, so the slots cover any
# M2.5 hole on the axes and diagonals between these radii.
SLOT_W = 2.8                # M2.5 clearance
SLOT_R = (7.0, None)        # None = up to 3 mm inside the body's smaller half-size
# cable ties for the LiDAR cable and the camera cable (strain relief)
TIE_SLOT = (4.5, 2.4)       # along y, along x

PETG_G_PER_CM3 = 1.27
PRINT_FILL = 0.55           # 3 walls + 20 % infill on a part this thin: about half solid

# stand geometry in the board frame (the stand is rotated 180 deg on the lid)
STAND_X = E.STAND_AT[0]
FLANGE_TOP = E.LID_TOP + E.BASE_T
STAND_FRONT_Y = E.STAND_AT[1] - E.BASE_Y            # flange's front edge
POST_FRONT_Y = E.STAND_AT[1] - E.POST_Y             # post's front face
SIDE_GUSSET_FRONT_Y = E.STAND_AT[1] - E.GUSSET_T / 2


def front_bolts():
    """The stand's two front M3 bolts (board frame), shared by the saddle."""
    bolts = sorted(E._stand_bolts_board(), key=lambda p: (p[1], p[0]))
    return sorted(bolts[:2])


def gusset_front_y(z):
    """y of the stand's front gusset's sloping edge at height z (board frame)."""
    h = z - FLANGE_TOP
    frac = min(max(h / E.GUSSET_H, 0.0), 1.0)
    return POST_FRONT_Y - (E.BASE_Y - E.POST_Y) * (1 - frac)


def body_box(variant):
    """(x0, x1, y0, y1, z0, z1) of the sensor's body on the bracket. Its front
    faces -Y, the robot's front."""
    v = LD19_VARIANTS[variant]
    z0 = FLANGE_TOP + PLATE_T
    y1 = gusset_front_y(z0) - GUSSET_CLEAR
    y0 = y1 - v["length"]
    return (STAND_X - v["width"] / 2, STAND_X + v["width"] / 2, y0, y1, z0, z0 + v["height"])


def lidar_pose(variant):
    """Where the scan's origin is, for the LiDAR code (W1): (x, y, z) in mm in the
    board frame, and the mount yaw in degrees (0 = the sensor's 0 deg points to
    the robot's front). Origin = the body's centre at the scan plane (GUESS:
    the datasheet puts it at the ranging unit's centre of rotation)."""
    x0, x1, y0, y1, z0, _ = body_box(variant)
    return ((x0 + x1) / 2, (y0 + y1) / 2, z0 + LD19_VARIANTS[variant]["scan_z"]), 0.0


def lidar_dummy(variant):
    x0, x1, y0, y1, z0, z1 = body_box(variant)
    return E._box(x0, x1, y0, y1, z0, z1)


def _shelf_x(variant):
    x0, x1, *_ = body_box(variant)
    half = (x1 - x0) / 2 + BODY_CLR + RAIL_T + SIDE_MARGIN
    return STAND_X - half, STAND_X + half


def bracket(variant="v26"):
    v = LD19_VARIANTS[variant]
    bx0, bx1, by0, by1, bz0, _ = body_box(variant)
    z0, z1 = FLANGE_TOP, FLANGE_TOP + PLATE_T
    (b0x, b0y), (b1x, b1y) = front_bolts()
    # saddle on the flange: bolt to bolt, from the flange's front edge back past the bolts
    saddle_back = min(b0y + SADDLE_BACK, SIDE_GUSSET_FRONT_Y - POST_CLR)
    part = E._box(b0x - SADDLE_EAR, b1x + SADDLE_EAR, STAND_FRONT_Y, saddle_back, z0, z1)
    # shelf: from the lip in front of the body back onto the saddle
    sx0, sx1 = _shelf_x(variant)
    part = part.union(E._box(sx0, sx1, by0 - FRONT_LIP, STAND_FRONT_Y + 0.1, z0, z1))
    # side rails, full body length plus the corner stops
    rx_in = (bx1 - bx0) / 2 + BODY_CLR
    for s in (-1, 1):
        xa, xb = sorted((STAND_X + s * rx_in, STAND_X + s * (rx_in + RAIL_T)))
        part = part.union(E._box(xa, xb, by0 - BODY_CLR - RAIL_T, by1 + BODY_CLR + RAIL_T,
                                 z1 - 0.1, z1 + RAIL_H))
        # corner stops at both ends (the middle of the front and back stays open
        # for the connector, wherever it turns out to be)
        xc0, xc1 = sorted((STAND_X + s * (rx_in - CORNER_STOP), STAND_X + s * (rx_in + 0.01)))
        for ya, yb in ((by0 - BODY_CLR - RAIL_T, by0 - BODY_CLR), (by1 + BODY_CLR, by1 + BODY_CLR + RAIL_T)):
            part = part.union(E._box(xc0, xc1, ya, yb, z1 - 0.1, z1 + RAIL_H))
    # set screws through the +x rail, nut traps in it
    for yc in (by0 + v["length"] / 4, by1 - v["length"] / 4):
        xr = STAND_X + rx_in
        part = part.cut(E._cyl_x(SET_SCREW_D, xr - 1, xr + RAIL_T + 1, yc, z1 + SET_SCREW_Z))
        nut = (cq.Workplane("YZ", origin=(xr + RAIL_T / 2 - E.M3_NUT_H / 2, 0, 0)).moveTo(yc, z1 + SET_SCREW_Z)
               .polygon(6, E.M3_NUT_AF / 0.8660254).extrude(E.M3_NUT_H))
        part = part.cut(nut)
        # the nut drops in from the top
        part = part.cut(E._box(xr + RAIL_T / 2 - E.M3_NUT_H / 2, xr + RAIL_T / 2 + E.M3_NUT_H / 2,
                               yc - E.M3_NUT_AF / 2, yc + E.M3_NUT_AF / 2, z1 + SET_SCREW_Z, z1 + RAIL_H + 1))
    # clear the stand: its post, the front gusset, the side gussets
    part = part.cut(E._box(STAND_X - E.POST_X - POST_CLR, STAND_X + E.POST_X + POST_CLR,
                           POST_FRONT_Y - POST_CLR, saddle_back + 1, z0 - 1, z1 + RAIL_H + 1))
    part = part.cut(E._box(STAND_X - E.GUSSET_T / 2 - POST_CLR, STAND_X + E.GUSSET_T / 2 + POST_CLR,
                           STAND_FRONT_Y - 1, POST_FRONT_Y, z0 - 1, z1 + 1))
    # shared stand bolts
    for x, y in front_bolts():
        part = part.cut(E._cyl_z(E.M3_CLEAR_D, z0 - 1, z1 + 1, x, y))
    # radial slots for M2.5 screws into the sensor's bottom (GUESS pattern)
    r0 = SLOT_R[0]
    r1 = SLOT_R[1] or min(v["length"], v["width"]) / 2 - 3.0
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    for k in range(8):
        a = math.radians(45 * k)
        mid = (r0 + r1) / 2
        slot = (cq.Workplane("XY", origin=(cx + mid * math.cos(a), cy + mid * math.sin(a), z0 - 1))
                .slot2D(r1 - r0 + SLOT_W, SLOT_W, 45 * k).extrude(PLATE_T + 2))
        part = part.cut(slot)
    # cable-tie slots: a pair on each saddle ear (camera cable, LiDAR cable)
    for xe in (b0x - SADDLE_EAR / 2 - 1.0, b1x + SADDLE_EAR / 2 + 1.0):
        for yc in (STAND_FRONT_Y + 1.8 + TIE_SLOT[1] / 2,):
            part = part.cut(E._box(xe - TIE_SLOT[1] / 2, xe + TIE_SLOT[1] / 2,
                                   yc - TIE_SLOT[0] / 2, yc + TIE_SLOT[0] / 2, z0 - 1, z1 + 1))
    # FRONT arrow engraved on the lip: the sensor's arrow points the same way
    ay = by0 - BODY_CLR - RAIL_T - (FRONT_LIP - RAIL_T) / 2 + 0.5
    arrow = (cq.Workplane("XY", origin=(0, 0, z1 - ARROW_DEPTH))
             .polyline([(STAND_X, ay - 3.0), (STAND_X - 3.5, ay + 2.0), (STAND_X + 3.5, ay + 2.0)])
             .close().extrude(ARROW_DEPTH + 1))
    return part.cut(arrow)


def mass_g(variant="v26"):
    return bracket(variant).val().Volume() / 1000 * PETG_G_PER_CM3 * PRINT_FILL


def blind_wedge_deg(variant="v26"):
    """Full angle the stand's post hides, seen from the scan origin."""
    (x, y, _), _ = lidar_pose(variant)
    d = POST_FRONT_Y - y
    return 2 * math.degrees(math.atan2(E.POST_X, d))


def print_part(variant="v26"):
    """Flat on the bed: the shelf's underside is one plane."""
    shp = bracket(variant).val()
    bb = shp.BoundingBox()
    return shp.moved(cq.Location(cq.Vector(-bb.center.x, -bb.center.y, -bb.zmin)))


def main():
    import render
    OUT.mkdir(exist_ok=True)
    asm = E.assembly_parts()
    cam = E.stand_mount() * E.camera_pose(-10.0)
    green = (0.15, 0.6, 0.25)
    for variant in LD19_VARIANTS:
        name = f"lidar_bracket_{variant}"
        shp = print_part(variant)
        cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
        cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.step"))
        E.write_3mf(OUT / f"{name}.3mf", [(name, shp)])
        bb = shp.BoundingBox()
        (px, py, pz), yaw = lidar_pose(variant)
        print(f"{name}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, about {mass_g(variant):.0f} g; "
              f"scan origin ({px:.1f}, {py:.1f}, {pz:.1f}) mm, {pz - E.LID_TOP:.1f} above the lid; "
              f"mast hides {blind_wedge_deg(variant):.0f} deg straight back")
        view = [(s, c) for _, s, c in asm] + [(d.val(), green) for d in E.jetson_dummy()]
        view += [(s.moved(cam), green) for s in E.camera_model_solids()]
        view += [(bracket(variant).val(), (0.85, 0.2, 0.2)), (lidar_dummy(variant).val(), (0.15, 0.15, 0.15))]
        render.render(view, OUT / f"preview_{name}.png", elev=20, azim=-60)
        render.render(view, OUT / f"preview_{name}_side.png", elev=5, azim=0)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
