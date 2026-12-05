"""LD19 LiDAR bracket: holds the sensor low, just in front of the camera mast.

Run:  cad/.venv/bin/python cad/lidar_mount.py      -> cad/out/lidar_bracket.stl/.step/.3mf + previews
Test: cad/.venv/bin/python -m pytest cad -q

Same frame as enclosure.py: mm, the Jetson dev-kit board frame, lid top at
z = enclosure.LID_TOP, the camera (and the robot's front) looks along -Y.

Built from LDROBOT's own 3D model of the LD19 (cad/ref/ld19_v2.step.gz, the
STEP Ty supplied on 2026-12-05), not from datasheet text. What the model shows,
in the STEP's own frame (origin = the turret's axis, z = 0 near the bottom):

  * a 38.6 mm square housing (x, y = +-19.29) on a base plate with three
    screw ears: two at (+-23.4, +8.52), one at (0, -23.4). The ears are what
    make the "54 x 46.29" of datasheet v2.6; the "38.59 x 38.59" of v2.5 is
    the housing alone. Both were right, and the turret is NOT centred on the
    54 x 46.29 outline (it sits 3.85 mm towards the two-ear side).
  * the bottom face is flat at z = -0.2; the top of the turret is z = 34.6.
  * each ear is 3.6 mm thick (top at z = 3.4), with a 2.5 mm through hole and
    a 4.6 mm recess, 2 mm deep, from underneath.
  * the ZH1.5 connector opening is in the +y wall (the two-ear side), centred
    on x = 0: 9.4 mm wide (x = +-4.72), z = 2.9 .. 7.3.
  * the turret is 37.4 mm across up to z = 21.8, then 33.2 mm across up to
    34.6; the optical window is somewhere in that upper drum (the model has
    no window in it), so nothing of the bracket rises above the shelf near it.

The bracket is one printed part. Its back end is the same saddle as before:
it sits on the front half of the camera stand's base flange and shares the
stand's two front M3 bolts (make them M3 x 14). Its front end is a 4 mm shelf
the sensor bolts to with its own three ears (M2.5 bolts down through the ears
into nuts trapped under the shelf). A short peg under each ear fills the ear's
recess, so the sensor drops into exactly one place. The sensor turns with the
connector backwards, towards the mast: the cable drops through a slot in the
shelf right behind it and reaches the Jetson's USB ports underneath, and the
single ear points to the robot's front.
"""
import gzip
import math
import shutil
from pathlib import Path

import cadquery as cq

import enclosure as E

HERE = Path(__file__).parent
OUT = HERE / "out"
LD19_STEP_GZ = HERE / "ref" / "ld19_v2.step.gz"

# ---------------------------------------------------------------- the sensor (measured on the STEP)
LD19_BOTTOM_Z = -0.2         # STEP frame: the flat bottom face
LD19_TOP_Z = 34.6
HOUSING_HALF = 19.29         # square housing, x and y
TURRET_D = 37.4              # widest part of the turret (below z = 21.8)
EAR_HOLES = [(-23.4, 8.52), (23.4, 8.52), (0.0, -23.4)]   # STEP frame
EAR_R = 3.6                  # ear's outer radius
EAR_TOP_Z = 3.4
EAR_HOLE_D = 2.5
EAR_RECESS_D = 4.6           # from underneath, up to z = 1.8
EAR_RECESS_DEPTH = 2.0
CONNECTOR_HALF_W = 4.72      # opening in the +y wall
CONNECTOR_Z = (2.88, 7.30)
LD19_MASS_G = 47.0           # all datasheets, without its cable
# GUESS: height of the scan plane in the STEP frame. The model's turret is
# solid; the window has to be in the upper drum (z = 21.8 .. 34.6), so this is
# its middle. Only used for the pose the LiDAR code is given.
SCAN_Z = 28.2

# ---------------------------------------------------------------- the bracket
PLATE_T = 4.0                # shelf + saddle thickness
SHELF_MARGIN = 3.0           # shelf past the sensor's outline
PEG_D = 4.2                  # fills the ear recess (4.6) with 0.2 mm a side
PEG_H = 1.4                  # recess is 2.0 deep
PEG_CHAMFER = 0.4
M25_CLEAR_D = 2.8
M25_NUT_AF = 5.0 + 0.3       # across flats, with print clearance
M25_NUT_H = 2.0
NUT_TRAP_DEPTH = 2.4         # from the shelf's underside
PLUG_ROOM = 12.0             # housing's back wall to the stand's front gusset, at the shelf top
PLUG_LEN = 8.0               # GUESS: ZH1.5 plug + where its wires start to bend, behind the wall
CABLE_SLOT = (12.0, 8.5)     # x, y: the LiDAR cable drops through the shelf here
CABLE_SLOT_FROM_WALL = 0.5   # slot starts this far behind the housing wall
SADDLE_EAR = 6.0             # saddle past each bolt in x
SADDLE_BACK = 5.0            # saddle behind the bolt centres in y
POST_CLR = 0.5               # around the stand's post and gusset
TIE_SLOT = (4.5, 2.4)        # cable ties on the saddle: along y, along x
CORNER_R = 3.0

PETG_G_PER_CM3 = 1.27
PRINT_FILL = 0.55            # 3 walls + 20 % infill on a part this thin: about half solid

# stand geometry in the board frame (the stand is rotated 180 deg on the lid)
STAND_X = E.STAND_AT[0]
FLANGE_TOP = E.LID_TOP + E.BASE_T
SHELF_TOP = FLANGE_TOP + PLATE_T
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


# where the sensor goes: no rotation (STEP +y, the connector side, is the
# board's +y, the robot's back), turret axis on the stand's centre line
WALL_Y = gusset_front_y(SHELF_TOP) - PLUG_ROOM      # housing's back (connector) wall
SENSOR_AT = (STAND_X, WALL_Y - HOUSING_HALF, SHELF_TOP - LD19_BOTTOM_Z)


def sensor_location():
    return cq.Location(cq.Vector(*SENSOR_AT))


def to_board(x, y, z=0.0):
    """STEP frame -> board frame."""
    return (SENSOR_AT[0] + x, SENSOR_AT[1] + y, SENSOR_AT[2] + z)


def ear_holes_board():
    return [to_board(x, y)[:2] for x, y in EAR_HOLES]


_LD19 = None


def ld19_model():
    """The vendor's LD19 (7 solids) placed on the bracket, board frame. Slow the
    first time (26 MB STEP); cached as BREP in cad/out."""
    global _LD19
    if _LD19 is None:
        OUT.mkdir(exist_ok=True)
        brep = OUT / "ld19_v2.brep"
        if brep.exists() and brep.stat().st_mtime >= LD19_STEP_GZ.stat().st_mtime:
            shp = cq.Shape.importBrep(str(brep))
        else:
            step = OUT / "ld19_v2.step"
            with gzip.open(LD19_STEP_GZ, "rb") as src, open(step, "wb") as dst:
                shutil.copyfileobj(src, dst)
            shp = cq.importers.importStep(str(step)).val()
            shp.exportBrep(str(brep))
        _LD19 = shp
    return _LD19.moved(sensor_location())


def plug_dummy():
    """Room the cable's plug and the start of its wires need behind the
    connector (board frame): the opening's size, PLUG_LEN long."""
    x0, y0, z0 = to_board(-CONNECTOR_HALF_W, HOUSING_HALF, CONNECTOR_Z[0])
    x1, _, z1 = to_board(CONNECTOR_HALF_W, HOUSING_HALF, CONNECTOR_Z[1])
    return E._box(x0, x1, y0, y0 + PLUG_LEN, z0, z1)


def lidar_pose():
    """Where the scan's origin is, for the LiDAR code (W1): (x, y, z) in mm in
    the board frame. Origin = the turret's axis (the datasheet's centre of
    rotation) at the scan plane (z is a GUESS, see SCAN_Z). Which way the
    LD19's 0 deg points relative to its connector isn't in the model or the
    datasheets' text: measure it once on the robot and pass it as
    --lidar-mount (see the doc)."""
    return to_board(0.0, 0.0, SCAN_Z)


def _rounded_box(x0, x1, y0, y1, z0, z1, r=CORNER_R):
    return (cq.Workplane("XY", origin=((x0 + x1) / 2, (y0 + y1) / 2, z0))
            .rect(x1 - x0, y1 - y0).extrude(z1 - z0).edges("|Z").fillet(r))


def bracket():
    z0, z1 = FLANGE_TOP, SHELF_TOP
    (b0x, b0y), (b1x, b1y) = front_bolts()
    cx, cy, _ = SENSOR_AT
    m = SHELF_MARGIN
    # saddle on the flange: bolt to bolt, from the flange's front edge back past the bolts
    saddle_back = min(b0y + SADDLE_BACK, SIDE_GUSSET_FRONT_Y - POST_CLR)
    part = E._box(b0x - SADDLE_EAR, b1x + SADDLE_EAR, STAND_FRONT_Y, saddle_back, z0, z1)
    # shelf, following the sensor's outline: the square housing, the two side
    # ears out to the full width, the front ear on a tongue
    side_x = 23.4 + EAR_R + m
    ear_y = cy + 8.52
    part = part.union(_rounded_box(cx - HOUSING_HALF - m, cx + HOUSING_HALF + m,
                                   cy - HOUSING_HALF - m, STAND_FRONT_Y + 0.1 + CORNER_R, z0, z1))
    part = part.union(_rounded_box(cx - side_x, cx + side_x, ear_y - EAR_R - m,
                                   STAND_FRONT_Y + 0.1 + CORNER_R, z0, z1))
    fx, fy = ear_holes_board()[2]
    tongue = (cq.Workplane("XY", origin=(fx, fy, z0)).circle(EAR_R + m).extrude(PLATE_T)
              .union(E._box(fx - EAR_R - m, fx + EAR_R + m, fy, cy, z0, z1)))
    part = part.union(tongue)
    # trim what reaches behind the flange's front edge back to the saddle's width
    for s in (-1, 1):
        edge = b1x + SADDLE_EAR if s > 0 else b0x - SADDLE_EAR
        xa, xb = sorted((edge, cx + s * (side_x + 5)))
        part = part.cut(E._box(xa, xb, STAND_FRONT_Y, saddle_back + 5, z0 - 1, z1 + 1))
    # pegs into the ears' recesses, M2.5 bolts through, nut traps underneath
    for x, y in ear_holes_board():
        peg = (cq.Workplane("XY", origin=(x, y, z1 - 0.01)).circle(PEG_D / 2).extrude(PEG_H + 0.01)
               .faces(">Z").edges().chamfer(PEG_CHAMFER))
        part = part.union(peg)
        part = part.cut(E._cyl_z(M25_CLEAR_D, z0 - 1, z1 + PEG_H + 1, x, y))
        part = part.cut(cq.Workplane("XY", origin=(x, y, z0 - 1))
                        .polygon(6, M25_NUT_AF / 0.8660254).extrude(NUT_TRAP_DEPTH + 1))
    # cable slot right behind the connector
    sw, sl = CABLE_SLOT
    sy0 = WALL_Y + CABLE_SLOT_FROM_WALL
    part = part.cut(_rounded_box(cx - sw / 2, cx + sw / 2, sy0, sy0 + sl, z0 - 1, z1 + 1, r=1.5))
    # clear the stand: its post and the front gusset
    part = part.cut(E._box(STAND_X - E.POST_X - POST_CLR, STAND_X + E.POST_X + POST_CLR,
                           POST_FRONT_Y - POST_CLR, saddle_back + 1, z0 - 1, z1 + 1))
    part = part.cut(E._box(STAND_X - E.GUSSET_T / 2 - POST_CLR, STAND_X + E.GUSSET_T / 2 + POST_CLR,
                           STAND_FRONT_Y - 1, POST_FRONT_Y, z0 - 1, z1 + 1))
    # shared stand bolts
    for x, y in front_bolts():
        part = part.cut(E._cyl_z(E.M3_CLEAR_D, z0 - 1, z1 + 1, x, y))
    # cable-tie slots on the saddle's ears (camera cable, LiDAR cable)
    for xe in (b0x - SADDLE_EAR / 2 - 1.0, b1x + SADDLE_EAR / 2 + 1.0):
        yc = STAND_FRONT_Y + 1.8 + TIE_SLOT[1] / 2
        part = part.cut(E._box(xe - TIE_SLOT[1] / 2, xe + TIE_SLOT[1] / 2,
                               yc - TIE_SLOT[0] / 2, yc + TIE_SLOT[0] / 2, z0 - 1, z1 + 1))
    return part


def mass_g():
    return bracket().val().Volume() / 1000 * PETG_G_PER_CM3 * PRINT_FILL


def blind_wedge_deg():
    """Full angle the stand's post hides, seen from the turret's axis."""
    x, y, _ = lidar_pose()
    return 2 * math.degrees(math.atan2(E.POST_X, POST_FRONT_Y - y))


def print_part():
    """Flat on the bed: the shelf's underside is one plane, pegs up."""
    shp = bracket().val()
    bb = shp.BoundingBox()
    return shp.moved(cq.Location(cq.Vector(-bb.center.x, -bb.center.y, -bb.zmin)))


def main():
    import render
    OUT.mkdir(exist_ok=True)
    name = "lidar_bracket"
    shp = print_part()
    cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
    cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.step"))
    E.write_3mf(OUT / f"{name}.3mf", [(name, shp)])
    bb = shp.BoundingBox()
    px, py, pz = lidar_pose()
    print(f"{name}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, about {mass_g():.0f} g; "
          f"turret axis at ({px:.1f}, {py:.1f}), scan plane z {pz:.1f} ({pz - E.LID_TOP:.1f} above the lid, GUESS); "
          f"mast hides {blind_wedge_deg():.0f} deg straight back")
    asm = E.assembly_parts()
    cam = E.stand_mount() * E.camera_pose(-10.0)
    green = (0.15, 0.6, 0.25)
    sensor = [(s, (0.2, 0.2, 0.22)) for s in ld19_model().Solids()]
    br = [(bracket().val(), (0.85, 0.2, 0.2))]
    view = [(s, c) for _, s, c in asm] + [(d.val(), green) for d in E.jetson_dummy()]
    view += [(s.moved(cam), green) for s in E.camera_model_solids()]
    render.render(view + br + sensor, OUT / f"preview_{name}.png", elev=20, azim=-60)
    render.render(view + br + sensor, OUT / f"preview_{name}_side.png", elev=5, azim=0)
    render.render(br + sensor, OUT / f"preview_{name}_closeup.png", elev=30, azim=-125)
    render.render(br, OUT / f"preview_{name}_part.png", elev=40, azim=-60)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
