"""Camera enclosure + 5" stand + Jetson Orin Nano dev-kit case.

Run:  cad/.venv/bin/python cad/enclosure.py      -> writes cad/out/
Test: cad/.venv/bin/python -m pytest cad -q

Units are mm. Assembly frame: lid top surface is z = 0, the camera looks
along +Y. The camera parts are modelled in the camera STEP's own frame
("camera-local": board centre at the origin, lens along +Y, board in XZ)
and placed with camera_pose().
"""
from pathlib import Path

import cadquery as cq

HERE = Path(__file__).parent
CAMERA_STEP = HERE / "ref" / "elp_usbfhd01m_l21.step"
OUT = HERE / "out"

# ---------------------------------------------------------------- camera board
# Measured from the ELP-USBFHD01M-L21 STEP model.
PCB = 38.0            # square board
PCB_T = 1.5           # board spans y = -0.75 .. +0.75
CAM_HOLE = 14.0       # M2 holes at (+-14, +-14), dia 2.0
LENS_R = 7.0          # widest part of the M12 lens barrel
LENS_HOLDER_TOP = 11.25  # holder (and its lock screw) end here; lens above
BACK_PARTS = 6.65     # connectors reach y = -6.65

# ---------------------------------------------------------------- camera shell
CLR = 0.5             # clearance around the PCB edge
WALL = 2.0
IN = PCB / 2 + CLR    # 19.5  inner half-width
OUTER = IN + WALL     # 21.5  outer half-width
SPLIT_Y = -PCB_T / 2  # front shell / back cover seam (PCB back face)
PLATE_IN_Y = 11.5     # inner face of the front plate (just past the lens holder)
PLATE_OUT_Y = PLATE_IN_Y + WALL
LENS_HOLE_D = 15.0
BACK_DEPTH = 13.0     # room behind the PCB for connectors + plugs
BACK_IN_Y = SPLIT_Y - BACK_DEPTH
BACK_OUT_Y = BACK_IN_Y - WALL
M2_CLEAR_D = 2.4
M2_PILOT_D = 1.7      # self-tap M2 into plastic
M2_HEAD_D = 4.2
M2_HEAD_H = 2.0
STANDOFF_D = 4.5      # sits on the 4 mm pad around each board hole
POST_D = 5.0
CABLE_NOTCH_W = 10.0
CABLE_NOTCH_DEPTH = 6.0   # into the back cover from the seam

# ---------------------------------------------------------------- tilt joint
TONGUE_T = 6.0                      # x thickness
PIVOT_LOCAL = (0.0, 6.0, -OUTER - 6.5)   # pivot axis (along x), camera-local
TONGUE_Y = (0.0, 12.0)
TONGUE_BOTTOM = PIVOT_LOCAL[2] - 6.0
M3_CLEAR_D = 3.3
M3_NUT_AF = 5.5 + 0.4               # across flats, with print clearance
M3_NUT_H = 2.6
FORK_GAP = 0.3                      # each side of the tongue
CHEEK_T = 4.5
CHEEK_R = 5.5                       # < 6.5 so the shell's underside always clears
FORK_FLOOR = 9.5                    # floor below the pivot (> tongue corner radius 8.5)

# ---------------------------------------------------------------- stand
LENS_HEIGHT = 127.0                 # 5 in: lens axis above the lid top
POST_X = 10.0                       # post half-width
POST_Y = 9.0                        # post half-depth (about the pivot)
POST_WALL = 2.5
CABLE_SLOT_W = 4.0                  # rear opening the cable presses through
BASE_T = 5.0
BASE_X = 22.0
BASE_Y = 14.0
BASE_HOLE_X = 16.0
BASE_HOLE_Y = 9.0
GUSSET_T = 3.0
GUSSET_H = 20.0


def _cyl_y(d, y0, y1, x=0.0, z=0.0):
    """Cylinder along +Y from y0 to y1."""
    return (cq.Workplane("XZ", origin=(x, y1, z)).circle(d / 2).extrude(y1 - y0))


def _cyl_x(d, x0, x1, y=0.0, z=0.0):
    return cq.Workplane("YZ", origin=(x0, y, z)).circle(d / 2).extrude(x1 - x0)


def _box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def camera_model_solids():
    """Real camera geometry as solids (camera-local frame)."""
    comp = cq.importers.importStep(str(CAMERA_STEP)).val()
    sols = []
    for sh in comp.Shells():
        bb = sh.BoundingBox()
        if max(bb.xlen, bb.ylen, bb.zlen) < 1.0:   # thread-cosmetic slivers
            continue
        sols.append(cq.Solid.makeSolid(sh))
    return sols


def camera_model():
    return cq.Workplane("XY").newObject([cq.Compound.makeCompound(camera_model_solids())])


def _hole_xz():
    return [(sx * CAM_HOLE, sz * CAM_HOLE) for sx in (-1, 1) for sz in (-1, 1)]


def camera_front():
    """Front shell: lens plate, side walls, 4 standoffs, pivot tongue."""
    shell = _box(-OUTER, OUTER, SPLIT_Y, PLATE_OUT_Y, -OUTER, OUTER)
    shell = shell.cut(_box(-IN, IN, SPLIT_Y - 1, PLATE_IN_Y, -IN, IN))
    for x, z in _hole_xz():
        shell = shell.union(_cyl_y(STANDOFF_D, PCB_T / 2, PLATE_IN_Y + 0.1, x, z))
    shell = shell.cut(_cyl_y(LENS_HOLE_D, PLATE_IN_Y - 1, PLATE_OUT_Y + 1))
    for x, z in _hole_xz():
        shell = shell.cut(_cyl_y(M2_CLEAR_D, PCB_T / 2 - 1, PLATE_OUT_Y + 1, x, z))
        shell = shell.cut(_cyl_y(M2_HEAD_D, PLATE_OUT_Y - M2_HEAD_H, PLATE_OUT_Y + 1, x, z))
    # pivot tongue under the shell
    py, pz = PIVOT_LOCAL[1], PIVOT_LOCAL[2]
    tongue = _box(-TONGUE_T / 2, TONGUE_T / 2, TONGUE_Y[0], TONGUE_Y[1], TONGUE_BOTTOM, -OUTER + 0.1)
    tongue = tongue.cut(_cyl_x(M3_CLEAR_D, -TONGUE_T, TONGUE_T, py, pz))
    return shell.union(tongue)


def camera_back():
    """Back cover: 4 clamp posts (M2 pilot holes), cable notch in the bottom wall."""
    cover = _box(-OUTER, OUTER, BACK_OUT_Y, SPLIT_Y, -OUTER, OUTER)
    cover = cover.cut(_box(-IN, IN, BACK_IN_Y, SPLIT_Y + 1, -IN, IN))
    for x, z in _hole_xz():
        cover = cover.union(_cyl_y(POST_D, BACK_IN_Y - 0.1, SPLIT_Y, x, z))
        cover = cover.cut(_cyl_y(M2_PILOT_D, BACK_IN_Y + 1.0, SPLIT_Y + 1, x, z))
    cover = cover.cut(_box(-CABLE_NOTCH_W / 2, CABLE_NOTCH_W / 2,
                           SPLIT_Y - CABLE_NOTCH_DEPTH, SPLIT_Y + 1, -OUTER - 1, -IN + 0.01))
    return cover


def pivot_world():
    """Pivot axis position in the stand frame (base bottom centre, looking +Y)."""
    return (0.0, 0.0, LENS_HEIGHT + PIVOT_LOCAL[2])


def camera_pose(tilt_deg=0.0):
    """Location mapping camera-local -> stand frame. tilt_deg < 0 looks down."""
    px, py, pz = pivot_world()
    lx, ly, lz = PIVOT_LOCAL
    return (cq.Location(cq.Vector(px, py, pz))
            * cq.Location(cq.Vector(), cq.Vector(1, 0, 0), tilt_deg)
            * cq.Location(cq.Vector(-lx, -ly, -lz)))


def stand():
    """U-channel post, fork on top, flange + gussets at the base. Stand frame."""
    base_z = 0.0
    _, py, pz = pivot_world()
    top = pz - FORK_FLOOR
    z0 = base_z + BASE_T
    post = _box(-POST_X, POST_X, py - POST_Y, py + POST_Y, z0 - 0.1, top)
    # cable channel, open at the rear (-Y) through a narrower slot
    ch_x = POST_X - POST_WALL
    post = post.cut(_box(-ch_x, ch_x, py - POST_Y + POST_WALL, py + POST_Y - POST_WALL, z0 - 1, top + 1))
    post = post.cut(_box(-CABLE_SLOT_W / 2, CABLE_SLOT_W / 2, py - POST_Y - 1, py, z0 - 1, top + 1))
    post = post.union(_box(-POST_X, POST_X, py - POST_Y, py + POST_Y, top - POST_WALL, top))  # fork floor cap
    post = post.cut(_box(-CABLE_SLOT_W / 2, CABLE_SLOT_W / 2, py - POST_Y - 1, py - POST_Y + POST_WALL + 0.01,
                         top - POST_WALL - 1, top + 1))
    # fork cheeks
    x_in = TONGUE_T / 2 + FORK_GAP
    for s in (-1, 1):
        xa, xb = sorted((s * x_in, s * (x_in + CHEEK_T)))
        cheek = (cq.Workplane("YZ", origin=(xa, 0, 0)).moveTo(py, pz).circle(CHEEK_R).extrude(xb - xa)
                 .union(_box(xa, xb, py - CHEEK_R, py + CHEEK_R, top - 0.1, pz)))
        post = post.union(cheek)
    post = post.cut(_cyl_x(M3_CLEAR_D, -x_in - CHEEK_T - 1, x_in + CHEEK_T + 1, py, pz))
    # hex nut trap on the +x cheek
    nut = (cq.Workplane("YZ", origin=(x_in + CHEEK_T - M3_NUT_H, 0, 0)).moveTo(py, pz)
           .polygon(6, M3_NUT_AF / 0.8660254).extrude(M3_NUT_H + 1))
    post = post.cut(nut)
    # base flange
    base = _box(-BASE_X, BASE_X, py - BASE_Y, py + BASE_Y, base_z, z0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            base = base.cut(_cyl_z(M3_CLEAR_D, base_z - 1, z0 + 1, sx * BASE_HOLE_X, py + sy * BASE_HOLE_Y))
    # gussets on the sides and the front (rear stays open for the cable)
    for s in (-1, 1):
        g = (cq.Workplane("XZ", origin=(0, py, 0))
             .polyline([(s * (POST_X - 0.1), z0 - 0.1), (s * BASE_X, z0 - 0.1), (s * (POST_X - 0.1), z0 + GUSSET_H)])
             .close().extrude(GUSSET_T / 2, both=True))
        base = base.union(g)
    g = (cq.Workplane("YZ")
         .polyline([(py + POST_Y - 0.1, z0 - 0.1), (py + BASE_Y, z0 - 0.1), (py + POST_Y - 0.1, z0 + GUSSET_H)])
         .close().extrude(GUSSET_T / 2, both=True))
    return post.union(base.union(g))


def _cyl_z(d, z0, z1, x=0.0, y=0.0):
    return cq.Workplane("XY", origin=(x, y, z0)).circle(d / 2).extrude(z1 - z0)


# ================================================================ Jetson case
# Frame: NVIDIA's dev-kit model frame, as used by the MakerWorld case these
# numbers come from (makerworld.com/en/models/3445740: designed against NVIDIA's
# official STEP model and printed/tested on a real kit). Origin = the mounting
# hole by the DC jack on the I/O edge, X along the I/O edge toward USB-C, Y away
# from the ports, Z up. The kit stays on its stock black base: the base rests on
# four posts under the mounting holes and pegs in the lid press the stock board
# screws down, so nothing is screwed into the Jetson itself.
J_HOLES = [(0.0, 0.0), (86.0, 0.0), (0.0, 58.0), (86.0, 58.0)]
BASE_BOT = -4.9          # underside of the stock base = top of the support posts
PCB_TOP = 1.72           # carrier board top surface
SCREW_TOP = 2.67         # top of the stock board screws (the lid pegs rest on them)
FAN_CENTER = (44.04, 42.02)
FAN_D = 37.0
FAN_TOP = 29.87
# kit envelope used for fit checks/previews: stock base 103 x 90.5, board 100 x 79,
# connector faces 1.5 mm past the board edge (NVIDIA SP-11324-001 Fig 4-1/4-2)
KIT_BASE = (-5.6, 97.4, -18.6, 71.9)
KIT_PCB = (-4.1, 95.9, -17.2, 61.8)
PORT_FACE_Y = -18.7
IO_PORTS = {             # x0, x1, height above PCB top, depth from the face
    "dc_jack": (-2.7, 6.5, 10.9, 14.0),
    "displayport": (9.6, 27.7, 6.7, 9.0),
    "usb_a_1": (30.8, 46.1, 16.7, 17.5),
    "usb_a_2": (47.8, 63.1, 16.7, 17.5),
    "rj45": (64.6, 81.1, 13.5, 21.3),
    "usb_c": (83.3, 92.5, 3.4, 7.5),
}
HEATSINK = (15.1, 72.9, 22.1, 61.4)   # x0, x1, y0, y1 (fins below the fan)
HEADER_40 = (89.2, 94.4, 3.8, 54.8, 8.9)

# ---- case (reference values; ours adds PORT_EXTRA on the port tops and POCKET_EXTRA a side)
OUT_X = (-13.25, 105.25)
OUT_Y = (-21.0, 75.15)
POCKET_EXTRA = 0.25
POCKET_X = (-6.25 - POCKET_EXTRA, 98.25 + POCKET_EXTRA)
POCKET_Y = (-17.3, 72.75 + POCKET_EXTRA)
IO_WALL_Y = (-19.1, -17.3)            # plane of the tray's port wall and the lid skirt
PORT_EXTRA = 0.5
# skirt segments: x0, x1, bottom z (reference skirt bottom = just above each port);
# the end segments run on to the pocket corners
PORT_WINDOWS = [(-2.95, 8.08, 13.07), (8.08, 29.62, 8.96), (29.62, 64.58, 18.99),
                (64.58, 82.35, 15.72), (82.35, 93.31, 5.58)]
SKIRT_CLR = 0.15                      # x gap between skirt ends and the wall notch
UNDER_BASE = 5.0                      # air under the stock base (feet, antenna leads)
FLOOR_T = 2.5
FLOOR_TOP = BASE_BOT - UNDER_BASE
FLOOR_BOT = FLOOR_TOP - FLOOR_T
BASE_POST_D = 6.0
LID_UNDER = FAN_TOP + 5.6             # 5.6 mm air gap above the fan
LID_T = 3.0
LID_TOP = LID_UNDER + LID_T
PEG_D = 5.0
CASE_SCREWS = [(-9.75, -17.4), (101.75, -17.4), (-9.75, 71.55), (101.75, 71.55)]
M3_PILOT_D = 2.6
CASE_SCREW_DEPTH = 14.0
VENT_SIDE_Y = (25.0, 58.0)            # beside the heatsink fins
VENT_Z = (14.0, 31.0)
GRILLE_D = FAN_D
HEX_AF = 5.0
HEX_WEB = 1.4
FOOT_W = 12.0                         # floor tabs for bolting to the car (x sides)
FOOT_SLOT = (3.4, 12.0)
STAND_AT = (45.0, 2.0)                # stand base centre on the lid, over the port half


def jetson_dummy():
    """Simplified kit on its stock base, for fit checks and previews."""
    pcb_bot = PCB_TOP - 1.57
    x0, x1, y0, y1 = KIT_BASE
    parts = [_box(x0, x1, y0, y1, BASE_BOT, pcb_bot)]
    x0, x1, y0, y1 = KIT_PCB
    parts.append(_box(x0, x1, y0, y1, pcb_bot, PCB_TOP))
    for px0, px1, h, depth in IO_PORTS.values():
        parts.append(_box(px0, px1, PORT_FACE_Y, PORT_FACE_Y + depth, PCB_TOP, PCB_TOP + h))
    hx0, hx1, hy0, hy1 = HEATSINK
    parts.append(_box(hx0, hx1, hy0, hy1, PCB_TOP + 10.5, FAN_TOP))
    parts.append(_box(8.9, 78.9, 12.8, 57.8, PCB_TOP, PCB_TOP + 10.5))     # module
    x0, x1, y0, y1, h = HEADER_40
    parts.append(_box(x0, x1, y0, y1, PCB_TOP, PCB_TOP + h))
    for x, y in J_HOLES:                                                  # stock screw heads
        parts.append(_cyl_z(PEG_D, PCB_TOP, SCREW_TOP, x, y))
    return parts


def _vent_slots(axis, fixed0, fixed1, span, z0, z1, w=3.0, pitch=5.0):
    """Vertical slots through a wall. axis='x' -> slots along x in a y-wall."""
    cuts = None
    a, b = span
    n = int((b - a - w) // pitch) + 1
    start = a + ((b - a) - ((n - 1) * pitch + w)) / 2
    for i in range(n):
        c0 = start + i * pitch
        box = (_box(c0, c0 + w, fixed0, fixed1, z0, z1) if axis == "x"
               else _box(fixed0, fixed1, c0, c0 + w, z0, z1))
        cuts = box if cuts is None else cuts.union(box)
    return cuts


def jetson_tray():
    x0, x1 = OUT_X
    y0, y1 = OUT_Y
    px0, px1 = POCKET_X
    py0, py1 = POCKET_Y
    tray = _box(x0, x1, y0, y1, FLOOR_BOT, LID_UNDER)
    tray = tray.cut(_box(px0, px1, py0, py1, FLOOR_TOP, LID_UNDER + 1))
    # in front of the port wall: open (ports sit back 0.4 mm from its face)
    tray = tray.cut(_box(px0, px1, y0 - 1, IO_WALL_Y[0], FLOOR_TOP, LID_UNDER + 1))
    # port wall drops to the base level (the stock base overhangs it); the lid skirt fills above
    tray = tray.cut(_box(px0, px1, y0 - 1, py0 + 0.01, BASE_BOT, LID_UNDER + 1))
    # posts the stock base sits on
    for x, y in J_HOLES:
        tray = tray.union(_cyl_z(BASE_POST_D, FLOOR_TOP - 0.1, BASE_BOT, x, y))
    # lid screws (M3, self-tapping) in the side walls
    for x, y in CASE_SCREWS:
        tray = tray.cut(_cyl_z(M3_PILOT_D, LID_UNDER - CASE_SCREW_DEPTH, LID_UNDER + 1, x, y))
    # exhaust vents beside the heatsink, both sides, and along the back
    tray = tray.cut(_vent_slots("y", x0 - 1, px0 + 1, VENT_SIDE_Y, *VENT_Z))
    tray = tray.cut(_vent_slots("y", px1 - 1, x1 + 1, VENT_SIDE_Y, *VENT_Z))
    tray = tray.cut(_vent_slots("x", py1 - 1, y1 + 1, (2.0, 84.0), 8.0, VENT_Z[1], pitch=6.0))
    # floor tabs with slots, for bolting the case to the car
    for s, xe in ((-1, x0), (1, x1)):
        tab = _box(min(xe, xe + s * FOOT_W), max(xe, xe + s * FOOT_W), y0 + 10, y1 - 10, FLOOR_BOT, FLOOR_TOP)
        for yc in (y0 + 20, y1 - 20):
            slot = (cq.Workplane("XY", origin=(xe + s * FOOT_W / 2, yc, FLOOR_BOT - 1))
                    .slot2D(FOOT_SLOT[1], FOOT_SLOT[0], 90).extrude(FLOOR_T + 2))
            tab = tab.cut(slot)
        tray = tray.union(tab)
    return tray


def _hex_grille(cx, cy, d, z0, z1):
    r_hex = HEX_AF / 3 ** 0.5             # circumradius
    px, py = HEX_AF + HEX_WEB, (HEX_AF + HEX_WEB) * 3 ** 0.5 / 2
    pts = []
    j = 0
    y = -d / 2
    while y <= d / 2:
        off = (px / 2) if j % 2 else 0.0
        x = -d / 2 - off
        while x <= d / 2:
            if (x * x + y * y) ** 0.5 - r_hex <= d / 2:
                pts.append((cx + x, cy + y))
            x += px
        y += py
        j += 1
    hexes = cq.Workplane("XY", origin=(0, 0, z0)).pushPoints(pts).polygon(6, 2 * r_hex).extrude(z1 - z0)
    return hexes.intersect(_cyl_z(d, z0, z1, cx, cy)), len(pts)


def stand_mount():
    """Location of the stand frame on the lid: camera looks out over the I/O edge (-Y)."""
    return (cq.Location(cq.Vector(STAND_AT[0], STAND_AT[1], LID_TOP))
            * cq.Location(cq.Vector(), cq.Vector(0, 0, 1), 180))


def _stand_bolts_board():
    loc = stand_mount()
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            p = (loc * cq.Location(cq.Vector(sx * BASE_HOLE_X, sy * BASE_HOLE_Y, 0))).toTuple()[0]
            out.append((p[0], p[1]))
    return out


def jetson_lid():
    lid = _box(OUT_X[0], OUT_X[1], OUT_Y[0], OUT_Y[1], LID_UNDER, LID_TOP)
    for x, y in CASE_SCREWS:
        lid = lid.cut(_cyl_z(M3_CLEAR_D, LID_UNDER - 1, LID_TOP + 1, x, y))
    # pegs that hold the stock board screws down
    for x, y in J_HOLES:
        lid = lid.union(_cyl_z(PEG_D, SCREW_TOP, LID_UNDER + 0.1, x, y))
    # skirt closing the port wall above each connector
    sy0, sy1 = IO_WALL_Y
    last = len(PORT_WINDOWS) - 1
    for i, (wx0, wx1, zb) in enumerate(PORT_WINDOWS):
        a = POCKET_X[0] + SKIRT_CLR if i == 0 else wx0
        b = POCKET_X[1] - SKIRT_CLR if i == last else wx1
        lid = lid.union(_box(a, b, sy0, sy1, zb + PORT_EXTRA, LID_UNDER + 0.1))
    # fan intake grille
    grille, _ = _hex_grille(FAN_CENTER[0], FAN_CENTER[1], GRILLE_D, LID_UNDER - 1, LID_TOP + 1)
    lid = lid.cut(grille)
    # stand bolts: M3 through, hex nut traps in bosses under the lid
    boss_h = 3.0
    for x, y in _stand_bolts_board():
        lid = lid.union(_cyl_z(10.0, LID_UNDER - boss_h, LID_UNDER + 0.1, x, y))
        lid = lid.cut(_cyl_z(M3_CLEAR_D, LID_UNDER - boss_h - 1, LID_TOP + 1, x, y))
        lid = lid.cut(cq.Workplane("XY", origin=(x, y, LID_UNDER - boss_h - 1))
                      .polygon(6, M3_NUT_AF / 0.8660254).extrude(M3_NUT_H + 1))
    return lid# ================================================================ assembly / export
def assembly_parts(tilt_deg=-10.0):
    """[(name, shape in board frame, rgb)] for the full stack."""
    m = stand_mount()
    cam = m * camera_pose(tilt_deg)
    parts = [("jetson_tray", jetson_tray().val(), (0.55, 0.58, 0.62)),
             ("jetson_lid", jetson_lid().val(), (0.70, 0.72, 0.76)),
             ("stand", stand().val().moved(m), (0.20, 0.45, 0.80)),
             ("camera_front", camera_front().val().moved(cam), (0.90, 0.55, 0.20)),
             ("camera_back", camera_back().val().moved(cam), (0.75, 0.75, 0.75))]
    return parts


# print orientation for each part: rotate so the big flat face is on the bed
def print_parts():
    rx = lambda shp, a: shp.rotate((0, 0, 0), (1, 0, 0), a)
    return {
        "camera_front": rx(camera_front().val(), -90),   # lens plate down
        "camera_back": rx(camera_back().val(), 90),      # back plate down
        "stand": stand().val(),                          # base down
        "jetson_tray": jetson_tray().val(),              # floor down
        "jetson_lid": jetson_lid().val().rotate((0, 0, 0), (1, 0, 0), 180),  # top face down
    }


# where each part's footprint centre goes on a 256 x 256 mm plate (all five fit at once)
PLATE = {"jetson_tray": (76.5, 53.5), "jetson_lid": (64.5, 155.0), "stand": (174.0, 19.5),
         "camera_front": (173.5, 66.5), "camera_back": (151.5, 128.0)}


def write_3mf(path, named_shapes):
    """Plain 3MF (mm) with one named object + build item per shape, for Bambu/Prusa slicers.
    (CadQuery's own 3MF export merges everything into one grouped object.)"""
    import zipfile
    from xml.sax.saxutils import quoteattr
    objs, items = [], []
    for i, (name, shp) in enumerate(named_shapes, start=1):
        raw_v, raw_t = shp.tessellate(0.02, 0.1)
        # tessellate() repeats vertices on every face edge; weld them so the mesh is manifold
        index, verts, remap = {}, [], []
        for p in raw_v:
            key = (round(p.x, 4), round(p.y, 4), round(p.z, 4))
            if key not in index:
                index[key] = len(verts)
                verts.append(key)
            remap.append(index[key])
        tris = [(remap[a], remap[b], remap[c]) for a, b, c in raw_t]
        tris = [t for t in tris if len(set(t)) == 3]
        v = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in verts)
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris)
        objs.append(f'<object id="{i}" name={quoteattr(name)} type="model"><mesh>'
                    f'<vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>')
        items.append(f'<item objectid="{i}"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(objs)}</resources><build>{"".join(items)}</build></model>')
    types = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
             '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def plate_parts():
    """{name: shape} in print orientation, sitting on z = 0 at its PLATE position."""
    out = {}
    for name, shp in print_parts().items():
        bb = shp.BoundingBox()
        cx, cy = PLATE[name]
        out[name] = shp.moved(cq.Location(cq.Vector(cx - bb.center.x, cy - bb.center.y, -bb.zmin)))
    return out


def main():
    import render
    OUT.mkdir(exist_ok=True)
    plated = plate_parts()
    for name, shp in print_parts().items():
        bb = shp.BoundingBox()
        shp = shp.moved(cq.Location(cq.Vector(-bb.center.x, -bb.center.y, -bb.zmin)))
        cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
        cq.exporters.export(cq.Workplane().add(shp), str(OUT / f"{name}.step"))
        write_3mf(OUT / f"{name}.3mf", [(name, shp)])
        print(f"{name:13s} {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:6.1f} mm")
    write_3mf(OUT / "all_parts.3mf", list(plated.items()))
    parts = assembly_parts()
    asm = cq.Assembly()
    for name, shp, rgb in parts:
        asm.add(shp, name=name, color=cq.Color(*rgb))
    dev = jetson_dummy()
    cam = stand_mount() * camera_pose(-10.0)
    asm.add(cq.Compound.makeCompound([d.val() for d in dev]), name="jetson_devkit_dummy", color=cq.Color(0.1, 0.5, 0.2))
    asm.add(cq.Compound.makeCompound(camera_model_solids()).moved(cam), name="elp_camera", color=cq.Color(0.1, 0.6, 0.2))
    asm.save(str(OUT / "assembly.step"))
    green = (0.15, 0.6, 0.25)
    view = [(s, c) for _, s, c in parts] + [(d.val(), green) for d in dev]
    view += [(s.moved(cam), green) for s in camera_model_solids()]
    render.render(view, OUT / "preview_assembly.png", elev=18, azim=-55)
    render.render(view, OUT / "preview_assembly_back.png", elev=25, azim=125)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
