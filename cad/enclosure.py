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
# Board frame (NVIDIA SP-11324-001 v1.3 Fig 4-1/4-2 orientation): origin at the
# PCB corner by the DC jack, X along the I/O edge, Y away from it, z = 0 at the
# PCB bottom. Hole positions and connector spans were scaled off NVIDIA's
# drawings (+-1 mm) -- check them with calipers before printing.
J_L, J_W, J_T = 100.0, 79.0, 1.57
J_TOP = J_T                                   # PCB top surface
JETSON_HOLES = [(4.1, 17.2), (90.2, 17.2), (4.1, 75.1), (90.2, 75.1)]
UNDER_CLEAR = 6.0                             # parts under the PCB reach 4.3 mm
# (x0, x1, height above PCB top) of the I/O-edge connectors; faces poke 1.5 mm past y = 0
IO_PORTS = {
    "dc_jack": (1.4, 10.6, 10.9),
    "displayport": (13.7, 31.8, 6.7),
    "usb_a_1": (34.9, 50.2, 16.7),
    "usb_a_2": (51.9, 67.2, 16.7),
    "rj45": (68.7, 85.2, 13.5),
    "usb_c": (87.4, 96.6, 3.4),
}
PORT_MARGIN = 1.5                             # room for plug overmolds + drawing error
HEATSINK = (19.2, 77.0, 39.3, 78.6)          # x0, x1, y0, y1
FAN_CENTER = (48.0, 59.0)
FAN_D = 37.0
FAN_TOP = J_TOP + 28.2
HEADER_40 = (93.3, 98.5, 21.0, 72.0, 8.9)    # x0, x1, y0, y1, height
BUTTONS = (21.0, 51.0)                       # back-edge button header x span (SD card nearby)

C_WALL = 2.5
C_FLOOR = 2.5
C_SIDE_CLR = 1.0
C_FRONT_CLR = 2.0                             # connector faces poke out 1.5 mm
CX0, CX1 = -C_SIDE_CLR, J_L + C_SIDE_CLR      # inner cavity
CY0, CY1 = -C_FRONT_CLR, J_W + C_SIDE_CLR
FLOOR_TOP = -UNDER_CLEAR
FLOOR_BOT = FLOOR_TOP - C_FLOOR
AIR_GAP = 5.0                                 # above the fan
LID_UNDER = FAN_TOP + AIR_GAP                 # top of the tray walls
LID_T = 3.0
LID_TOP = LID_UNDER + LID_T
PILLAR_D = 9.0
PILLAR_OFF = 1.0                              # pillar centre beyond the outer wall corner
M3_PILOT_D = 2.6
M25_PILOT_D = 2.2
J_STANDOFF_D = 6.0
GRILLE_D = 44.0
HEX_AF = 5.0
HEX_WEB = 1.4
FOOT_W = 12.0                                 # floor tabs for bolting to the car (x sides)
FOOT_SLOT = (3.4, 12.0)
STAND_AT = (50.0, 18.0)                       # stand base centre on the lid, port half


def _outer():
    return (CX0 - C_WALL, CX1 + C_WALL, CY0 - C_WALL, CY1 + C_WALL)


def _pillar_xy():
    x0, x1, y0, y1 = _outer()
    o = PILLAR_OFF / 2 ** 0.5
    return [(x0 - o, y0 - o), (x1 + o, y0 - o), (x0 - o, y1 + o), (x1 + o, y1 + o)]


def _outline(z0, z1):
    """Case outline (box + corner pillars) extruded z0..z1."""
    x0, x1, y0, y1 = _outer()
    s = _box(x0, x1, y0, y1, z0, z1)
    for x, y in _pillar_xy():
        s = s.union(_cyl_z(PILLAR_D, z0, z1, x, y))
    return s


def jetson_dummy():
    """Simplified dev kit (board, ports, heatsink+fan, 40-pin) for fit checks and previews."""
    parts = [_box(0, J_L, 0, J_W, 0, J_T)]
    for x0, x1, h in IO_PORTS.values():
        parts.append(_box(x0, x1, -1.5, 14.0, J_TOP, J_TOP + h))
    hx0, hx1, hy0, hy1 = HEATSINK
    parts.append(_box(hx0, hx1, hy0, hy1, J_TOP + 10.5, FAN_TOP))
    x0, x1, y0, y1, h = HEADER_40
    parts.append(_box(x0, x1, y0, y1, J_TOP, J_TOP + h))
    parts.append(_box(13, 83, 30, 75, J_TOP + 3, J_TOP + 10.5))   # module
    return parts


def _vent_slots(axis, fixed0, fixed1, span, z0, z1, w=3.0, pitch=6.0):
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
    x0, x1, y0, y1 = _outer()
    tray = _outline(FLOOR_BOT, LID_UNDER)
    tray = tray.cut(_box(CX0, CX1, CY0, CY1, FLOOR_TOP, LID_UNDER + 1))
    # floor tabs with slots, for bolting the case to the car
    for s, xe in ((-1, x0), (1, x1)):
        tab = _box(min(xe, xe + s * FOOT_W), max(xe, xe + s * FOOT_W), y0 + 10, y1 - 10, FLOOR_BOT, FLOOR_TOP)
        for yc in (y0 + 20, y1 - 20):
            xc = xe + s * FOOT_W / 2
            slot = (cq.Workplane("XY", origin=(xc, yc, FLOOR_BOT - 1))
                    .slot2D(FOOT_SLOT[1], FOOT_SLOT[0], 90).extrude(C_FLOOR + 2))
            tab = tab.cut(slot)
        tray = tray.union(tab)
    # board standoffs (M2.5 self-tapping)
    for x, y in JETSON_HOLES:
        tray = tray.union(_cyl_z(J_STANDOFF_D, FLOOR_TOP - 0.1, 0.0, x, y))
        tray = tray.cut(_cyl_z(M25_PILOT_D, FLOOR_BOT + 0.8, 1.0, x, y))
    # lid screw pilots in the pillars
    for x, y in _pillar_xy():
        tray = tray.cut(_cyl_z(M3_PILOT_D, LID_UNDER - 12, LID_UNDER + 1, x, y))
    # I/O edge: one window per connector (overlapping windows merge)
    for px0, px1, h in IO_PORTS.values():
        tray = tray.cut(_box(px0 - PORT_MARGIN, px1 + PORT_MARGIN, y0 - 1, CY0 + 1,
                             0.5, J_TOP + h + PORT_MARGIN))
    # 40-pin header side: window for jumper wires
    hx0, hx1, hy0, hy1, hh = HEADER_40
    tray = tray.cut(_box(CX1 - 1, x1 + 1, hy0 - 2, hy1 + 2, 0.5, J_TOP + hh + 6))
    # back edge: button header + microSD access
    tray = tray.cut(_box(BUTTONS[0] - 3, BUTTONS[1] + 3, CY1 - 1, y1 + 1, 0.5, J_TOP + 11))
    # exhaust vents at heatsink height
    vz0, vz1 = J_TOP + 13.5, LID_UNDER - 3
    tray = tray.cut(_vent_slots("y", x0 - 1, CX0 + 1, (CY0 + 6, CY1 - 6), J_TOP + 3, vz1))       # left wall
    tray = tray.cut(_vent_slots("y", CX1 - 1, x1 + 1, (CY0 + 6, CY1 - 6), vz0 + 4, vz1))        # right wall, above header window
    tray = tray.cut(_vent_slots("x", CY1 - 1, y1 + 1, (CX0 + 6, CX1 - 6), vz0, vz1))            # back wall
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
            if (x * x + y * y) ** 0.5 + r_hex <= d / 2:
                pts.append((cx + x, cy + y))
            x += px
        y += py
        j += 1
    return (cq.Workplane("XY", origin=(0, 0, z0)).pushPoints(pts)
            .polygon(6, 2 * r_hex).extrude(z1 - z0)), len(pts)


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
    lid = _outline(LID_UNDER, LID_TOP)
    # locating lip inside the walls
    lip = _box(CX0 + 0.3, CX1 - 0.3, CY0 + 0.3, CY1 - 0.3, LID_UNDER - 2.0, LID_UNDER + 0.1)
    lip = lip.cut(_box(CX0 + 1.8, CX1 - 1.8, CY0 + 1.8, CY1 - 1.8, LID_UNDER - 3, LID_UNDER + 1))
    lid = lid.union(lip)
    for x, y in _pillar_xy():
        lid = lid.cut(_cyl_z(M3_CLEAR_D, LID_UNDER - 1, LID_TOP + 1, x, y))
    # fan intake grille (stays inside the lip)
    grille, _ = _hex_grille(FAN_CENTER[0], FAN_CENTER[1], GRILLE_D, LID_UNDER - 3, LID_TOP + 1)
    lid = lid.cut(grille.intersect(_box(CX0 + 2.5, CX1 - 2.5, CY0 + 2.5, CY1 - 2.5, LID_UNDER - 4, LID_TOP + 2)))
    # stand bolts: M3 through, hex nut traps in bosses under the lid
    boss_h = 3.0
    for x, y in _stand_bolts_board():
        lid = lid.union(_cyl_z(10.0, LID_UNDER - boss_h, LID_UNDER + 0.1, x, y))
        lid = lid.cut(_cyl_z(M3_CLEAR_D, LID_UNDER - boss_h - 1, LID_TOP + 1, x, y))
        lid = lid.cut(cq.Workplane("XY", origin=(x, y, LID_UNDER - boss_h - 1))
                      .polygon(6, M3_NUT_AF / 0.8660254).extrude(M3_NUT_H + 1))
    return lid


# ================================================================ assembly / export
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
PLATE = {"jetson_tray": (70.5, 53.5), "jetson_lid": (63.7, 160.7), "stand": (168.0, 19.0),
         "camera_front": (167.5, 70.8), "camera_back": (167.5, 133.5)}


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
