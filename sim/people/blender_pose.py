"""Blender side of sim/people/make_people.py: pose a Rocketbox avatar and write
one textured OBJ per material for each pose.

    Blender -b --factory-startup --python blender_pose.py -- AVATAR.fbx OUT_DIR PHASES

Poses: "stand" (arms down) and walk0..walk<PHASES-1>, one stride cut into
PHASES steps (left thigh forward at walk<PHASES/4>). Each pose goes to
OUT_DIR/<pose>/<material>.obj in metres, z up, feet on z=0, facing +x. The
colour textures go to OUT_DIR/<material>_color.png (1024 px), and
OUT_DIR/avatar.json lists the materials and pose heights.

The rig is 3ds Max Biped ("Bip01 L Thigh" ...). Limbs are aimed at world
directions (from the hip or shoulder to the next joint), so the bones' own
axes don't matter.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
fbx, out, phases = Path(argv[0]), Path(argv[1]), int(argv[2])
out.mkdir(parents=True, exist_ok=True)
textures = fbx.parent.parent / "Textures"

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(fbx))
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
bones = arm.pose.bones
NEXT = {"UpperArm": "Forearm", "Forearm": "Hand", "Thigh": "Calf", "Calf": "Foot"}

THIGH_SWING = math.radians(20)      # each thigh, fore and aft, at mid-stride
KNEE_SWING = math.radians(40)       # knee bend of the leg swinging forward
ARM_SWING = math.radians(12)        # each arm, opposite its leg
ARM_OUT = 0.18                      # arms hang this far out from the body (tan of the angle)


def world(v):
    return arm.matrix_world @ v


def aim(name, direction):
    """Turn pose bone `name` about its head so the limb (to the next joint) points along `direction`."""
    pb = bones.get(name)
    if pb is None:
        return
    bpy.context.view_layer.update()
    head = world(pb.head)
    nxt = next((name.replace(k, v) for k, v in NEXT.items() if k in name), None)
    now = (world(bones[nxt].head) if nxt and bones.get(nxt) else world(pb.tail)) - head
    q = now.rotation_difference(Vector(direction).normalized())
    turn = Matrix.Translation(head) @ q.to_matrix().to_4x4() @ Matrix.Translation(-head)
    pb.matrix = arm.matrix_world.inverted() @ turn @ arm.matrix_world @ pb.matrix
    bpy.context.view_layer.update()


def reset():
    for pb in bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


# Which way it faces (heel to toe) and which arm is on which side, from the rest pose.
bpy.context.view_layer.update()
fwd = world(bones["Bip01 L Toe0"].head) - world(bones["Bip01 L Foot"].head)
fwd.z = 0
fwd.normalize()
right = fwd.cross(Vector((0, 0, 1))).normalized()
centre = world(bones["Bip01 Pelvis"].head)
out_of = {s: (1.0 if (world(bones[f"Bip01 {s} UpperArm"].head) - centre).dot(right) > 0 else -1.0)
          for s in ("L", "R")}
down = Vector((0, 0, -1))


def tilt(angle):
    """A limb direction `angle` forward of straight down."""
    return math.cos(angle) * down + math.sin(angle) * fwd


def pose(phase=None):
    """phase None: standing. Otherwise 0..1 through one stride."""
    reset()
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    s = 0.0 if phase is None else math.sin(2 * math.pi * phase)
    c = 0.0 if phase is None else math.cos(2 * math.pi * phase)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        thigh = sign * THIGH_SWING * s
        swinging = max(0.0, sign * c)              # this leg is coming forward
        aim(f"Bip01 {side} Thigh", tilt(thigh))
        aim(f"Bip01 {side} Calf", tilt(thigh - KNEE_SWING * swinging))
        arm_angle = -sign * ARM_SWING * s
        aim(f"Bip01 {side} UpperArm", tilt(arm_angle) + ARM_OUT * out_of[side] * right)
        aim(f"Bip01 {side} Forearm", tilt(arm_angle + math.radians(8)) + 0.5 * ARM_OUT * out_of[side] * right)
    bpy.ops.object.mode_set(mode="OBJECT")


def write_pose(name):
    """One OBJ per material for the current pose; returns the pose's height (m)."""
    dg = bpy.context.evaluated_depsgraph_get()
    yaw = math.atan2(fwd.y, fwd.x)
    face_x = Matrix.Rotation(-yaw, 4, "Z")
    parts = {}
    for o in meshes:
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        m = face_x @ o.matrix_world
        rot = m.to_3x3().normalized()
        uv = me.uv_layers.active.data if me.uv_layers.active else None
        for tri in me.loop_triangles:
            slot = o.material_slots[tri.material_index] if o.material_slots else None
            mat = slot.material.name if slot and slot.material else "none"
            v, t, n, f = parts.setdefault(mat, ([], [], [], []))
            ids = []
            for k, li in enumerate(tri.loops):
                v.append(m @ me.vertices[me.loops[li].vertex_index].co)
                t.append(tuple(uv[li].uv) if uv else (0.0, 0.0))
                n.append((rot @ Vector(tri.split_normals[k])).normalized())
                ids.append(len(v))
            f.append(ids)
        eo.to_mesh_clear()
    z0 = min(p.z for v, _, _, _ in parts.values() for p in v)
    z1 = max(p.z for v, _, _, _ in parts.values() for p in v)
    d = out / name
    d.mkdir(exist_ok=True)
    for mat, (v, t, n, f) in parts.items():
        lines = [f"v {p.x:.5f} {p.y:.5f} {p.z - z0:.5f}" for p in v]
        lines += [f"vt {a:.5f} {b:.5f}" for a, b in t]
        lines += [f"vn {q.x:.4f} {q.y:.4f} {q.z:.4f}" for q in n]
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in f]
        (d / f"{mat}.obj").write_text("\n".join(lines) + "\n")
    return z1 - z0, sorted(parts)


heights = {}
pose(None)
heights["stand"], materials = write_pose("stand")
for k in range(phases):
    pose(k / phases)
    heights[f"walk{k}"], _ = write_pose(f"walk{k}")

for mat in materials:
    src = textures / f"{mat}_color.tga"
    if src.exists():                               # Rocketbox: material m002_body -> m002_body_color.tga
        img = bpy.data.images.load(str(src))
        img.scale(1024, 1024)
        img.filepath_raw = str(out / f"{mat}_color.png")
        img.file_format = "PNG"
        img.save()
(out / "avatar.json").write_text(json.dumps({
    "materials": materials, "phases": phases, "heights": heights,
    "textures": {m: f"{m}_color.png" for m in materials if (out / f"{m}_color.png").exists()}}, indent=1))
print("avatar", out.name, "materials", materials, "heights",
      {k: round(v, 2) for k, v in heights.items()})
