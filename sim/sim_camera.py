"""The sim robot's camera, rendered: what the follow app gets on the robot.

Each person in a scene is a Rocketbox avatar (sim/people/make_people.py)
walking their route through a baked walk cycle, or standing. The camera sits
on the mast, fixed to the chassis, so it tilts as the robot balances. Each
frame is rendered at the real camera's 1280 x 720 and passed through JPEG,
as the camera's MJPEG stream is, so the app sees an ordinary BGR picture: no
boxes, numbers or distances come with it.

    cam = SimCamera(robot, scene)         # after the robot is built with mjcf()'s parts
    cam.place_people(t)                   # every tick
    image = cam.render()                  # BGR, like cv2.VideoCapture gives

The LiDAR doesn't see the avatars (geom group 4, left out of its rays); it
sees the leg cylinders sim_world.py has always drawn, which the camera
doesn't render (group 2).
"""
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PEOPLE = HERE / "people" / "assets"
LOOKS = ("Male_Adult_01", "Female_Adult_01")   # person 0, then the rest in turn

W, H = 1280, 720                 # the robot's camera (jetson/follow_person.py WIDTH, HEIGHT)
HFOV_DEG = 100.0                 # the app's assumption (geometry.HFOV_DEG); MEASURE on the robot
HEIGHT = 0.40                    # lens above the floor (geometry.CAM_HEIGHT_M)
PITCH_DEG = 10.0                 # aimed this far above level standing still; the robot's looks up too
AXLE_HEIGHT = 0.0335             # the chassis origin (sim/balance_car.xml)
JPEG_QUALITY = 85                # the camera streams MJPEG
STEP_HZ = 0.9                    # strides a second, as sim_world.py's legs
AVATAR_GROUP = 4
# How MuJoCo reads the clothes' colours. "auto" turns them to linear light and never
# back, so they come out too dark and too strong: a pink shirt of saturation 118
# is drawn at 185, like a red one; TRUE_COLOURS draws it at 115 (2026-12-12).
# target_lock.py's thresholds were fitted on "auto" pictures, so that stays the
# default; run_voice.py, which goes by shirt colours, uses the true ones.
TEXTURE_COLOURS, TRUE_COLOURS = "auto", "linear"
PARK = (0.0, 0.0, -20.0)         # where unused poses wait, under the floor


def looks_for(scene):
    """The avatar for each person: scene.looks if it gives them, else LOOKS in turn."""
    given = getattr(scene, "looks", ()) or ()
    return [given[i] if i < len(given) else LOOKS[0 if i == 0 else 1 + (i - 1) % (len(LOOKS) - 1)]
            for i in range(len(scene.people))]


def _avatar(name):
    d = PEOPLE / name
    info_path = d / "avatar.json"
    if not info_path.exists():
        raise SystemExit(f"No {info_path}: run python3 sim/people/make_people.py first")
    return d, json.loads(info_path.read_text())


def mjcf(scene):
    """(assets, worldbody) MJCF for the rendered people, the lights and the camera."""
    assets, bodies, done = [], [], set()
    looks = looks_for(scene)
    for name in dict.fromkeys(looks):
        d, info = _avatar(name)
        for mat in info["materials"]:
            tex = info["textures"].get(mat)
            if tex:
                assets.append(f'<texture name="{name}_{mat}" type="2d" colorspace="{TEXTURE_COLOURS}" '
                              f'file="{d / tex}"/>')
                assets.append(f'<material name="{name}_{mat}" texture="{name}_{mat}" specular="0.1" shininess="0.1"/>')
            else:
                assets.append(f'<material name="{name}_{mat}" rgba=".3 .25 .2 1"/>')
            for pose in ["stand"] + [f"walk{k}" for k in range(info["phases"])]:
                assets.append(f'<mesh name="{name}_{pose}_{mat}" file="{d / pose / (mat + ".obj")}"/>')
        done.add(name)
    for i, name in enumerate(looks):
        _, info = _avatar(name)
        for pose in ["stand"] + [f"walk{k}" for k in range(info["phases"])]:
            geoms = "".join(f'<geom type="mesh" mesh="{name}_{pose}_{mat}" material="{name}_{mat}" '
                            f'group="{AVATAR_GROUP}" contype="0" conaffinity="0" mass="0"/>'
                            for mat in info["materials"])
            bodies.append(f'<body name="avatar{i}_{pose}" mocap="true" pos="{PARK[0]} {PARK[1]} {PARK[2]}">'
                          f'{geoms}</body>')
    assets.append('<texture name="ceiling" type="skybox" builtin="gradient" rgb1=".86 .86 .84" '
                  'rgb2=".55 .55 .53" width="256" height="256"/>')
    fovy = 2 * math.degrees(math.atan(math.tan(math.radians(HFOV_DEG) / 2) * H / W))
    bodies.append('<light directional="true" pos="0 0 6" dir="0.25 0.15 -1" diffuse=".45 .45 .45" '
                  'specular=".05 .05 .05" castshadow="true"/>')
    bodies.append(f'<body name="camera_rig" mocap="true" pos="0 0 {HEIGHT}">'
                  f'<camera name="robot_camera" fovy="{fovy:.4f}"/></body>')
    return "\n    ".join(assets), "\n    ".join(bodies)


class SimCamera:
    def __init__(self, robot, scene, rest_pitch):
        """robot: balance_sim.Robot built with mjcf()'s parts. rest_pitch: robot.pitch_deg() standing."""
        self.model, self.data = robot.model, robot.data
        self.scene = scene
        self.rest_pitch = rest_pitch
        self.looks = looks_for(scene)
        self.poses = {}
        self.shown = {}
        for i, name in enumerate(self.looks):
            _, info = _avatar(name)
            names = ["stand"] + [f"walk{k}" for k in range(info["phases"])]
            self.poses[i] = {p: self.model.body(f"avatar{i}_{p}").mocapid[0] for p in names}
            self.shown[i] = None
        self.phases = {i: len(p) - 1 for i, p in self.poses.items()}
        self.rig = self.model.body("camera_rig").mocapid[0]
        self.cam = self.model.camera("robot_camera").id
        self.chassis = self.model.body("chassis").id
        self.model.vis.map.znear = 0.002          # a person a step away isn't clipped
        self.model.vis.headlight.ambient[:] = 0.25
        self.model.vis.headlight.diffuse[:] = 0.20
        floor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")
        if floor >= 0:
            self.model.mat_rgba[floor] = (0.55, 0.55, 0.53, 1.0)    # a grey office floor, not white
        self.model.vis.headlight.specular[:] = 0.0
        self.model.vis.quality.shadowsize = 4096
        self.renderer = mujoco.Renderer(self.model, H, W)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[2] = 0              # the LiDAR's leg cylinders
        self.option.geomgroup[3] = 0              # collision shapes
        self.option.geomgroup[AVATAR_GROUP] = 1   # the people (MuJoCo hides groups 3-5 unless asked)
        self.f = (W / 2) / math.tan(math.radians(HFOV_DEG) / 2)

    # ---- people
    def place_people(self, t):
        for i, route in enumerate(self.scene.people):
            x, y, heading, speed = route.state(t)
            if speed < 0.05:
                pose = "stand"
            else:
                pose = f"walk{int((STEP_HZ * t % 1.0) * self.phases[i]) % self.phases[i]}"
            ids = self.poses[i]
            if self.shown[i] not in (None, pose):
                self.data.mocap_pos[ids[self.shown[i]]] = PARK
            self.data.mocap_pos[ids[pose]] = (x, y, 0.0)
            self.data.mocap_quat[ids[pose]] = (math.cos(heading / 2), 0.0, 0.0, math.sin(heading / 2))
            self.shown[i] = pose

    # ---- camera
    def lens(self):
        """Lens position and rotation (columns: forward, left, up), fixed to the
        chassis and aimed PITCH_DEG above level when the robot stands still."""
        rot = self.data.xmat[self.chassis].reshape(3, 3)
        centre = self.data.xpos[self.chassis] + rot @ np.array([0.0, 0.0, HEIGHT - AXLE_HEIGHT])
        a = math.radians(self.rest_pitch + PITCH_DEG)            # as sim/check_follow.py
        up = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
        return centre, rot @ up

    def render(self):
        centre, r = self.lens()
        cam_axes = np.column_stack([-r[:, 1], r[:, 2], -r[:, 0]])   # MuJoCo: x right, y up, looking down -z
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, cam_axes.flatten())
        self.data.mocap_pos[self.rig] = centre
        self.data.mocap_quat[self.rig] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.option)
        rgb = self.renderer.render()
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)

    def close(self):
        """Give the renderer back here: it holds an OpenGL lock that only this thread can let go."""
        self.renderer.close()

    def project(self, points):
        """World points (N x 3) -> pixels (u, v) through the lens; NaN behind it."""
        centre, r = self.lens()
        rel = (np.asarray(points, dtype=float) - centre) @ r       # forward, left, up
        fwd = rel[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(fwd > 0.05, W / 2 - self.f * rel[:, 1] / fwd, np.nan)
            v = np.where(fwd > 0.05, H / 2 - self.f * rel[:, 2] / fwd, np.nan)
        return u, v
