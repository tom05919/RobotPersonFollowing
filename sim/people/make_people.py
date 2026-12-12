#!/usr/bin/env python3
"""Make the sim's people: Microsoft Rocketbox avatars (MIT licence,
github.com/microsoft/Microsoft-Rocketbox), posed standing and through a walk
cycle by Blender, as textured OBJs MuJoCo can load.

    python3 sim/people/make_people.py            every avatar in AVATARS
    python3 sim/people/make_people.py --phases 8

Needs Blender (brew install --cask blender). Downloads each avatar's FBX and
colour textures (about 42 MB each) into sim/people/assets/rocketbox/ the first
time, and writes sim/people/assets/<avatar>/ (stand/, walk0/ ..., textures,
avatar.json). sim/people/assets/ is not in git: rerun this to rebuild it.
"""
import argparse
import subprocess
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
SOURCE = "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/master/Assets/Avatars/Adults"
# Avatar folder: its texture prefix. Add more from the repo's Assets/Avatars/Adults.
AVATARS = {"Male_Adult_01": "m002", "Female_Adult_01": "f001",         # white stripes, pink
           "Male_Adult_06": "m011", "Male_Adult_10": "m024",           # red shirt, dark red jacket
           "Male_Adult_08": "m014", "Female_Adult_17": "f006"}         # light blue, green


def fetch(name, prefix):
    """The avatar's FBX, downloaded once with its colour textures."""
    d = ASSETS / "rocketbox" / name
    files = [f"Export/{name}.fbx"] + [f"Textures/{prefix}_{t}_color.tga" for t in ("body", "head", "opacity")]
    for f in files:
        path = d / f
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print("downloading", f"{SOURCE}/{name}/{f}")
            urllib.request.urlretrieve(f"{SOURCE}/{name}/{f}", path)
    return d / f"Export/{name}.fbx"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--phases", type=int, default=8, help="walk poses per stride")
    p.add_argument("avatars", nargs="*", default=list(AVATARS))
    a = p.parse_args()
    for name in a.avatars:
        fbx = fetch(name, AVATARS[name])
        out = subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(HERE / "blender_pose.py"),
                              "--", str(fbx), str(ASSETS / name), str(a.phases)],
                             capture_output=True, text=True)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith(("avatar", "Error", "Traceback"))]
        print("\n".join(lines) or out.stdout[-2000:] + out.stderr[-2000:])
        if out.returncode != 0 or not (ASSETS / name / "avatar.json").exists():
            raise SystemExit(f"Blender failed on {name}")


if __name__ == "__main__":
    main()
