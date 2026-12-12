"""The scene runner (run_app.py) tidies up after itself.

    python3 -m unittest sim/test_run_app.py      (needs the rendered people and YOLO)
"""
import dataclasses
import gc
import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

HAVE = ((HERE / "people" / "assets").is_dir() and (HERE.parent / "models" / "yolo26n.pt").is_file()
        and all(importlib.util.find_spec(m) for m in ("ultralytics", "mujoco", "cv2")))
if HAVE:
    import run_app                                       # noqa: E402
SCENE, SECONDS = "hallway", 0.1
PATIENCE_S = 10.0


class NoLooks:
    """OSNet's place, for scenes too short to tell anyone apart."""

    def looks(self, image, boxes):
        return [None] * len(boxes)


@unittest.skipUnless(HAVE, "needs sim/people/assets, models/yolo26n.pt and ultralytics")
class TestSceneEnds(unittest.TestCase):
    def test_the_next_scene_is_safe_from_this_ones_renderer(self):
        """A renderer left to the garbage collector hung run_voice.py on 2026-12-12: it was
        collected on a web request's thread, which then waited for the OpenGL lock of the
        main thread, which was waiting for that request."""
        worlds, make = [], run_app.sw.SimWorld
        short = dataclasses.replace(run_app.sw.SCENES[SCENE], seconds=SECONDS)

        def kept(*args, **kw):
            worlds.append(make(*args, **kw))
            return worlds[-1]

        with mock.patch.dict(run_app.sw.SCENES, {SCENE: short}), \
                mock.patch.object(run_app.sw, "SimWorld", kept):
            run_app.run(SCENE, record=False, device="cpu", osnet=NoLooks())
        self.assertTrue(worlds[0].frames, "the scene rendered nothing")
        worlds.clear()
        other = threading.Thread(target=gc.collect, daemon=True)
        other.start()
        other.join(PATIENCE_S)
        self.assertFalse(other.is_alive(), "collecting the old scene on another thread hung")


if __name__ == "__main__":
    unittest.main()
