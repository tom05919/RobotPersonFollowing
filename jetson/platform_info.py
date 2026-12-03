"""What the Jetson is running, for the records that runs and benchmarks keep.

Every lookup is best-effort: a missing tool or package gives None, never an error,
so the same code runs on the Mac.
"""
import platform
import subprocess
from pathlib import Path


def _version(module):
    try:
        return __import__(module).__version__
    except Exception:
        return None


def _command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip() or None
    except Exception:
        return None


def _file(path):
    try:
        return Path(path).read_text().strip() or None
    except OSError:
        return None


def platform_info():
    info = {
        "host": platform.node(),
        "python": platform.python_version(),
        "l4t": _file("/etc/nv_tegra_release"),          # JetPack's L4T release line
        "power_mode": _command("nvpmodel", "-q"),       # e.g. "NV Power Mode: MAXN_SUPER"
        "torch": _version("torch"),
        "ultralytics": _version("ultralytics"),
        "tensorrt": _version("tensorrt"),
        "onnxruntime": _version("onnxruntime"),
        "opencv": _version("cv2"),
    }
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["cuda"] = info["gpu"] = None
    return info
