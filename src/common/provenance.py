"""What exactly produced a run: code versions, model and package versions."""
import hashlib
import platform
import subprocess

import numpy
import torch
import torchaudio

from common.paths import ROOT


def sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def describe():
    clone = ROOT / "src" / "musicgen"
    git = lambda *args: subprocess.run(["git", "-C", str(clone), *args], capture_output=True, text=True).stdout.strip()
    return {
        "audiocraft_commit": git("rev-parse", "HEAD"),
        "audiocraft_pristine": git("status", "--porcelain") == "",
        "inference_files": {p.name: sha1(p) for pattern in ("infer_*.py", "exploration/infer_*.py")
                            for p in sorted((ROOT / "src").glob(pattern))},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchaudio": torchaudio.__version__, "numpy": numpy.__version__},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
