"""Project locations. Paths stored in manifests and configs are relative to ROOT."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
OUTPUTS = ROOT / "outputs"
MANIFESTS = OUTPUTS / "manifests"
