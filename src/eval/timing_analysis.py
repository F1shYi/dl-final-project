"""How early does the generated melody change notes?  (the anticipation caused by guidance)

    python -I -m eval.timing_analysis <run> [<run> ...]
    python -I -m eval.timing_analysis --calibrate pop909_final      # the same measurement on the melodies themselves

For every clean change of pitch class A -> B in the target melody (both notes at least 0.25 s long), look at the
predominant-f0 track of the generated audio (10 ms frames) around the time of the change and measure, frame by
frame, how often it shows the new note B and how often the old note A. With perfect timing the two curves cross
at 0 ms; a crossing at -150 ms means the generated melody changes note 150 ms early.

`--calibrate` checks the zero of this scale: it renders the conditioning melodies as audio and passes them through
the measurement chain of the generated clips (demucs stems -> f0 track -> best shift / note-change profile).
"""
import json
import pathlib
import sys

import numpy as np

from common.paths import OUTPUTS
from eval.runner import RUNS, load_manifest

HALF = 40  # frames (10 ms) on either side of a change
ANALYSIS = OUTPUTS / "analysis"


def profile(rows, tracks):
    """Share of f0 frames on the new / on the old note around the clean note changes of the target melodies.
    rows: manifest rows with their notes; tracks: pitch class per 10 ms frame, one track per row."""
    new, old, n = np.zeros(2 * HALF + 1), np.zeros(2 * HALF + 1), 0
    for row, pc in zip(rows, tracks):
        for (a_on, a_off, a), (b_on, b_off, b) in zip(row["notes"][:-1], row["notes"][1:]):
            f = int(round(b_on * 100))
            clean = a % 12 != b % 12 and abs(b_on - a_off) < 1e-3 and min(a_off - a_on, b_off - b_on) >= 0.25
            if clean and HALF <= f < len(pc) - HALF:
                window = pc[f - HALF:f + HALF + 1]
                new += window == b % 12
                old += window == a % 12
                n += 1
    new, old = new / n, old / n
    ahead = np.nonzero(new > old)[0]
    return {"changes": n, "ms": (10 * np.arange(-HALF, HALF + 1)).tolist(), "new": new.round(4).tolist(),
            "old": old.round(4).tolist(), "crossing_ms": int(10 * (ahead[0] - HALF)) if len(ahead) else None}


def transition_profile(run):
    """The note-change profile of one run, also written to outputs/analysis/timing_<run>.json."""
    run = pathlib.Path(run).resolve()
    rows = {row["clip"]: row for row in load_manifest(json.load(open(run / "config.json"))["benchmark"])}
    z = np.load(run / "feat" / "f0.npz")
    result = {"run": str(run.relative_to(RUNS)), **profile([rows[str(clip)] for clip in z["clips"]], z["pc"])}
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    name = "timing_" + "_".join(run.relative_to(RUNS).parts).replace("=", "") + ".json"
    json.dump(result, open(ANALYSIS / name, "w"))
    return result


def calibrate(benchmark, step=4):
    """The measurement applied to the conditioning melodies themselves (every `step`-th clip): what a perfectly
    timed, perfectly accurate output would read. Needs a GPU."""
    import torch

    from eval.metrics import LAGS, f0_targets, lag_curves
    from eval.data_pop909 import render_sine
    from eval.features import Extractors

    rows = load_manifest(benchmark)[::step]
    extract = Extractors("cuda")
    wav = torch.stack([torch.from_numpy(render_sine(row["notes"], row["duration"])) for row in rows])
    stem_chroma, _, stems = extract.chroma(wav)  # the melody front-end the generated clips go through
    pc = extract.f0(stems)
    curve = lag_curves(pc, f0_targets(rows, pc.shape[1])[0]).mean(0)
    target, voiced = np.array([row["chroma"] for row in rows]), np.array([row["voiced"] for row in rows], dtype=bool)
    result = {"benchmark": benchmark, "clips": len(rows), **profile(rows, pc),
              "best_shift_ms": int(10 * LAGS[curve.argmax()]), "note_accuracy_at_best_shift": float(curve.max()),
              "adherence_frame_exact": float(((np.asarray(stem_chroma) == target) & voiced).sum() / voiced.sum())}
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(ANALYSIS / f"timing_calibration_{benchmark}.json", "w"))
    return result


def _share(result, ms):
    return result["new"][result["ms"].index(ms)]


if __name__ == "__main__":
    if sys.argv[1] == "--calibrate":
        r = calibrate(sys.argv[2])
        print(f"the conditioning melodies of {r['clips']} clips through the measurement chain: best shift "
              f"{r['best_shift_ms']:+d} ms, note accuracy {r['note_accuracy_at_best_shift']:.3f}, frame-exact adherence "
              f"{r['adherence_frame_exact']:.3f} | {r['changes']} note changes: the new note overtakes the old one at "
              f"{r['crossing_ms']:+d} ms; share on the new note at -100/0/+100 ms: "
              f"{_share(r, -100):.2f} {_share(r, 0):.2f} {_share(r, 100):.2f}")
        sys.exit()
    for path in sys.argv[1:]:
        r = transition_profile(path)
        print(f"{r['run']:60s} {r['changes']} changes | new note overtakes the old one at {r['crossing_ms']:+d} ms | "
              f"share on the new note at -200/-100/0/+100 ms: "
              f"{_share(r, -200):.2f} {_share(r, -100):.2f} {_share(r, 0):.2f} {_share(r, 100):.2f}")
