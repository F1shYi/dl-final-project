"""Guidance-scale schedules lambda[B, K, T] for exploration/infer_scheduled_cfg.py.

A schedule is requested with  --method scheduled --schedule KIND SOURCE.

Schedules derived from the lambda_t trace of another run of the same benchmark and seed (SOURCE = its
`method/hyper-parameters`), used as controls for adaptive guidance -- they keep its amount of guidance but
change where it is applied:
    replay      the recorded lambda_t itself (identical tokens: a consistency check)
    shuffle     lambda_t permuted over time, independently per clip (codebooks stay together)
    block       the same, permuting blocks of 25 frames (0.5 s), which keeps short-range structure
    other       the lambda_t of another clip of the batch
    mean        the average lambda_t over the clips of the batch (keeps only the position profile)
    codebook    one constant per codebook: its mean lambda_t
    inverted    lambda_max + 1 - lambda_t (high where the adaptive rule was low)

Schedules derived from the melody itself (SOURCE = "lo=..,hi=..,pre=..,post=.."), which is known in advance:
    window      scale `lo` from `pre` seconds before to `post` seconds after every change of pitch class in the
                target melody, `hi` everywhere else (lo > hi puts the guidance around the changes instead)
                With `peak`, the `post` seconds after a change get the scale `peak` instead: guidance is held
                back before a change and released at it.
                With `cb` (e.g. cb=0, cb=123) only these codebooks get the window.
                With `frac` the window before a change covers at most this share of the note that ends there.
                With `until` the window stops this many seconds before the change.
    cwindow     as `window`, with the changes read from the conditioning chromagram instead of the notes
    random      the same number of windows of the same length at random times (control for `window`)
    span        scale `lo` from `start` to `end` seconds of the clip, `hi` elsewhere (a scale by absolute position)
"""
import numpy as np
import torch

FRAME_RATE = 50


def _source_trace(job, clips):
    """lambda_t [B, K, T] recorded by the source run for these clips."""
    from eval.runner import RUNS
    traces = {}
    for path in (RUNS / job["benchmark"] / job["schedule"]["source"] / f"seed{job['seed']}" / "batches").glob("b*.npz"):
        z = np.load(path)
        traces.update(zip((str(c) for c in z["clips"]), z["trace_lam"]))
    return torch.from_numpy(np.stack([traces[clip["clip"]] for clip in clips]))


CHROMA_HOP = 4096 / 32000  # seconds between frames of the conditioning chromagram


def changes(clip, from_chroma=False):
    """Times (s) at which the target melody changes pitch class: from its notes, or (`from_chroma`, and whenever
    a clip has no notes) from the conditioning chromagram itself, which every melody input has."""
    if from_chroma or "notes" not in clip:
        chroma = np.asarray(clip["chroma"])
        return ((np.nonzero(chroma[1:] != chroma[:-1])[0] + 0.5) * CHROMA_HOP).tolist()  # between two frame centres
    notes = clip["notes"]
    return [on for (on, _, p), (_, _, q) in zip(notes[1:], notes[:-1]) if p % 12 != q % 12]


def build(job, batch_id, clips, n_codebooks=4):
    kind, source = job["schedule"]["kind"], job["schedule"]["source"]
    n_frames = int(clips[0]["duration"] * FRAME_RATE)
    if kind == "span":  # a scale by absolute position: `lo` from `start` to `end` seconds of the clip, `hi` elsewhere
        p = {k: float(v) for k, v in (item.split("=") for item in source.split(","))}
        t = torch.arange(n_frames) / FRAME_RATE
        lam = torch.full((len(clips), n_codebooks, n_frames), p["hi"])
        lam[:, :, (t >= p["start"]) & (t < p["end"])] = p["lo"]
        return lam
    if kind in ("window", "random", "cwindow"):
        p = dict(item.split("=") for item in source.split(","))
        codebooks = [int(k) for k in p.pop("cb", "0123")]  # the codebooks the window applies to
        p = {k: float(v) for k, v in p.items()}
        lam = torch.full((len(clips), n_codebooks, n_frames), p["hi"])
        t = torch.arange(n_frames) / FRAME_RATE
        rng = np.random.default_rng(1000 * job["seed"] + batch_id)
        for i, clip in enumerate(clips):
            times = changes(clip, from_chroma=kind == "cwindow")
            if kind == "random":  # as many windows of the same length, at random times (control)
                times = rng.uniform(p["pre"], clip["duration"] - p["post"], len(times))
            previous = 0.0
            for change in sorted(times):
                start = change - p["pre"]
                if "frac" in p:  # at most this share of the note that ends at the change
                    start = max(start, change - p["frac"] * (change - previous))
                end = change - p.get("until", 0.0)  # with `until` the window stops this long before the change
                for k in codebooks:
                    lam[i, k, (t >= start) & (t < end)] = p["lo"]
                    lam[i, k, (t >= change) & (t < change + p["post"])] = p.get("peak", p["lo"])
                previous = change
        return lam

    lam = _source_trace(job, clips)
    B, K, T = lam.shape
    rng = np.random.default_rng(1000 * job["seed"] + batch_id)
    if kind == "replay":
        return lam
    if kind == "shuffle":
        return torch.stack([x[:, rng.permutation(T)] for x in lam])
    if kind == "block":
        blocks = np.arange(T).reshape(-1, 25)
        return torch.stack([x[:, blocks[rng.permutation(len(blocks))].reshape(-1)] for x in lam])
    if kind == "other":
        return lam.roll(1, dims=0)
    if kind == "mean":
        return lam.mean(0, keepdim=True).expand(B, -1, -1).clone()
    if kind == "codebook":
        return lam.mean(dim=(0, 2), keepdim=True).expand(B, -1, T).clone()
    if kind == "inverted":
        return lam.max() + 1 - lam
    raise ValueError(f"unknown schedule kind: {kind}")
