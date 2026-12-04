"""Metrics of every finished run of a benchmark, computed from the cached features.

    python -I -m eval.metrics pop909_explore [--boot 1000] [--seeds 0] [--name pop909_explore]

Writes outputs/metrics/<name>.csv (one row per run = method + hyper-parameters, pooled over its seeds) and
outputs/metrics/<name>_boot.npz (bootstrap replicates of the main metrics, paired across runs); the name is the
benchmark unless given.

Melody adherence (higher is better)
    adh_stem     share of melody frames whose pitch class, read from the generated audio by MusicGen's own
                 conditioner (demucs vocals+other stems -> argmax chroma), equals the target       [primary]
    adh_f0       share of melody frames (10 ms) where the predominant f0 of the stems has the target pitch class;
                 adh_f0_post = within 250 ms after a pitch-class change, adh_f0_sus = the remaining frames
    adh_mix      the official MusicGen chroma-cosine metric: argmax chroma of the full mix vs the reference
    adh_stem_c, adh_mix_c
                 the same two with a constant offset removed: each clip is read at its best whole-frame lag
                 (-2 .. +1 frames of 128 ms). Guided MusicGen plays the melody one conditioning frame early, which
                 the frame-exact numbers count as errors. offset_frames: the mean best lag (negative = early),
                 offset_early: share of clips whose best lag is negative
    adh_stem_in  as adh_stem on melody frames at least two frames away from any change of the target pitch class:
                 the pitch alone, whatever the timing
Timing of the melody (guidance tends to make notes arrive early)
    adh_tol      as adh_stem, but a frame also counts if it matches the target one chroma frame (128 ms) earlier or later
    lag_ms       time shift of the generated melody against the target that maximises the f0 accuracy
                 (negative = the generated notes come early); adh_f0_lag: the f0 accuracy at that shift
Audio quality (lower is better for distances, higher for scores)
    fad_vgg      Frechet audio distance on VGGish embeddings (audioldm_eval settings) to real music  [primary]
    fad_clap     Frechet distance on LAION-CLAP embeddings;  kd_clap: kernel distance (x1000) on the same
    pq, ce, cu   audiobox-aesthetics production quality / content enjoyment / usefulness;  clap_text: CLAP
                 text-audio cosine;  se: SongEval, mean of its five aesthetic scores (se_mus: musicality)
Guidance actually applied
    lam          mean guidance scale over all sampled tokens (lam_k0..3 per codebook); s_k0..3: mean KL evidence
    tail         share of sampled tokens that both models gave less than 1e-4;  ent: entropy of the sampled
                 distribution;  d_tok: mean evidence of the sampled tokens
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")  # many processes, small matrices

import argparse  # noqa: E402
import multiprocessing  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.paths import OUTPUTS  # noqa: E402
from eval import stats  # noqa: E402
from eval.features import REFERENCE  # noqa: E402
from eval.runner import RUNS, load_manifest  # noqa: E402

BOOT_METRICS = ("adh_stem", "adh_stem_c", "adh_stem_in", "adh_mix", "adh_mix_c", "adh_tol", "adh_f0", "pq", "ce", "cu",
                "se", "se_mus", "clap_text")
LAGS = np.arange(-30, 31)  # shifts of the f0 track against the target, in 10 ms frames
FRAME_LAGS = np.array([0, -1, 1, -2])  # whole chroma frames (128 ms) tried per clip; ties go to the first
EDGE = 2  # frames left out at both ends, so that every lag is scored on the same target frames
_shared = {}


def f0_targets(rows, n_frames, hop=0.01, post=0.25, reference=None):
    """Target pitch class per 10 ms frame (-1 = rest) and the mask of frames right after a pitch-class change.

    The target comes from the melody notes when the benchmark has them, otherwise from `reference`, the f0 track of
    the source audio ([N, n_frames], -1 = unvoiced)."""
    t = np.arange(n_frames) * hop
    target, after_change = -np.ones((len(rows), n_frames), dtype=np.int8), np.zeros((len(rows), n_frames), dtype=bool)
    if "notes" not in rows[0]:
        target = reference.astype(np.int8)
        changed = np.zeros_like(after_change)
        changed[:, 1:] = (target[:, 1:] != target[:, :-1]) & (target[:, 1:] >= 0)
        for shift in range(int(post / hop)):
            after_change[:, shift:] |= changed[:, :n_frames - shift]
        return target, after_change
    for i, row in enumerate(rows):
        previous = None
        for on, off, pitch in row["notes"]:
            target[i, (t >= on) & (t < off)] = pitch % 12
            if pitch % 12 != previous:
                after_change[i, (t >= on) & (t < min(off, on + post))] = True
            previous = pitch % 12
    return target, after_change


def lag_curves(pc, target):
    """Per clip, the f0 pitch-class accuracy when the generated track is read `lag` frames later than the target:
    [N, len(LAGS)]. A melody generated 150 ms early scores best at lag = -15."""
    n_frames = target.shape[1]
    curves = np.zeros((len(target), len(LAGS)))
    for j, lag in enumerate(LAGS):
        t = np.arange(max(0, -lag), min(n_frames, n_frames - lag))  # target frames whose shifted partner exists
        melody = target[:, t] >= 0
        curves[:, j] = ((pc[:, t + lag] == target[:, t]) & melody).sum(1) / np.maximum(melody.sum(1), 1)
    return curves


def lagged_accuracy(x, target, mask, lags=FRAME_LAGS):
    """[N, len(lags)]: per clip, the share of masked target frames t with x[t + lag] == target[t]. A melody that is
    generated one frame early scores best at lag = -1."""
    t = np.arange(EDGE, target.shape[1] - EDGE)
    count = np.maximum(mask[:, t].sum(1), 1)[:, None]
    return np.stack([((x[:, t + lag] == target[:, t]) & mask[:, t]).sum(1) for lag in lags], 1) / count


def interior(target, voiced, distance=2):
    """Mask of the voiced frames at least `distance` frames away from any change of the target pitch class."""
    change = np.zeros_like(voiced)
    change[:, 1:] = target[:, 1:] != target[:, :-1]  # frame f differs from frame f - 1
    near = np.zeros_like(voiced)
    for shift in range(-distance, distance):  # a change at f - distance + 1 .. f + distance
        near |= np.roll(change, shift, axis=1)
    near[:, :distance] = near[:, -distance:] = True
    return voiced & ~near


def _ratio(hit, mask):
    """Per-clip accuracy over masked frames (nan when a clip has no such frame)."""
    with np.errstate(invalid="ignore"):
        return (hit & mask).sum(-1) / mask.sum(-1)


def run_metrics(task):
    """All metrics of one run. `task` = (name, [seed dirs])."""
    name, seed_dirs = task
    rows, weights, refs = _shared["rows"], _shared["weights"], _shared["refs"]
    order = {row["clip"]: i for i, row in enumerate(rows)}
    load = lambda d, f: np.load(d / "feat" / f"{f}.npz", allow_pickle=False)
    align = lambda z: np.argsort([order[c] for c in z["clips"]])  # feature rows -> manifest order

    per_clip, vgg, clap, traces = {}, [], [], {}
    chroma_target = np.array([row["chroma"] for row in rows])
    voiced = np.array([row["voiced"] for row in rows], dtype=bool)
    for d in seed_dirs:
        z = load(d, "chroma")
        a = align(z)
        stem, mix = z["stem"][a], z["mix"][a]
        mix_target = z["ref_mix"][a] if "ref_mix" in z else chroma_target
        values = {"adh_stem": _ratio(stem == chroma_target, voiced), "adh_mix": (mix == mix_target).mean(-1)}
        padded = np.pad(chroma_target, ((0, 0), (1, 1)), mode="edge")  # target one frame earlier / later
        values["adh_tol"] = _ratio((stem == chroma_target) | (stem == padded[:, :-2]) | (stem == padded[:, 2:]), voiced)
        by_lag = lagged_accuracy(stem, chroma_target, voiced)
        values.update(adh_stem_c=by_lag.max(1), offset_frames=FRAME_LAGS[by_lag.argmax(1)].astype(float),
                      offset_early=(FRAME_LAGS[by_lag.argmax(1)] < 0).astype(float),
                      adh_mix_c=lagged_accuracy(mix, mix_target, np.ones_like(voiced)).max(1),
                      adh_stem_in=_ratio(stem == chroma_target, interior(chroma_target, voiced)))
        hit = (stem == chroma_target) & voiced
        values["pc_hits"] = np.stack([(hit & (chroma_target == pc)).sum(-1) for pc in range(12)], -1)
        values["pc_count"] = np.stack([(voiced & (chroma_target == pc)).sum(-1) for pc in range(12)], -1)
        if (d / "feat" / "f0.npz").exists():
            z = load(d, "f0")
            pc = z["pc"][align(z)]
            target, after_change = f0_targets(rows, pc.shape[1], reference=z["ref_pc"][align(z)] if "ref_pc" in z else None)
            hit, melody = pc == target, target >= 0
            values.update(adh_f0=_ratio(hit, melody), adh_f0_post=_ratio(hit, melody & after_change),
                          adh_f0_sus=_ratio(hit, melody & ~after_change), lag_curve=lag_curves(pc, target))
        z = load(d, "aesthetics")
        scores = z["scores"][align(z)]
        values.update(ce=scores[:, 0], cu=scores[:, 1], pc_=scores[:, 2], pq=scores[:, 3])
        if (d / "feat" / "songeval.npz").exists():
            z = load(d, "songeval")
            scores = z["scores"][align(z)]
            values.update(se=scores.mean(1), se_mus=scores[:, 1], se_coh=scores[:, 0])
        z = load(d, "clap")
        a = align(z)
        values["clap_text"] = z["text_score"][a]
        clap.append(z["audio"][a])
        z = load(d, "vggish")
        vgg.append(z["emb"][align(z)])
        for k, v in values.items():
            per_clip.setdefault(k, []).append(v)
        for batch in sorted((d / "batches").glob("b*.npz")):
            z = np.load(batch)
            for key in z.files:
                if key.startswith("trace_"):
                    traces.setdefault(key[6:], []).append(z[key].mean(axis=(0, 2)) * len(z["clips"]))  # per codebook
            if "trace_lpc_tok" in z.files:  # sampled tokens that both models found nearly impossible
                tail = np.maximum(z["trace_lpc_tok"], z["trace_lpu_tok"]) < np.log(1e-4)
                traces.setdefault("tail", []).append(tail.mean(axis=(0, 2)) * len(z["clips"]))
    n_seeds, n = len(seed_dirs), len(rows)
    song = {k: np.nanmean(np.stack(v), 0) for k, v in per_clip.items() if not k.startswith("pc_h") and k != "pc_count"}
    curves = song.pop("lag_curve", None)  # [N, len(LAGS)]
    vgg, clap = np.stack(vgg), np.stack(clap)  # [S, N, 10, 128], [S, N, 512]
    vgg_rows, vgg_song = vgg.reshape(-1, vgg.shape[-1]), np.tile(np.repeat(np.arange(n), vgg.shape[2]), n_seeds)
    clap_rows, clap_song = clap.reshape(-1, clap.shape[-1]), np.tile(np.arange(n), n_seeds)

    out = {"run": name, "seeds": n_seeds, "clips": n_seeds * n}
    out.update({k: float(np.nanmean(v)) for k, v in song.items()})
    if curves is not None:
        mean_curve = curves.mean(0)
        out["lag_ms"], out["adh_f0_lag"] = float(10 * LAGS[mean_curve.argmax()]), float(mean_curve.max())
    out["fad_vgg"] = stats.frechet(vgg_rows, refs["vggish"])
    out["fad_clap"] = stats.frechet(clap_rows, refs["clap"])
    out["kd_clap"] = stats.kernel_distance(clap_rows, refs["clap"].emb)
    hits, count = np.sum(per_clip["pc_hits"], axis=(0, 1)), np.sum(per_clip["pc_count"], axis=(0, 1))
    out.update({f"adh_pc{pc}": float(hits[pc] / max(count[pc], 1)) for pc in range(12)})
    if n_seeds > 1:  # diversity: mean pairwise CLAP cosine distance between the seeds of a song
        sims = [(clap[i] * clap[j]).sum(-1).mean() for i in range(n_seeds) for j in range(i + 1, n_seeds)]
        out["diversity"] = float(1 - np.mean(sims))
    for key, values in traces.items():
        per_codebook = np.sum(values, 0) / (n_seeds * n)
        out[key] = float(per_codebook.mean())
        out.update({f"{key}_k{k}": float(v) for k, v in enumerate(per_codebook)})

    boot = {}
    if weights is not None:
        for k in BOOT_METRICS:
            if k in song:
                v = np.nan_to_num(song[k], nan=np.nanmean(song[k]))
                boot[k] = weights @ v / weights.sum(1)
        if curves is not None:
            boot_curves = weights @ curves / weights.sum(1, keepdims=True)  # [n_boot, len(LAGS)]
            boot["lag_ms"], boot["adh_f0_lag"] = 10.0 * LAGS[boot_curves.argmax(1)], boot_curves.max(1)
        boot["fad_vgg"] = np.array([stats.frechet(vgg_rows, refs["vggish"], w[vgg_song]) for w in weights])
        for k, v in boot.items():
            out[f"{k}_lo"], out[f"{k}_hi"] = stats.interval(v)
    return out, boot


def collect(benchmark, seeds=None):
    """{run name: [seed dirs]} of the finished runs (optionally restricted to the given seeds)."""
    runs = {}
    for done in sorted((RUNS / benchmark).glob("*/*/seed*/DONE")):
        seed_dir = done.parent
        if seeds is None or seed_dir.name[4:] in seeds:
            runs.setdefault(f"{seed_dir.parent.parent.name}/{seed_dir.parent.name}", []).append(seed_dir)
    if seeds is not None:  # keep only runs that have every requested seed, so all rows are comparable
        runs = {name: dirs for name, dirs in runs.items() if len(dirs) == len(seeds)}
    return runs


def aggregate(benchmark, n_boot=1000, seeds=None, processes=48, only=None, name=None):
    rows = load_manifest(benchmark)
    load = lambda f, key: np.load(REFERENCE / f"{f}.npz", allow_pickle=False)[key]
    _shared.update(rows=rows, weights=stats.bootstrap_weights(len(rows), n_boot) if n_boot else None,
                   refs={"vggish": stats.Reference(load("vggish", "emb")), "clap": stats.Reference(load("clap", "audio"))})
    tasks = sorted((name, dirs) for name, dirs in collect(benchmark, seeds).items() if only is None or only in name)
    with multiprocessing.get_context("fork").Pool(min(processes, max(len(tasks), 1))) as pool:
        results = pool.map(run_metrics, tasks, chunksize=1)
    table = pd.DataFrame([metrics for metrics, _ in results])
    if only is not None:  # a quick look at some runs: nothing is written
        return table
    out = OUTPUTS / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name or benchmark}.csv", index=False)
    np.savez(out / f"{name or benchmark}_boot.npz",
             **{f"{metrics['run']}|{k}": v for metrics, boot in results for k, v in boot.items()})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap replicates over songs (0 = none)")
    parser.add_argument("--seeds", help="comma-separated seeds to pool (default: all finished seeds of each run)")
    parser.add_argument("--only", help="quick look: only runs whose name contains this text, no bootstrap, no files")
    parser.add_argument("--name", help="name of the output files (default: the benchmark)")
    args = parser.parse_args()
    table = aggregate(args.benchmark, 0 if args.only else args.boot, args.seeds.split(",") if args.seeds else None,
                      only=args.only, name=args.name)
    columns = [c for c in ("run", "adh_stem", "adh_stem_c", "adh_stem_in", "adh_mix", "adh_mix_c", "offset_early", "lag_ms",
                           "adh_f0_lag", "clap_text", "pq", "ce", "se", "fad_vgg", "lam", "tail", "ent") if c in table]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print(table[columns].to_string(index=False))


if __name__ == "__main__":
    main()
