"""Generation runner shared by the dataset drivers (eval/run_pop909.py, eval/run_songdescriber.py).

A *run* is one (method, hyper-parameters, seed) on one benchmark. It lives in

    outputs/runs/<benchmark>/<method>/<hyper-parameters>/seed<k>/
        config.json          what produced it (method, hyper-parameters, code and package versions)
        batches/b0003.npz    tokens [B, K, T], traces (s, lam, ...) [B, K, T], clip ids, RNG fingerprint
        audio/<clip>.flac    generated audio
        feat/*.npz           cached per-clip features for the metrics (eval/features.py)
        DONE

A driver expands a grid of hyper-parameters into runs and starts one worker per GPU (or, with --queue,
collects the runs of several calls in a file that `--launch` starts together). Workers load the models once
and claim runs until none is left. Finished runs are skipped; an interrupted run resumes at
its first missing batch, and because every batch is seeded on its own (seed * 10000 + batch id) the result
is identical to an uninterrupted run. All methods see the same batches and the same random numbers.

    python -I -m eval.runner --verify outputs/runs/<benchmark>/<method>/<hyper-parameters>/seed0

regenerates the first batch of a finished run and reports whether the tokens equal those on disk.
"""
import argparse
import ast
import itertools
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from common import gpu, methods, provenance
from common.audio import save_audio
from common.paths import MANIFESTS, OUTPUTS
from common.seeding import seed_all
from eval.tracing import traced

RUNS = OUTPUTS / "runs"
DEFAULT_MODEL = "facebook/musicgen-melody"
MIN_WORKER_GB = 13.5  # GPU memory a worker needs for batches of up to 16 clips (generation + feature models)


def load_manifest(benchmark):
    return [json.loads(line) for line in open(MANIFESTS / f"{benchmark.split('@')[0]}.jsonl")]


def _fmt(value):
    if isinstance(value, (list, tuple)):
        return "_".join(_fmt(v) for v in value)
    return f"{value:g}" if isinstance(value, float) else str(value)


def slug(job):
    parts = [f"{k}={_fmt(v)}" for k, v in sorted(job["hparams"].items())]
    if job.get("schedule"):
        source = job["schedule"]["source"].replace("/", "@").replace(",", "+")
        parts.append("schedule=" + job["schedule"]["kind"] + "@" + source)
    if job.get("melody_delay"):
        parts.append(f"melody_delay={job['melody_delay']:g}")
    return ",".join(parts) or "default"


def run_dir(job):
    return RUNS / job["benchmark"] / job["method"] / slug(job) / f"seed{job['seed']}"


def delayed(clips, chroma, delay):
    """The melody condition [B, T_c] given `delay` seconds late. With notes available the chromagram of the
    delayed melody is rendered again; otherwise it is shifted by whole frames (0.128 s)."""
    if "notes" in clips[0]:
        from eval.data_pop909 import delayed_chroma
        return torch.tensor([delayed_chroma(clip, delay) for clip in clips])
    frames = round(delay * 32000 / 4096)
    return torch.cat([chroma[:, :1].expand(-1, frames), chroma], dim=1)[:, :chroma.shape[1]]


def build_sampler(job, models, rows):
    return methods.build(job["method"], models, wrap=traced, duration=rows[0]["duration"], **job["hparams"])


def generate_batch(job, sampler, clips, batch_id):
    """One batch of a run -> (waveforms, tokens, RNG fingerprint). Every batch is seeded on its own."""
    chroma = torch.tensor([c["chroma"] for c in clips])
    if job.get("melody_delay"):  # give the model the melody `melody_delay` seconds late
        chroma = delayed(clips, chroma, job["melody_delay"])
    chroma = torch.nn.functional.one_hot(chroma, 12).float()
    if job.get("schedule"):
        from exploration import schedules
        sampler.schedule = schedules.build(job, batch_id, clips)
    seed_all(job["seed"] * 10000 + batch_id)
    wav, tokens = sampler.generate([c["text"] for c in clips], chroma=chroma, return_tokens=True)
    fingerprint = torch.rand(1, device=tokens.device).item()  # equal across methods = same random numbers used
    return wav, tokens, fingerprint


@torch.no_grad()
def generate(job, models):
    """Generate every batch of a run that is not on disk yet."""
    rows, path = load_manifest(job["benchmark"]), run_dir(job)
    (path / "batches").mkdir(parents=True, exist_ok=True)
    (path / "audio").mkdir(exist_ok=True)
    sampler = build_sampler(job, models, rows)
    for batch_id in sorted({row["batch"] for row in rows})[:job.get("limit")]:
        out = path / "batches" / f"b{batch_id:04d}.npz"
        if out.exists():
            continue
        clips = [row for row in rows if row["batch"] == batch_id]
        gpu.wait_for_headroom()
        start = time.time()
        wav, tokens, fingerprint = generate_batch(job, sampler, clips, batch_id)
        for clip, w in zip(clips, wav):
            save_audio(path / "audio" / f"{clip['clip']}.flac", w, sampler.sample_rate)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, clips=[c["clip"] for c in clips], tokens=tokens.cpu().numpy().astype(np.int16),
                 fingerprint=fingerprint, seconds=time.time() - start,
                 **{f"trace_{k}": v.cpu().numpy().astype(np.float32) for k, v in sampler.traces.items()})
        os.replace(tmp, out)
        del wav, tokens
        torch.cuda.empty_cache()  # hand the batch's memory back: the card is shared
    config = dict(job, sampler=methods.sampler_class(job["method"]).__name__, clips=len(rows),
                  sampling={k: getattr(sampler, k) for k in ("duration", "use_sampling", "temp", "top_k", "top_p")},
                  **provenance.describe())
    json.dump(config, open(path / "config.json", "w"), indent=1)


@torch.no_grad()
def verify(path, n_batches=1):
    """Regenerate the first batches of a finished run in memory and compare the tokens with those on disk."""
    from infer_base import load_models
    job = json.load(open(path / "config.json"))
    rows = load_manifest(job["benchmark"])
    sampler = build_sampler(job, load_models(job["model"]), rows)
    for batch_id in sorted({row["batch"] for row in rows})[:n_batches]:
        stored = np.load(path / "batches" / f"b{batch_id:04d}.npz")["tokens"]
        tokens = generate_batch(job, sampler, [row for row in rows if row["batch"] == batch_id], batch_id)[1]
        same = (tokens.cpu().numpy() == stored).mean()
        print(f"batch {batch_id}: {'identical tokens' if same == 1 else f'{100 * same:.1f} % of the tokens identical'}")


def _claim(path):
    """Atomically mark a run as being worked on by this process (a claim of a dead process is taken over)."""
    path.mkdir(parents=True, exist_ok=True)
    lock = path / ".claim"
    for _ in range(2):
        try:
            with open(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY), "w") as f:
                f.write(str(os.getpid()))
            return True
        except FileExistsError:
            owner = lock.read_text().strip()
            if owner and os.path.exists(f"/proc/{owner}"):
                return False
            lock.unlink(missing_ok=True)
    return False


def worker(jobs_file):
    from eval import features
    from infer_base import load_models
    assert os.environ.get("HF_HOME"), "source src/scripts/env.sh first (caches must not go to the root disk)"
    cap = gpu.limit_memory()  # shared cards: leave the neighbours headroom
    print(f"GPU memory cap: {cap:.1f} GB", flush=True)
    if cap < MIN_WORKER_GB:
        sys.exit(f"this card has too little free memory for a worker ({cap:.1f} GB < {MIN_WORKER_GB} GB)")
    torch.set_num_threads(8)  # several workers share the machine
    models, extractors = {}, features.Extractors()
    for job in json.load(open(jobs_file)):
        path = run_dir(job)
        if (path / "DONE").exists() or not _claim(path):
            continue
        try:
            if job["model"] not in models:
                models[job["model"]] = load_models(job["model"])
            generate(job, models[job["model"]])
            if not job.get("limit"):
                rows = load_manifest(job["benchmark"])
                features.extract_run(path, rows, extractors)
                (path / "DONE").touch()
            peak = torch.cuda.max_memory_reserved() / 2 ** 30
            print(f"done {path.relative_to(RUNS)}  (peak GPU memory {peak:.1f} GB)", flush=True)
        except Exception:
            print(f"FAILED {path.relative_to(RUNS)}\n{traceback.format_exc()}", flush=True)
        finally:
            (path / ".claim").unlink(missing_ok=True)


def launch(jobs, max_gpus=8):
    """Start one worker per GPU on the runs that are not finished yet and wait for them."""
    pending = [job for job in jobs if not (run_dir(job) / "DONE").exists()]
    print(f"{len(jobs)} runs requested, {len(pending)} to do", flush=True)
    if not pending:
        return
    per_gpu = int(os.environ.get("ACFG_WORKERS_PER_GPU", "1"))  # several workers may share a card
    gpus = gpu.pick_gpus(min(max_gpus, len(pending)))
    slots = [(index, k) for k in range(per_gpu) for index in gpus][:len(pending)]
    logs = OUTPUTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.strftime('%m%d-%H%M%S')}-{os.getpid()}"
    jobs_file = logs / f"jobs-{stamp}.json"
    json.dump(pending, open(jobs_file, "w"), indent=1)
    command = [sys.executable, "-I"] + (["-X", f"pycache_prefix={sys.pycache_prefix}"] if sys.pycache_prefix else [])
    command += ["-m", "eval.runner", str(jobs_file)]
    if not gpus:
        sys.exit("no GPU has enough free memory right now; nothing was started")
    workers = [subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(index),
                                                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"),
                                stdout=open(logs / f"worker-{stamp}-gpu{index}-{k}.log", "w"), stderr=subprocess.STDOUT)
               for index, k in slots]
    print(f"{len(slots)} workers on GPUs {gpus}; logs: {logs}/worker-{stamp}-gpu*.log", flush=True)
    for process in workers:
        process.wait()
    failed = [str(run_dir(job).relative_to(RUNS)) for job in pending
              if not job.get("limit") and not (run_dir(job) / "DONE").exists()]
    print(f"finished: {len(pending) - len(failed)} ok, {len(failed)} failed"
          + "".join(f"\n  FAILED {f}" for f in failed), flush=True)
    if failed:
        sys.exit(1)


def _value(text):
    """'3' -> 3, '0.5' -> 0.5, 'a/b/c' -> list (one value per codebook), anything else -> str."""
    if "/" in text:
        return [_value(part) for part in text.split("/")]
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def cli(benchmark, argv=None):
    """Command line of a driver:  --method M [--set k=v ...] [--grid k=v1,v2 ...] [--seeds 0,1,2]"""
    parser = argparse.ArgumentParser(description=f"generate runs on benchmark '{benchmark}'")
    parser.add_argument("--method", required=True, type=methods.argument,
                        help="a name of common/methods.py: a rule (static, adaptive, clipped ...), "
                             "optionally followed by +zn (zero null) and +delay (melody delay)")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="fixed hyper-parameters")
    parser.add_argument("--grid", nargs="*", default=[], metavar="NAME=V1,V2", help="swept hyper-parameters (product)")
    parser.add_argument("--seeds", default="0", help="comma-separated seeds")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--schedule", nargs=2, metavar=("KIND", "SOURCE"),
                        help="lambda schedule for --method scheduled: its kind and the run it derives from (method/hparams)")
    parser.add_argument("--melody-delay", type=float, default=0.0, metavar="SECONDS",
                        help="give the model the melody this much later (compensates the early start under guidance)")
    parser.add_argument("--max-gpus", type=int, default=8)
    parser.add_argument("--limit-batches", type=int, help="smoke test: only the first N batches, no features")
    parser.add_argument("--queue", metavar="FILE", help="append the runs to this file instead of starting them; "
                        "start everything queued with:  python -I -m eval.runner --launch FILE")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    args = parser.parse_args(argv)

    fixed = {name: _value(value) for name, value in (item.split("=", 1) for item in args.set)}
    axes = [(name, [_value(v) for v in values.split(",")]) for name, values in (item.split("=", 1) for item in args.grid)]
    if args.model != DEFAULT_MODEL:
        benchmark = f"{benchmark}@{args.model.split('/')[-1]}"
    jobs = []
    for combo in itertools.product(*(values for _, values in axes)):
        for seed in args.seeds.split(","):
            job = {"benchmark": benchmark, "method": args.method, "model": args.model, "seed": int(seed),
                   "hparams": dict(fixed, **dict(zip((name for name, _ in axes), combo)))}
            if args.schedule:
                job["schedule"] = {"kind": args.schedule[0], "source": args.schedule[1]}
            if args.melody_delay:
                job["melody_delay"] = args.melody_delay
            if args.limit_batches:
                job["limit"] = args.limit_batches
            jobs.append(job)
    if args.dry_run:
        print("\n".join(str(run_dir(job).relative_to(RUNS)) for job in jobs))
    elif args.queue:
        with open(args.queue, "a") as f:
            f.writelines(json.dumps(job) + "\n" for job in jobs)
    else:
        launch(jobs, args.max_gpus)


if __name__ == "__main__":
    if sys.argv[1] == "--launch":  # python -I -m eval.runner --launch QUEUE_FILE [MAX_GPUS]
        launch([json.loads(line) for line in open(sys.argv[2])], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif sys.argv[1] == "--verify":  # python -I -m eval.runner --verify RUN_DIR [N_BATCHES]
        verify(pathlib.Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    else:  # a worker started by launch():  python -I -m eval.runner JOBS_FILE
        worker(sys.argv[1])
