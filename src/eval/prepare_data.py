"""Build the evaluation protocol: clips, prompts, target chromagrams and fixed batches.

    python -I -m eval.prepare_data [reference] [pop909] [sdd]

Writes to outputs/manifests/:
    pop909_explore.jsonl   50 POP909 songs: every exploratory experiment (hyper-parameters, variants) runs on these
    pop909_final.jsonl     the other 859 songs, held out: generated only for the final, converged comparison
    sdd_explore.jsonl      benchmark B (real-audio melodies, Song Describer): 50 excerpts for exploration
    sdd_final.jsonl        benchmark B: the other 656 excerpts, held out
    sdd_reference.jsonl    real-music segments used as reference by the Frechet distances

Every clip line carries its text prompt, its target chromagram (`chroma`, one pitch class per 0.128 s frame)
and a `batch` id. Batches group clips whose prompts have the same number of T5 tokens, so no padding enters
the text prefix and every clip is conditioned exactly as in single-clip inference. The batch composition
is part of the protocol: all methods generate the same batches with the same seeds.
"""
import json
import random
import sys

import numpy as np
import torch

from common.audio import load_audio
from common.paths import DATASET, MANIFESTS, ROOT
from common.seeding import seed_all
from eval import data_pop909, data_songdescriber

MAX_BATCH = 16  # clips per batch (about 12 GB of GPU memory, small enough for cards shared with other jobs)
EXPLORE_GROUPS, EXPLORE_GROUP_SIZE = 2, 25  # the exploration set: 25 songs for each of the 2 most common prompt lengths


def assign_batches(clips, max_batch=MAX_BATCH):
    """Order clips by prompt length and cut each length group into equal chunks of at most `max_batch`."""
    clips = sorted(clips, key=lambda c: (c["n_tok"], c["clip"]))
    batch, out = 0, []
    for n_tok in sorted({c["n_tok"] for c in clips}):
        group = [c for c in clips if c["n_tok"] == n_tok]
        for chunk in np.array_split(np.arange(len(group)), int(np.ceil(len(group) / max_batch))):
            out += [dict(group[i], batch=batch) for i in chunk]
            batch += 1
    return out


def write(name, rows):
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    with open(MANIFESTS / name, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{name}: {len(rows)} rows" + (f", {rows[-1]['batch'] + 1} batches" if "batch" in rows[-1] else ""))


def write_splits(name, clips):
    """Exploration set = EXPLORE_GROUP_SIZE clips for each of the most common prompt lengths (few batches);
    everything else is the held-out final set."""
    rng, explore = random.Random(1), set()
    by_length = sorted(((n, [c for c in clips if c["n_tok"] == n]) for n in sorted({c["n_tok"] for c in clips})),
                       key=lambda item: -len(item[1]))
    for _, group in by_length[:EXPLORE_GROUPS]:
        explore.update(c["clip"] for c in rng.sample(group, EXPLORE_GROUP_SIZE))
    for split in ("explore", "final"):
        chosen = [dict(c, split=split) for c in clips if (c["clip"] in explore) == (split == "explore")]
        write(f"{name}_{split}.jsonl", assign_batches(chosen))


def pop909(captions):
    clips = data_pop909.build_clips(str(DATASET / "POP909"))
    pool = data_songdescriber.prompt_pool(captions, len(clips))
    slots = [i for i in range(len(pool)) for _ in range(2)]  # every caption may serve two songs
    random.Random(0).shuffle(slots)
    for clip, slot in zip(sorted(clips, key=lambda c: c["song"]), slots):
        clip.update(text=pool.loc[slot, "caption"], n_tok=int(pool.loc[slot, "n_tok"]))
    write_splits("pop909", clips)
    print(f"prompt pool: {len(pool)} captions, token lengths {sorted(pool['n_tok'].unique())}")


@torch.no_grad()
def songdescriber(captions):
    """Benchmark B. The target chromagram is what MusicGen's own conditioner extracts from the excerpt
    (demucs vocals+other stems -> chroma); generation later injects exactly this tensor."""
    from infer_base import load_models
    lm, _ = load_models()
    conditioner = lm.condition_provider.conditioners["self_wav"]
    clips = data_songdescriber.build_clips(captions)
    for clip in clips:
        wav, sr = load_audio(ROOT / clip["source"], clip["start"], clip["duration"])
        wav = torch.nn.functional.pad(wav, (0, int(clip["duration"] * sr) - wav.shape[-1]))
        seed_all(0)  # demucs applies a random time shift
        with torch.autocast("cuda", dtype=torch.float16):  # same context as during generation
            chroma = conditioner._compute_wav_embedding(wav.mean(0, keepdim=True)[None].cuda(), sr)[0]
        clip.update(chroma=chroma.argmax(-1).tolist(), voiced=[1] * chroma.shape[0])
    write_splits("sdd", clips)


def main():
    parts = sys.argv[1:] or ["reference", "pop909", "sdd"]  # optionally rebuild only some of the manifests
    captions = data_songdescriber.load_captions(str(DATASET / "SongDescriber"))
    if "reference" in parts:
        write("sdd_reference.jsonl", data_songdescriber.reference_segments(captions))
    if "pop909" in parts:
        pop909(captions)
    if "sdd" in parts:
        songdescriber(captions)


if __name__ == "__main__":
    main()
