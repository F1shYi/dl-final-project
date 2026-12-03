"""Song Describer Dataset (706 CC-licensed 2-minute tracks, 1.1k human captions) in three roles:

  (a) reference set of real music for the Frechet audio distances   -> `reference_segments`
  (b) pool of real text prompts for the POP909 melodies             -> `prompt_pool`
  (c) benchmark B: real-audio melody + the track's own caption      -> `build_clips`
"""
import os

import pandas as pd
import soundfile as sf
from transformers import T5Tokenizer

from common.paths import ROOT

DURATION = 10.0  # seconds per clip / reference segment
EXCERPT_START = 30.0  # benchmark B uses [30 s, 40 s) of every track (past the intro)


def load_captions(root):
    """Captions with the number of T5 tokens (the text length the language model sees as prefix)."""
    df = pd.read_parquet(os.path.join(root, "data", "original-00000-of-00001.parquet"))
    tokenizer = T5Tokenizer.from_pretrained("t5-base", legacy=True)
    df["caption"] = df["caption"].str.strip()
    df["valid"] = df["is_valid_subset"].astype(str) == "True"
    df["n_tok"] = [len(tokenizer(text)["input_ids"]) for text in df["caption"]]
    df["audio"] = [os.path.relpath(os.path.join(root, "audio", p), ROOT) for p in df["path"]]
    columns = ["caption_id", "track_id", "caption", "valid", "n_tok", "audio"]
    return df[columns].sort_values("caption_id", key=lambda s: s.astype(int))


def prompt_pool(captions, n_needed, uses=2):
    """Validated captions from the most frequent token lengths, enough for `n_needed` clips at <= `uses` uses each.

    Restricting to a few lengths lets every batch consist of prompts with one common length, so that no
    padding enters the text prefix (see `assign_batches`).
    """
    valid = captions[captions["valid"]].drop_duplicates("caption")
    lengths, total = [], 0
    for n_tok, count in valid["n_tok"].value_counts().items():  # most frequent first
        lengths.append(n_tok)
        total += count
        if total * uses >= n_needed:
            break
    return valid[valid["n_tok"].isin(lengths)].reset_index(drop=True)


def reference_segments(captions, duration=DURATION):
    """Non-overlapping segments of every track: list of {"audio", "start", "duration"}."""
    segments = []
    for audio in sorted(captions["audio"].unique()):
        n = int(sf.info(str(ROOT / audio)).duration // duration)
        segments += [{"audio": audio, "start": i * duration, "duration": duration} for i in range(n)]
    return segments


def build_clips(captions):
    """Benchmark B: one clip per track = a 10 s excerpt (melody condition) + one of its captions (text)."""
    frequency = captions["n_tok"].map(captions["n_tok"].value_counts())
    ranked = captions.assign(frequency=frequency).sort_values(["valid", "frequency"], ascending=False, kind="stable")
    clips = []
    for track_id, rows in ranked.groupby("track_id", sort=True):
        row = rows.iloc[0]  # prefer a validated caption, then the most common length (larger batches)
        clips.append({"clip": f"sdd_{track_id}", "song": int(track_id), "source": row["audio"],
                      "start": EXCERPT_START, "duration": DURATION, "text": row["caption"], "n_tok": int(row["n_tok"])})
    return clips
