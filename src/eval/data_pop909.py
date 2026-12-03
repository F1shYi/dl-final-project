"""POP909 -> melody-conditioning clips.

For every song: one deterministic 10 s excerpt of the MELODY track, turned into the one-hot chromagram that
MusicGen-melody takes as condition. Notes are rendered as sine tones (pretty_midi) and passed through the
model's own `ChromaExtractor`, so the target uses exactly the model's chroma definition (window, hop,
filterbank, argmax) without the source-separation step, which a clean monophonic melody does not need.
"""
import glob
import os

import numpy as np
import pretty_midi
import torch

from audiocraft.modules.chroma import ChromaExtractor
from common.paths import ROOT

SAMPLE_RATE = 32000
DURATION = 10.0  # seconds per excerpt
CHROMA_HOP = 4096 / SAMPLE_RATE  # 0.128 s between chroma frames (window 0.512 s)
LEGATO_GAP = 0.5  # rests up to this length are bridged; the chroma window cannot resolve them anyway
MIN_NOTES, MIN_PITCH_CLASSES = 8, 4  # an excerpt must contain a real tune, not one held note

_extractor = None


def chroma_extractor():
    """The chroma front-end of facebook/musicgen-melody (config: n_chroma=12, radix2_exp=14, argmax=True)."""
    global _extractor
    if _extractor is None:
        _extractor = ChromaExtractor(sample_rate=SAMPLE_RATE, n_chroma=12, radix2_exp=14, argmax=True)
    return _extractor


def melody_notes(midi_path):
    """MELODY track as a monophonic list of (onset, offset, pitch), overlaps cut at the next onset."""
    midi = pretty_midi.PrettyMIDI(midi_path)
    track = next(inst for inst in midi.instruments if inst.name.strip().upper() == "MELODY")
    notes = sorted((n.start, n.end, n.pitch) for n in track.notes)
    mono = []
    for (on, off, pitch), nxt in zip(notes, notes[1:] + [None]):
        off = min(off, nxt[0]) if nxt is not None else off
        if off - on > 1e-3:
            mono.append((on, off, pitch))
    return mono


def select_excerpt(notes, duration=DURATION):
    """Start time of the excerpt: the window, starting at a note onset, with the largest melody coverage."""
    ons, offs, pitches = (np.array(x) for x in zip(*notes))
    best, best_key = None, None
    for start in ons[ons + duration <= offs.max()]:
        inside = (ons < start + duration) & (offs > start)
        coverage = float((np.minimum(offs[inside], start + duration) - np.maximum(ons[inside], start)).sum() / duration)
        n_onsets = int(((ons >= start) & (ons < start + duration)).sum())
        tuneful = n_onsets >= MIN_NOTES and len(set(pitches[inside] % 12)) >= MIN_PITCH_CLASSES
        key = (tuneful, round(coverage, 4))
        if best_key is None or key > best_key:  # strict '>' keeps the earliest window among ties
            best, best_key = float(start), key
    return best if best is not None else float(ons[0])


def cut_excerpt(notes, start, duration=DURATION):
    """Notes inside [start, start + duration), times relative to the excerpt, short rests bridged (legato)."""
    cut = [(max(on, start) - start, min(off, start + duration) - start, pitch)
           for on, off, pitch in notes if on < start + duration and off > start]
    out = []
    for (on, off, pitch), nxt in zip(cut, cut[1:] + [None]):
        if nxt is not None and 0 < nxt[0] - off <= LEGATO_GAP:
            off = nxt[0]
        out.append((round(on, 4), round(off, 4), int(pitch)))
    return out


def render_sine(notes, duration=DURATION, sample_rate=SAMPLE_RATE):
    """Sine-tone rendering of the notes -> waveform [T] in [-1, 1]."""
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes = [pretty_midi.Note(velocity=100, pitch=p, start=on, end=off) for on, off, p in notes]
    midi.instruments.append(inst)
    wav = midi.synthesize(fs=sample_rate, wave=np.sin)
    n = int(duration * sample_rate)
    return np.pad(wav, (0, max(0, n - len(wav))))[:n].astype(np.float32)


def target_chroma(notes, duration=DURATION):
    """(pitch class per chroma frame [T_c], voiced mask [T_c]) for an excerpt."""
    wav = torch.from_numpy(render_sine(notes, duration))[None, None]
    onehot = chroma_extractor()(wav)[0]  # [T_c, 12]
    centres = np.arange(onehot.shape[0]) * CHROMA_HOP
    voiced = [any(on <= t < off for on, off, _ in notes) for t in centres]  # a melody note sounds at the frame centre
    return onehot.argmax(-1).tolist(), [int(v) for v in voiced]


def delayed_chroma(clip, delay):
    """Chromagram of a clip's melody played `delay` seconds later (its first note is held from the start).
    Used to give the model the melody late, which compensates the early start caused by guidance."""
    notes = [(on + delay, min(off + delay, clip["duration"]), pitch) for on, off, pitch in clip["notes"]
             if on + delay < clip["duration"]]
    notes[0] = (0.0, notes[0][1], notes[0][2])
    return target_chroma(notes, clip["duration"])[0]


def build_clips(root):
    """One clip per POP909 song (prompt, split and batch are assigned later, see eval/prepare_data.py)."""
    clips = []
    for path in sorted(glob.glob(os.path.join(root, "[0-9][0-9][0-9]", "[0-9][0-9][0-9].mid"))):
        song = int(os.path.basename(path)[:3])
        notes = melody_notes(path)
        start = select_excerpt(notes)
        excerpt = cut_excerpt(notes, start)
        chroma, voiced = target_chroma(excerpt)
        clips.append({
            "clip": f"pop909_{song:03d}", "song": song,
            "source": os.path.relpath(path, ROOT),
            "start": round(start, 4), "duration": DURATION,
            "notes": excerpt, "chroma": chroma, "voiced": voiced,
        })
    return clips
