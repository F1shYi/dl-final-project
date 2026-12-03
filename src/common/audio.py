"""Audio file I/O through soundfile (needs neither an ffmpeg binary nor a torchaudio backend)."""
import soundfile as sf
import torch


def load_audio(path, start: float = 0.0, duration: float = None):
    """Read (part of) an audio file -> (waveform [C, T] float32 tensor, sample_rate)."""
    sr = sf.info(str(path)).samplerate
    frames = -1 if duration is None else int(round(duration * sr))
    data, sr = sf.read(str(path), start=int(round(start * sr)), frames=frames, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


def save_audio(path, wav, sample_rate: int) -> None:
    """Write a waveform ([C, T] or [T], values in [-1, 1]) as 16-bit PCM; the suffix picks .flac or .wav."""
    wav = wav.detach().float().cpu().clamp(-1, 1)
    wav = wav[None] if wav.dim() == 1 else wav
    sf.write(str(path), wav.T.numpy(), int(sample_rate), subtype="PCM_16")
