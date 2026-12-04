"""Per-clip features of generated (or reference) audio. All metrics are computed from these cached arrays.

    <run>/feat/chroma.npz      stem [N, 79], mix [N, 79]: pitch class per chroma frame of the generated audio,
                               through MusicGen's own conditioner (demucs vocals+other stems -> chroma) and of
                               the full mix (as in the official chroma-cosine metric); ref_mix: same for the source
    <run>/feat/f0.npz          pc [N, 1001]: pitch class of the predominant f0 of the stems every 10 ms (-1 unvoiced);
                               ref_pc: the same for the source excerpt (real-audio benchmark, where it is the target)
    <run>/feat/vggish.npz      emb [N, 10, 128]: VGGish embeddings, backbone and settings of audioldm_eval's FAD
    <run>/feat/clap.npz        audio [N, 512], text_score [N]: LAION-CLAP (music+speech) embedding, cosine to the prompt
    <run>/feat/aesthetics.npz  scores [N, 4]: audiobox-aesthetics CE, CU, PC, PQ
    <run>/feat/songeval.npz    scores [N, 5]: SongEval coherence, musicality, memorability, clarity, naturalness

    python -I -m eval.features --reference              # features of the real-music reference segments
    python -I -m eval.features <run dir> [<run dir> ...]  # (re)compute features of finished runs
"""
import argparse
import json
import os
import pathlib
import random
from concurrent.futures import ThreadPoolExecutor

import julius
import numpy as np
import torch

from common.audio import load_audio
from common import gpu
from common.paths import MANIFESTS, OUTPUTS, ROOT

SR = 32000  # MusicGen's sample rate; reference audio is brought to it first, so both sides are processed alike
REFERENCE = OUTPUTS / "reference" / "sdd"
AESTHETIC_AXES = ("CE", "CU", "PC", "PQ")
FEATURES = ("chroma", "f0", "vggish", "clap", "aesthetics", "songeval")
SONGEVAL_AXES = ("coherence", "musicality", "memorability", "clarity", "naturalness")
THIRD_PARTY = pathlib.Path(os.environ.get("ACFG_HOME", "/opt/dlami/nvme/lynn")) / "third_party"  # SongEval, MuQ


class Extractors:
    """Feature models, loaded on first use and kept for the life of the process."""

    def __init__(self, device="cuda"):
        self.device, self._models = device, {}

    def _get(self, name, loader):
        if name not in self._models:
            self._models[name] = loader()
        return self._models[name]

    # ---- melody adherence -------------------------------------------------------------------------------------
    @torch.no_grad()
    def chroma(self, wav):
        """wav [N, T] at 32 kHz -> (stem chroma [N, T_c], full-mix chroma [N, T_c], stems [N, T])."""
        def load():  # MusicGen's own melody front-end: htdemucs stems + ChromaExtractor (radix2_exp=14, argmax)
            from audiocraft.modules.conditioners import ChromaStemConditioner
            return ChromaStemConditioner(output_dim=1, sample_rate=SR, n_chroma=12, radix2_exp=14, duration=30,
                                         match_len_on_eval=False, argmax=True, device=self.device)
        front = self._get("chroma", load)
        stem, mix, stems = [], [], []
        for part in wav.split(8):  # small chunks: source separation is memory-hungry and the card is shared
            x = part[:, None].to(self.device)
            random.seed(0)  # demucs applies a random time shift; fixed for reproducible features
            s = front._get_stemmed_wav(x, SR)
            stem.append(front._extract_chroma(s).argmax(-1).cpu())
            mix.append(front._extract_chroma(x).argmax(-1).cpu())
            stems.append(s[:, 0].float().cpu())
        return torch.cat(stem).numpy().astype(np.int8), torch.cat(mix).numpy().astype(np.int8), torch.cat(stems)

    @torch.no_grad()
    def f0(self, stems, threshold=0.5):
        """stems [N, T] at 32 kHz -> pitch class of the predominant f0 per 10 ms frame, -1 where unvoiced."""
        import torchcrepe
        wav16 = julius.resample_frac(stems.to(self.device), SR, 16000)
        out = []
        for w in wav16:
            pitch, periodicity = torchcrepe.predict(w[None], 16000, hop_length=160, fmin=65.4, fmax=2093.0, model="full",
                                                    batch_size=1024, device=self.device, return_periodicity=True,
                                                    decoder=torchcrepe.decode.argmax)
            pc = torch.round(69 + 12 * torch.log2(pitch[0] / 440.0)) % 12
            out.append(torch.where(periodicity[0] > threshold, pc, torch.full_like(pc, -1)).cpu())
        return torch.stack(out).numpy().astype(np.int8)

    # ---- audio quality ----------------------------------------------------------------------------------------
    @staticmethod
    def level_normalised(wav, rms_db=-18.0):
        """[N, T] -> [N, T] at a common RMS level (audiocraft's 'rms' normalisation strategy, with a guard for
        silence), so that level differences between generated and reference audio do not enter the embeddings."""
        rms = wav.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-4)
        return (wav * (10 ** (rms_db / 20) / rms)).clamp(-1, 1)

    @torch.no_grad()
    def vggish(self, wav):
        """wav [N, T] at 32 kHz -> VGGish embeddings [N, n_windows, 128] (0.96 s windows)."""
        def load():  # as audioldm_eval's FrechetAudioDistance(use_pca=False, use_activation=False)
            repo = pathlib.Path(torch.hub.get_dir()) / "torchvggish-f3f90969"
            model = torch.hub.load(str(repo), "vggish", source="local", postprocess=False, device=self.device)
            model.embeddings = torch.nn.Sequential(*list(model.embeddings.children())[:-1])  # drop the last ReLU
            return model.eval()
        model = self._get("vggish", load)
        wav16 = julius.resample_frac(wav.to(self.device), SR, 16000)
        wav16 = (wav16 - wav16.mean(-1, keepdim=True)).cpu().numpy()
        with ThreadPoolExecutor(16) as pool:  # log-mel patches [n_windows, 1, 96, 64], computed in numpy
            examples = list(pool.map(lambda w: model._preprocess(w, 16000), wav16))
        model.preprocess = False
        emb = torch.cat([model(torch.cat(examples[i:i + 64])) for i in range(0, len(examples), 64)])
        model.preprocess = True
        return emb.view(len(examples), -1, emb.shape[-1]).float().cpu().numpy()

    def _clap(self):
        def load():
            from transformers import ClapModel, ClapProcessor
            name = "laion/larger_clap_music_and_speech"  # (the HF port of larger_clap_music returns collapsed embeddings)
            return ClapModel.from_pretrained(name).to(self.device).eval(), ClapProcessor.from_pretrained(name)
        return self._get("clap", load)

    @torch.no_grad()
    def clap_audio(self, wav):
        """wav [N, T] at 32 kHz -> L2-normalised CLAP audio embeddings [N, 512]."""
        model, processor = self._clap()
        wav48 = julius.resample_frac(wav.to(self.device), SR, 48000).cpu().numpy()
        out = []
        for i in range(0, len(wav48), 32):
            inputs = processor(audios=list(wav48[i:i + 32]), sampling_rate=48000, return_tensors="pt").to(self.device)
            out.append(torch.nn.functional.normalize(model.get_audio_features(**inputs), dim=-1).float().cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def clap_text(self, texts):
        model, processor = self._clap()
        out = []
        for i in range(0, len(texts), 64):
            inputs = processor(text=texts[i:i + 64], return_tensors="pt", padding=True).to(self.device)
            out.append(torch.nn.functional.normalize(model.get_text_features(**inputs), dim=-1).float().cpu())
        return torch.cat(out).numpy()

    def aesthetics(self, wav):
        """wav [N, T] at 32 kHz -> audiobox-aesthetics scores [N, 4] in the order CE, CU, PC, PQ."""
        def load():
            from audiobox_aesthetics.infer import initialize_predictor
            return initialize_predictor()
        predictor = self._get("aesthetics", load)
        wav16 = julius.resample_frac(wav.to(self.device), SR, 16000).cpu()  # the predictor's input rate
        rows = []
        for i in range(0, len(wav16), 16):
            rows += predictor.forward([{"path": w[None], "sample_rate": 16000} for w in wav16[i:i + 16]])
        return np.array([[row[axis] for axis in AESTHETIC_AXES] for row in rows], dtype=np.float32)

    @torch.no_grad()
    def songeval(self, wav):
        """wav [N, T] at 32 kHz -> SongEval aesthetics [N, 5] in the order of SONGEVAL_AXES (scores in 1..5).

        The toolkit of github.com/ASLP-lab/SongEval: MuQ features (layer 6) -> its trained scorer. It was trained
        on full-length songs; here it scores 10 s clips, so only differences between runs are meaningful."""
        def load():
            import importlib.util
            import sys
            import types
            from safetensors.torch import load_file
            shim = types.ModuleType("transformers.deepspeed")  # removed from transformers; MuQ only asks this
            shim.is_deepspeed_zero3_enabled = lambda: False
            sys.modules.setdefault("transformers.deepspeed", shim)
            sys.path.append(str(THIRD_PARTY / "muq_src" / "muq-0.1.0" / "src" / "muq"))
            from muq import MuQ
            spec = importlib.util.spec_from_file_location("songeval_model", THIRD_PARTY / "SongEval" / "model.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            scorer = module.Generator(in_features=1024, ffd_hidden_size=4096, num_classes=5, attn_layer_num=4)
            scorer.load_state_dict(load_file(str(THIRD_PARTY / "SongEval" / "ckpt" / "model.safetensors")), strict=False)
            muq = MuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter")
            return muq.to(self.device).eval(), scorer.to(self.device).eval()
        muq, scorer = self._get("songeval", load)
        wav24 = julius.resample_frac(wav.to(self.device), SR, 24000)
        out = [scorer(muq(wav24[i:i + 16], output_hidden_states=True)["hidden_states"][6]).float().cpu()
               for i in range(0, len(wav24), 16)]
        return torch.cat(out).numpy()


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_clip(source, start, duration):
    """Excerpt of an audio file as mono 32 kHz [T], zero-padded to `duration`."""
    wav, sr = load_audio(ROOT / source, start, duration)
    wav = julius.resample_frac(wav.mean(0), sr, SR)
    return torch.nn.functional.pad(wav, (0, int(duration * SR) - wav.shape[-1]))[:int(duration * SR)]


def extract_run(run_dir, rows, ex):
    """Compute the missing feature files of a finished run; `rows` are its manifest lines."""
    feat = pathlib.Path(run_dir) / "feat"
    todo = [name for name in FEATURES if not (feat / f"{name}.npz").exists()]
    if not todo:
        return
    clips = [row["clip"] for row in rows]
    wav = torch.stack([load_audio(pathlib.Path(run_dir) / "audio" / f"{clip}.flac")[0][0] for clip in clips])
    if "chroma" in todo or "f0" in todo:
        stem, mix, stems = ex.chroma(wav)
        reference = {}
        if rows[0]["source"].endswith(".mp3"):  # real-audio benchmark: the source excerpt is the reference
            source = torch.stack([load_clip(r["source"], r["start"], r["duration"]) for r in rows])
            _, reference["mix"], reference["stems"] = ex.chroma(source)
        if "chroma" in todo:
            _save(feat / "chroma.npz", clips=clips, stem=stem, mix=mix,
                  **({"ref_mix": reference["mix"]} if reference else {}))
        if "f0" in todo:
            _save(feat / "f0.npz", clips=clips, pc=ex.f0(stems),
                  **({"ref_pc": ex.f0(reference["stems"])} if reference else {}))
    if todo and {"vggish", "clap", "aesthetics"} & set(todo):
        loud = ex.level_normalised(wav)
        if "vggish" in todo:
            _save(feat / "vggish.npz", clips=clips, emb=ex.vggish(loud))
        if "clap" in todo:
            audio = ex.clap_audio(loud)
            text = ex.clap_text([row["text"] for row in rows])
            _save(feat / "clap.npz", clips=clips, audio=audio, text_score=(audio * text).sum(-1))
        if "aesthetics" in todo:
            _save(feat / "aesthetics.npz", clips=clips, scores=ex.aesthetics(loud))
    if "songeval" in todo:
        _save(feat / "songeval.npz", clips=clips, scores=ex.songeval(wav))


def extract_reference(ex, chunk=256):
    """Missing VGGish / CLAP / aesthetics features of the real-music reference segments (outputs/reference/sdd/)."""
    segments = [json.loads(line) for line in open(MANIFESTS / "sdd_reference.jsonl")]
    extract = {"vggish": ("emb", ex.vggish), "clap": ("audio", ex.clap_audio), "aesthetics": ("scores", ex.aesthetics)}
    todo = [name for name in extract if not (REFERENCE / f"{name}.npz").exists()]
    if not todo:
        return
    parts = {name: [] for name in todo}
    for i in range(0, len(segments), chunk):
        wav = torch.stack([load_clip(s["audio"], s["start"], s["duration"]) for s in segments[i:i + chunk]])
        loud = ex.level_normalised(wav)
        for name in todo:
            parts[name].append(extract[name][1](loud))
        print(f"reference features {todo}: {min(i + chunk, len(segments))}/{len(segments)}", flush=True)
    for name in todo:
        _save(REFERENCE / f"{name}.npz", tracks=[s["audio"] for s in segments],
              **{extract[name][0]: np.concatenate(parts[name])})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run directories (.../seed<k>)")
    parser.add_argument("--reference", action="store_true", help="extract the reference-set features")
    args = parser.parse_args()
    gpu.limit_memory()  # stay a good neighbour on shared GPUs
    torch.set_num_threads(16)
    ex = Extractors()
    if args.reference:
        extract_reference(ex)
    for run in args.runs:
        config = json.load(open(pathlib.Path(run) / "config.json"))
        rows = [json.loads(line) for line in open(MANIFESTS / f"{config['benchmark'].split('@')[0]}.jsonl")]
        extract_run(run, rows, ex)
        print("features:", run, flush=True)


if __name__ == "__main__":
    main()
