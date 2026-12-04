"""Diagnostics of the evidence d_t = log p_c - log p_u, measured before any guidance sweep.

    python -I -m eval.evidence_analysis teacher [--clips 256]     teacher-forced on real music (Song Describer)
    python -I -m eval.evidence_analysis onsets <run> [<run> ...]  does s_t lock to melody change points? (run traces)
    python -I -m eval.evidence_analysis alignment                 which melody / audio time alignment does the model expect?

`teacher` feeds the EnCodec tokens of real excerpts, with their own caption and chromagram, through the
language model under several condition branches and reports, per codebook:
  * NLL of the real tokens under each candidate "unconditional" branch
        N1 = public-API null: constant one-hot-C chroma x235 + zero text xL   (what vanilla inference uses)
        N2 = zero chroma x235 + zero text xL
        N3 = training structure: zero chroma x5 + zero text x1
  * how the evidence splits into melody evidence KL(text+melody || text) and text evidence KL(text || null)
  * whether the evidence is heavy-tailed (Renyi ratio D_3 / (3 D_1); 1 for a Gaussian log-ratio)
  * how much guided probability lands on tokens that both models find implausible (the "tail noise")
  * how much of static CFG's total perturbation KL(p_c || p~) comes from low-evidence steps
  * the same tail mass under clipped CFG with clip = 0 (infer_clipped_cfg.py), which cannot boost any token
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from common import gpu
from common.paths import OUTPUTS
from eval.features import load_clip
from eval.runner import RUNS, load_manifest

ANALYSIS = OUTPUTS / "analysis"
FRAMES_PER_CHROMA = 50 * 4096 / 32000  # 6.4 token frames per chroma frame


def kl(logp, logq):
    return (logp.exp() * (logp - logq)).sum(-1)


def renyi(logp, logq, order):
    return torch.logsumexp(order * logp + (1 - order) * logq, -1) / (order - 1)


def guided(logp_c, logp_u, lam):
    return torch.log_softmax(logp_u + lam * (logp_c - logp_u), -1)


def topk_renormalised(logp, k=250):
    kth = logp.topk(k, -1).values[..., -1:]
    return torch.log_softmax(logp.masked_fill(logp < kth, float("-inf")), -1)


@torch.no_grad()
def teacher(n_clips=256):
    from infer_base import MusicGenInference, load_models
    lm, compression = load_models()
    sampler = MusicGenInference((lm, compression), duration=10.0)
    rows = load_manifest("sdd_final")
    acc, count, profiles = {}, 0, {"s_by_frame": [], "eta": []}

    def add(name, value):  # value: [B, K, T] masked with nan at invalid positions -> running sum per codebook
        acc.setdefault(name, []).append(np.nanmean(value.float().cpu().numpy(), axis=(0, 2)) * value.shape[0])

    for batch_id in sorted({r["batch"] for r in rows}):
        clips = [r for r in rows if r["batch"] == batch_id]
        if len(clips) < 8 or count >= n_clips:
            continue
        B = len(clips)
        wav = torch.stack([load_clip(c["source"], c["start"], c["duration"]) for c in clips]).cuda()
        codes = compression.encode(wav[:, None])[0]  # the real music as tokens [B, K, T]
        chroma = torch.nn.functional.one_hot(torch.tensor([c["chroma"] for c in clips]), 12).float()
        with sampler.autocast():
            cond = sampler.build_conditions([c["text"] for c in clips], chroma=chroma)
            text, melody = cond["description"][0], cond["self_wav"][0]
            ones = lambda x: torch.ones_like(x[..., 0])
            zeros = lambda n: torch.zeros_like(text[:B, :1]).expand(B, n, -1)

            def log_probs(text_emb, melody_emb):
                tensors = {"description": (text_emb, ones(text_emb)), "self_wav": (melody_emb, ones(melody_emb))}
                out = lm.compute_predictions(codes, [], tensors)
                return torch.log_softmax(out.logits.float(), -1), out.mask

            L = text.shape[1]
            logp, mask = {}, None
            logp["text+melody"], mask = log_probs(text[:B], melody[:B])
            nulls = (("N1", melody[B:], text[B:]), ("N2", zeros(235), zeros(L)), ("N3", zeros(5), zeros(1)))
            for null, null_melody, null_text in nulls:
                logp[f"text|{null}"] = log_probs(text[:B], null_melody)[0]
                logp[f"null|{null}"] = log_probs(null_text, null_melody)[0]
        nan = lambda x: x.masked_fill(~mask, float("nan"))
        for name, lp in logp.items():
            add(f"nll/{name}", nan(-lp.gather(-1, codes.unsqueeze(-1)).squeeze(-1)))
        full = logp["text+melody"]
        for null in ("N1", "N2", "N3"):
            add(f"kl_joint/{null}", nan(kl(full, logp[f"null|{null}"])))  # what 2-branch CFG calls s_t
            add(f"kl_melody/{null}", nan(kl(full, logp[f"text|{null}"])))  # melody evidence given the text
            add(f"kl_text/{null}", nan(kl(logp[f"text|{null}"], logp[f"null|{null}"])))  # text evidence
            uncond = logp[f"null|{null}"]
            s = kl(full, uncond)
            add(f"renyi_ratio/{null}", nan(renyi(full, uncond, 3.0) / (3 * s.clamp_min(1e-6))))
            low = s <= nan(s)[~torch.isnan(nan(s))].median()  # low-evidence half of the tokens
            for lam in (3.0, 5.0, 8.0):
                g = guided(full, uncond, lam)
                gk = topk_renormalised(g)
                for eps in (1e-4, 1e-5):
                    tail = (torch.maximum(full, uncond) < np.log(eps))
                    add(f"tail_mass/{null}/lam{lam:g}/eps{eps:g}", nan((g.exp() * tail).sum(-1)))
                    add(f"tail_mass_top250/{null}/lam{lam:g}/eps{eps:g}", nan((gk.exp() * tail).sum(-1)))
                    if eps == 1e-4:  # the same mass, counted only on the low-evidence half of the tokens
                        add(f"tail_mass_top250_low_half/{null}/lam{lam:g}", nan((gk.exp() * tail).sum(-1) * low))
                outside = full < full.topk(250, -1).values[..., -1:]  # tokens outside the conditional's own top-250
                add(f"mass_outside_cond_top250/{null}/lam{lam:g}", nan((gk.exp() * outside).sum(-1)))
                clipped = topk_renormalised(torch.log_softmax(full + (lam - 1) * (full - uncond).clamp(max=0), -1))
                tail = torch.maximum(full, uncond) < np.log(1e-4)
                add(f"tail_mass_top250_clipped/{null}/lam{lam:g}", nan((clipped.exp() * tail).sum(-1)))
                perturbation = kl(full, g)  # how far guidance moves the sampling distribution from p_c
                add(f"perturbation/{null}/lam{lam:g}", nan(perturbation))
                add(f"perturbation_low_half/{null}/lam{lam:g}", nan(perturbation * low))
                add(f"renyi_excess/{null}/lam{lam:g}", nan(perturbation / ((lam - 1) ** 2 * s.clamp_min(1e-6))))
            if null == "N1":
                s0 = nan(s)[:, 0].float().cpu().numpy()  # codebook 0, [B, T]
                profiles["s_by_frame"].append(s0)
                for b, clip in enumerate(clips):  # event-triggered average around chroma change points
                    ch = np.array(clip["chroma"])
                    for i in np.nonzero(ch[1:] != ch[:-1])[0] + 1:
                        f = int(round(i * FRAMES_PER_CHROMA))
                        if 75 <= f < s0.shape[1] - 25:
                            profiles["eta"].append(s0[b, f - 25:f + 26])
        count += B
        print(f"teacher-forced: {count} clips", flush=True)

    result = {name: (np.sum(values, 0) / count).round(5).tolist() for name, values in acc.items()}
    result["clips"] = count
    s_by_frame = np.concatenate(profiles["s_by_frame"])
    result["s_k0_by_second"] = np.nanmean(s_by_frame.reshape(len(s_by_frame), 10, 50), axis=(0, 2)).round(4).tolist()
    result["s_k0_around_chroma_change"] = np.nanmean(np.stack(profiles["eta"]), 0).round(4).tolist()
    result["s_k0_mean_after_first_1.5s"] = float(np.nanmean(s_by_frame[:, 75:]))
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(ANALYSIS / "teacher_forced.json", "w"), indent=1)
    report_teacher(result)


def report_teacher(r):
    show = lambda key: " ".join(f"{v:8.4f}" for v in r[key]) + f"   | mean {np.mean(r[key]):.4f}"
    print(f"\nteacher-forced diagnostics on {r['clips']} real excerpts   (columns: codebooks 0..3)")
    print("NLL of the real tokens (nats/token), lower = better model of the data")
    for name in ("text+melody", "text|N1", "text|N2", "text|N3", "null|N1", "null|N2", "null|N3"):
        print(f"  {name:12s} {show('nll/' + name)}")
    for null in ("N1", "N2", "N3"):
        print(f"evidence with null {null}: joint KL  {show('kl_joint/' + null)}")
        print(f"                       melody KL {show('kl_melody/' + null)}")
        print(f"                       text KL   {show('kl_text/' + null)}")
        print(f"   Renyi ratio D3/(3 D1)         {show('renyi_ratio/' + null)}")
        for lam in ("3", "5", "8"):
            share = np.array(r[f"perturbation_low_half/{null}/lam{lam}"]) / np.array(r[f"perturbation/{null}/lam{lam}"])
            print(f"   lam={lam}: perturbation KL(p_c||p~) {show(f'perturbation/{null}/lam{lam}')}"
                  f"\n          share from the low-evidence half of tokens: " + " ".join(f"{v:6.3f}" for v in share))
            for text, key in (
                    ("guided mass on tail tokens (max(p_c,p_u)<1e-4): before top-k", "tail_mass/{}/lam{}/eps0.0001"),
                    ("                                                after top-250", "tail_mass_top250/{}/lam{}/eps0.0001"),
                    ("... of which on the low-evidence half of tokens:", "tail_mass_top250_low_half/{}/lam{}"),
                    ("the same tail mass under clipped CFG (clip = 0), after top-250:", "tail_mass_top250_clipped/{}/lam{}"),
                    ("mass outside the conditional's own top-250 (after top-250 on p~)", "mass_outside_cond_top250/{}/lam{}")):
                print(f"          {text:66s} {show(key.format(null, lam))}")
    print("codebook-0 evidence by second of the clip:", r["s_k0_by_second"])
    eta = r["s_k0_around_chroma_change"]
    print(f"codebook-0 evidence around chroma change points (N1): mean elsewhere {r['s_k0_mean_after_first_1.5s']:.4f}; "
          f"-0.5s {eta[0]:.4f}  -0.2s {eta[15]:.4f}  0 {eta[25]:.4f}  +0.2s {eta[35]:.4f}  +0.5s {eta[50]:.4f}  "
          f"peak {max(eta):.4f} at {(int(np.argmax(eta)) - 25) * 20} ms")


def _auroc(positive, negative):
    """Probability that a random positive value exceeds a random negative one (ties count half)."""
    values = np.concatenate([positive, negative])
    ranks = np.empty(len(values))
    order = np.argsort(values, kind="stable")
    ranks[order] = np.arange(1, len(values) + 1)
    for v in np.unique(values[np.concatenate([[False], np.diff(values[order]) == 0])]):  # average ranks of ties
        ranks[values == v] = ranks[values == v].mean()
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def onsets(run, skip=50, post=6, far=13, half=25, n_null=500):
    """Does the evidence s_t recorded while generating lock to the melody's change points?

    Events are note onsets that change the pitch class (what the chromagram can show), in token frames (20 ms).
    Per codebook: the event-triggered average of s_t, the ratio of its mean in the `post` frames after an event to
    its mean more than `far` frames away from any event, the AUROC of s_t for telling those two sets apart, and a
    null distribution of the ratio from circular shifts of the event train. The first `skip` frames are excluded
    (the evidence is much larger at the start of a clip, whatever the melody does).
    """
    run = pathlib.Path(run).resolve()
    rows = {row["clip"]: row for row in load_manifest(json.load(open(run / "config.json"))["benchmark"])}
    traces, events = [], []
    for batch in sorted((run / "batches").glob("b*.npz")):
        z = np.load(batch)
        for clip, s in zip(z["clips"], z["trace_s"]):
            notes = rows[str(clip)]["notes"]
            change = [on for (on, _, p), (_, _, q) in zip(notes[1:], notes[:-1]) if p % 12 != q % 12]
            traces.append(s)
            events.append(np.unique(np.round(np.array(change) * 50).astype(int)))
    traces = np.stack(traces)  # [N, K, T]
    N, K, T = traces.shape
    rng = np.random.default_rng(0)

    def masks(event_lists):
        after, near = np.zeros((N, T), bool), np.zeros((N, T), bool)
        for i, ev in enumerate(event_lists):
            for f in ev:
                after[i, max(f, 0):f + post + 1] = True
                near[i, max(f - far, 0):f + far + 1] = True
        valid = np.zeros((N, T), bool)
        valid[:, skip:] = True
        return after & valid, ~near & valid

    after, away = masks(events)
    result = {"clips": N, "events_per_clip": float(np.mean([len(e) for e in events]))}
    for k in range(K):
        s = traces[:, k]
        windows = [s[i, f - half:f + half + 1] for i, ev in enumerate(events) for f in ev if skip + half <= f < T - half]
        ratio = float(s[after].mean() / s[away].mean())
        null = []
        for _ in range(n_null):
            shifted = [np.sort((ev + rng.integers(far, T - far)) % T) for ev in events]
            a, b = masks(shifted)
            null.append(s[a].mean() / s[b].mean())
        result[f"k{k}"] = {"mean_after_change": float(s[after].mean()), "mean_away": float(s[away].mean()),
                           "ratio": ratio, "auroc": _auroc(s[after], s[away]), "null_ratio_mean": float(np.mean(null)),
                           "null_ratio_p95": float(np.percentile(null, 95)),
                           "p_value": float(np.mean(np.array(null) >= ratio)),
                           "event_triggered_average": np.mean(windows, 0).round(5).tolist()}
    result["s_by_second"] = traces.reshape(N, K, T // 50, 50).mean(axis=(0, 3)).round(4).tolist()
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    name = "onsets_" + "_".join(run.relative_to(RUNS).parts).replace("=", "") + ".json"
    json.dump(result, open(ANALYSIS / name, "w"), indent=1)
    print(f"\n{run.relative_to(RUNS)}: {N} clips, {result['events_per_clip']:.1f} pitch-class changes per clip")
    for k in range(K):
        r = result[f"k{k}"]
        print(f"  codebook {k}: s after a change {r['mean_after_change']:.4f} vs away {r['mean_away']:.4f}  "
              f"ratio {r['ratio']:.2f} (shuffled: {r['null_ratio_mean']:.2f}, 95% {r['null_ratio_p95']:.2f}, "
              f"p={r['p_value']:.3f})  AUROC {r['auroc']:.3f}")
    print("  mean s by second, codebook 0:", result["s_by_second"][0])
    return result


@torch.no_grad()
def alignment(n_clips=128, shifts_ms=(-192, -128, -64, 0, 64, 128, 192, 256, 320), lam=3.0):
    """Which time alignment between melody and audio does the model expect, and which does guidance favour?

    Real excerpts are fed teacher-forced as tokens while their melody is taken from the same recording `shift`
    earlier, so that the audio runs `shift` ahead of the melody it is conditioned on. Reported per shift: the
    NLL of the real tokens under the conditional model p_c and under the guided distribution
    p~ = p_u (p_c / p_u)^lam. The minimum of the first curve is the alignment the model was trained with; if the
    second has its minimum at a larger shift, guidance prefers audio that is early."""
    from common.seeding import seed_all
    from infer_base import MusicGenInference, load_models
    lm, compression = load_models()
    sampler = MusicGenInference((lm, compression), duration=10.0)
    conditioner = lm.condition_provider.conditioners["self_wav"]
    rows = load_manifest("sdd_final")
    total, count = np.zeros((len(shifts_ms), 2, lm.num_codebooks)), 0
    for batch_id in sorted({r["batch"] for r in rows}):
        clips = [r for r in rows if r["batch"] == batch_id]
        if len(clips) < 8 or count >= n_clips:
            continue
        B = len(clips)
        wav = torch.stack([load_clip(c["source"], c["start"], c["duration"]) for c in clips]).cuda()
        codes = compression.encode(wav[:, None])[0]  # the real music as tokens [B, K, T]
        token = codes.unsqueeze(-1)
        for j, shift in enumerate(shifts_ms):
            source = torch.stack([load_clip(c["source"], c["start"] - shift / 1000, c["duration"]) for c in clips]).cuda()
            seed_all(0)  # demucs applies a random time shift
            with torch.autocast("cuda", dtype=torch.float16):
                chroma = conditioner._compute_wav_embedding(source[:, None], 32000)  # one-hot [B, T_c, 12]
            with sampler.autocast():
                cond = sampler.build_conditions([c["text"] for c in clips], chroma=chroma.float())
                out = lm.compute_predictions(torch.cat([codes, codes]), [], cond)
            logp = torch.log_softmax(out.logits.float(), -1)
            logp_c, logp_u, mask = logp[:B], logp[B:], out.mask[:B]
            guided = torch.log_softmax(logp_u + lam * (logp_c - logp_u), -1)
            for i, lp in enumerate((logp_c, guided)):
                nll = (-lp.gather(-1, token).squeeze(-1)).masked_fill(~mask, float("nan"))
                total[j, i] += np.nanmean(nll.float().cpu().numpy(), axis=(0, 2)) * B
        count += B
        print(f"alignment: {count} clips", flush=True)
    nll = total / count  # [shift, (conditional, guided), codebook]
    result = {"clips": count, "lam": lam, "shift_ms": list(shifts_ms), "nll_conditional": nll[:, 0].round(5).tolist(),
              "nll_guided": nll[:, 1].round(5).tolist()}
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(ANALYSIS / "alignment.json", "w"), indent=1)
    print(f"\nNLL of real tokens (nats/token) when the audio runs `shift` ahead of its melody; {count} excerpts, lambda = {lam:g}")
    print("shift (ms)   conditional: codebook 0, mean      guided: codebook 0, mean")
    for j, shift in enumerate(shifts_ms):
        print(f"{shift:+9d}    {nll[j, 0, 0]:.4f}  {nll[j, 0].mean():.4f}                {nll[j, 1, 0]:.4f}  {nll[j, 1].mean():.4f}")
    for i, name in enumerate(("conditional", "guided")):
        print(f"best shift, {name}: {shifts_ms[int(nll[:, i].mean(1).argmin())]:+d} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["teacher", "onsets", "alignment"])
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--clips", type=int, default=256)
    args = parser.parse_args()
    if args.command == "teacher":
        gpu.limit_memory()
        teacher(args.clips)
    if args.command == "alignment":
        gpu.limit_memory()
        alignment(min(args.clips, 128))
    for run in args.runs:
        onsets(run)


if __name__ == "__main__":
    main()
