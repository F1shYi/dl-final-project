"""Result tables and paired comparisons of the full-scale runs, as markdown (used in docs/final_method.md).

    python -I -m eval.report pop909_final
    python -I -m eval.report sdd_final

Reads outputs/metrics/<benchmark>.csv and the paired bootstrap replicates written by eval.metrics. Numbered
comparisons are the claims frozen in docs/exploration/06_freeze.md; those marked "+" compare the same runs further.
"""
import sys

import numpy as np
import pandas as pd

from common.paths import OUTPUTS

Q75, Q75_ZN = "0.07_0.042_0.026_0.021", "0.044_0.03_0.02_0.016"  # the proposal's tau (per codebook, nats)
CAPPED = "capped+zn/lambda_max=3,tau=0.1_0.062_0.036_0.027"  # the proposal's rule with the direction reversed
CLIP, CLIP0 = "clipped+zn/cfg_coef=3,clip=0.25", "clipped+zn/cfg_coef=3,clip=0"
DELAY = ",melody_delay=0.128"

ROWS = [  # (row label, run)
    ("no guidance (λ = 1)", "static/cfg_coef=1"),
    ("no guidance (λ = 1)", "static+zn/cfg_coef=1"),
    ("static CFG as released, λ = 1.5", "static/cfg_coef=1.5"),
    ("static CFG as released, λ = 2", "static/cfg_coef=2"),
    ("**static CFG as released, λ = 3** (MusicGen default)", "static/cfg_coef=3"),
    ("static CFG as released, λ = 6", "static/cfg_coef=6"),
    ("static CFG, zero null, λ = 1.5", "static+zn/cfg_coef=1.5"),
    ("static CFG, zero null, λ = 2", "static+zn/cfg_coef=2"),
    ("static CFG, zero null, λ = 3", "static+zn/cfg_coef=3"),
    ("static CFG, zero null, λ = 6", "static+zn/cfg_coef=6"),
    ("the proposal, λ_max = 3 (as released)", f"adaptive/lambda_max=3,tau={Q75}"),
    ("the proposal, λ_max = 3 (zero null)", f"adaptive+zn/lambda_max=3,tau={Q75_ZN}"),
    ("the proposal's rule reversed, λ_max = 3 (zero null)", CAPPED),
    ("clipped CFG, λ = 3, clip 0.25", CLIP),
    ("clipped CFG, λ = 3, clip 0", CLIP0),
    ("clipped CFG, λ = 6, clip 0", "clipped+zn/cfg_coef=6,clip=0"),
    ("static CFG, zero null, λ = 1.5 + delay 0.128 s", "static+zn/cfg_coef=1.5,melody_delay=0.128"),
    ("static CFG, zero null, λ = 3 + delay 0.128 s", "static+zn/cfg_coef=3,melody_delay=0.128"),
    ("clipped CFG, λ = 3, clip 0 + delay 0.064 s", CLIP0 + ",melody_delay=0.064"),
    ("clipped CFG, λ = 3, clip 0.25 + delay 0.128 s", CLIP + DELAY),
]
COLUMNS = [("adh_stem", "melody adherence (stems)", "{:.3f}"), ("adh_mix", "chroma similarity (full mix)", "{:.3f}"),
           ("adh_tol", "adherence, ±128 ms", "{:.3f}"), ("lag_ms", "melody timing (ms)", "{:+.0f}"),
           ("adh_f0_lag", "note accuracy", "{:.3f}"), ("fad_vgg", "FAD", "{:.2f}"), ("fad_clap", "FAD (CLAP)", "{:.3f}"),
           ("pq", "production quality", "{:.2f}"), ("clap_text", "text match", "{:.3f}")]
CLAIMS = [  # (comparison, run A, run B): the difference A - B. Numbered: the claims frozen before the held-out run
    ("1. the proposal vs static CFG, same λ (as released)", f"adaptive/lambda_max=3,tau={Q75}", "static/cfg_coef=3"),
    ("1. the proposal vs static CFG, same λ (zero null)", f"adaptive+zn/lambda_max=3,tau={Q75_ZN}", "static+zn/cfg_coef=3"),
    ("2. static λ = 3 vs no guidance", "static/cfg_coef=3", "static/cfg_coef=1"),
    ("2. static λ = 3 vs no guidance (zero null)", "static+zn/cfg_coef=3", "static+zn/cfg_coef=1"),
    ("3. zero null vs the branch as released, static λ = 3", "static+zn/cfg_coef=3", "static/cfg_coef=3"),
    ("4. clipped CFG (clip 0.25) vs static, λ = 3", CLIP, "static+zn/cfg_coef=3"),
    ("4. clipped CFG (clip 0) vs static, λ = 3", CLIP0, "static+zn/cfg_coef=3"),
    ("4. clipped CFG (clip 0) vs static, λ = 6", "clipped+zn/cfg_coef=6,clip=0", "static+zn/cfg_coef=6"),
    ("5. clipped (clip 0.25) + delay vs static + delay, λ = 3", CLIP + ",melody_delay=0.128",
     "static+zn/cfg_coef=3,melody_delay=0.128"),
    ("6. clipped + zero null + delay vs MusicGen as released (static λ = 3)", CLIP + DELAY, "static/cfg_coef=3"),
    ("6. static + zero null + delay vs MusicGen as released", "static+zn/cfg_coef=3" + DELAY, "static/cfg_coef=3"),
    # further comparisons between the same runs
    ("+ reversed rule vs the proposal (same statistic, same λ_max)", CAPPED, f"adaptive+zn/lambda_max=3,tau={Q75_ZN}"),
    ("+ reversed rule vs static λ = 3", CAPPED, "static+zn/cfg_coef=3"),
    ("+ reversed rule vs static λ = 2 (same average scale)", CAPPED, "static+zn/cfg_coef=2"),
    ("+ clipped CFG (clip 0.25) vs the reversed rule", CLIP, CAPPED),
    ("+ clipped CFG (clip 0.25), λ = 3 vs static λ = 2 (equal text match)", CLIP, "static+zn/cfg_coef=2"),
    ("+ clipped CFG (clip 0.25), λ = 3 vs static λ = 1.5", CLIP, "static+zn/cfg_coef=1.5"),
    ("+ clipped CFG (clip 0), λ = 3 vs static λ = 1.5", CLIP0, "static+zn/cfg_coef=1.5"),
    ("+ clipped CFG (clip 0), λ = 3 vs no guidance", CLIP0, "static/cfg_coef=1"),
    ("+ clipped CFG (clip 0), λ = 3 vs no guidance", CLIP0, "static+zn/cfg_coef=1"),
    ("+ melody delay vs none, static λ = 3", "static+zn/cfg_coef=3,melody_delay=0.128", "static+zn/cfg_coef=3"),
    ("+ melody delay vs none, clipped CFG (clip 0.25)", CLIP + ",melody_delay=0.128", CLIP),
    ("+ clipped (clip 0.25) + delay vs static λ = 1.5 + delay", CLIP + ",melody_delay=0.128",
     "static+zn/cfg_coef=1.5,melody_delay=0.128"),
]
CLAIM_METRICS = [("adh_stem", "Δ adherence (stems)"), ("adh_mix", "Δ chroma similarity (mix)"),
                 ("adh_f0_lag", "Δ note accuracy"), ("fad_vgg", "Δ FAD"), ("fad_clap", "Δ FAD (CLAP)"),
                 ("pq", "Δ production quality"), ("clap_text", "Δ text match")]


def main():
    benchmark = sys.argv[1]
    table = pd.read_csv(OUTPUTS / "metrics" / f"{benchmark}.csv").set_index("run")
    boot = np.load(OUTPUTS / "metrics" / f"{benchmark}_boot.npz")
    print(f"### {benchmark}: {int(table['clips'].iloc[0])} clips per run\n")
    print("| | " + " | ".join(title for _, title, _ in COLUMNS) + " |\n|---|" + "---|" * len(COLUMNS))
    seen = set()
    for text, run in ROWS:
        values = tuple(table.loc[run, [m for m, _, _ in COLUMNS]].round(6)) if run in table.index else None
        if values is None or values in seen:  # λ = 1 is the same run under both nulls
            continue
        seen.add(values)
        print(f"| {text} | " + " | ".join(fmt.format(table.loc[run, m]) for m, _, fmt in COLUMNS) + " |")

    print("\nPaired differences over songs (95 % bootstrap interval):\n")
    print("| comparison | " + " | ".join(title for _, title in CLAIM_METRICS) + " | timing (ms) |")
    print("|---|" + "---|" * (len(CLAIM_METRICS) + 1))
    for text, a, b in CLAIMS:
        if a not in table.index or b not in table.index:
            continue
        cells = []
        for metric, _ in CLAIM_METRICS:
            d = boot[f"{a}|{metric}"] - boot[f"{b}|{metric}"]
            lo, hi = np.percentile(d, [2.5, 97.5])
            cells.append(f"{table.loc[a, metric] - table.loc[b, metric]:+.3f} ({lo:+.3f} … {hi:+.3f})")
        print(f"| {text} | " + " | ".join(cells) + f" | {table.loc[a, 'lag_ms']:+.0f} vs {table.loc[b, 'lag_ms']:+.0f} |")


if __name__ == "__main__":
    main()
