"""The result tables of the write-up, as markdown.

    python -I -m eval.report [table ...]            # default: all tables; names are the keys of TABLES

Reads outputs/metrics/<benchmark>.csv and the paired bootstrap replicates written by eval.metrics. A table lists
runs of one benchmark; with a reference run it also gives the paired difference of every run to it
(95 % interval, songs resampled; * = the interval excludes zero).
"""
import sys

import numpy as np
import pandas as pd

from common.paths import OUTPUTS

COLUMNS = [("adh_stem", "adherence, frame-exact", "{:.3f}"), ("adh_stem_c", "adherence, offset removed", "{:.3f}"),
           ("adh_mix_c", "full mix, offset removed", "{:.3f}"), ("lag_ms", "timing (ms)", "{:+.0f}"),
           ("adh_f0_lag", "note accuracy", "{:.3f}"), ("clap_text", "text match", "{:.3f}"),
           ("pq", "production quality", "{:.2f}"), ("se", "SongEval", "{:.2f}"), ("fad_vgg", "FAD ↓", "{:.2f}")]
DIFFERENCES = [m for m, _, _ in COLUMNS if m != "lag_ms"]

Q75, Q90 = "0.07_0.042_0.026_0.021", "0.19_0.1_0.05_0.036"  # quantiles of the step evidence, per codebook (nats)
M75 = "0.074_0.043_0.025_0.019"  # 75th percentile of the melody evidence
STATIC = [(f"static λ = {lam}", f"static/cfg_coef={lam}") for lam in ("1", "1.5", "2", "3", "6")]
RULES = [  # (label, run) of the rules that were taken to the held-out sets
    ("the proposal: scale up with the step evidence", f"adaptive/lambda_max=3,tau={Q75}"),
    ("the proposal reversed: scale down with the step evidence", f"capped/lambda_max=3,tau={Q90}"),
    ("scale 1 while a melody change is 0.2 s ahead", "scheduled/schedule=cwindow@lo=1+hi=3+pre=0.2+post=0"),
    ("… 0.3 s ahead", "scheduled/schedule=cwindow@lo=1+hi=3+pre=0.3+post=0"),
    ("… windows at random times (control)", "scheduled/schedule=random@lo=1+hi=3+pre=0.3+post=0"),
    ("… windows at random times (control)", "scheduled/schedule=random@lo=1+hi=3+pre=0.2+post=0"),
    ("promotion down with the step evidence", f"splitlocal/hi={Q75},lam_down=3,lam_hi=1,lam_lo=3,lo=0"),
    ("promotion hold without the share limit, 0.15 s", "splitscheduled/lam_down=3,schedule=cwindow@lo=0+hi=3+pre=0.15+post=0"),
    ("promotion hold without the share limit, 0.2 s", "splitscheduled/lam_down=3,schedule=cwindow@lo=0+hi=3+pre=0.2+post=0"),
    ("promotion hold without the share limit, 0.25 s", "splitscheduled/lam_down=3,schedule=cwindow@lo=0+hi=3+pre=0.25+post=0"),
    ("… windows at random times (control)", "splitscheduled/lam_down=3,schedule=random@lo=0+hi=3+pre=0.25+post=0"),
    ("… windows at random times (control)", "splitscheduled/lam_down=3,schedule=random@lo=0+hi=3+pre=0.2+post=0"),
    ("… 0.2 s, λ_hold = −1", "hold/cfg_coef=3,hold=0.2,lam_hold=-1,share=0"),
    ("**promotion hold** (0.2 s, at most half the note, λ_hold = 0)", "hold/cfg_coef=3,hold=0.2,lam_hold=0,share=0.5"),
    ("… with λ_hold = −1", "hold/cfg_coef=3,hold=0.2,lam_hold=-1,share=0.5"),
    ("… with hold 0.3 s and λ_hold = −1", "hold/cfg_coef=3,hold=0.3,lam_hold=-1,share=0.5"),
    ("one scale per candidate: clipped CFG, λ = 6, clip 0.1", "clipped/cfg_coef=6,clip=0.1"),
    ("separate scales: text 3, melody 2", "dual/lam_melody=2,lam_text=3"),
    ("separate scales: text 6, melody 2", "dual/lam_melody=2,lam_text=6"),
    ("separate scales: text 6, melody 3", "dual/lam_melody=3,lam_text=6"),
    ("**separate scales (text 3, melody 2) + promotion hold**", "dual_hold/hold=0.2,lam_hold=0,lam_melody=2,lam_text=3,share=0.5"),
    ("separate scales (text 3, melody 3) + promotion hold", "dual_hold/hold=0.2,lam_hold=0,lam_melody=3,lam_text=3,share=0.5"),
    ("… without the share limit", "dualhold/lam_melody=3,lam_text=3,schedule=cwindow@lo=0+hi=3+pre=0.2+post=0"),
    ("… without the share limit, λ_hold = −1", "dual_hold/hold=0.2,lam_hold=-1,lam_melody=3,lam_text=3,share=0"),
    ("separate scales + melody promotion down with its evidence", f"dualsplitlocal/hi={M75},lam_hi=1,lam_lo=3,lam_melody=3,lam_text=3,lo=0"),
    ("separate scales + clipped melody, λ_melody = 6, clip 0.25", "dualclipped/clip=0.25,lam_melody=6,lam_text=3"),
]
TWO_SEEDS = [STATIC[0], STATIC[3]] + [row for row in RULES if row[0].startswith("**")]  # the runs that have a second seed
TABLES = {  # name: (metrics table, rows, reference run for the paired differences)
    "pop909_final": ("pop909_final", STATIC + RULES, "static/cfg_coef=3"),
    "sdd_final": ("sdd_final", STATIC + RULES, "static/cfg_coef=3"),
    "pop909_final_2seeds": ("pop909_final_2seeds", TWO_SEEDS, "static/cfg_coef=3"),  # eval.metrics --seeds 0,1 --name ...
    "sdd_final_2seeds": ("sdd_final_2seeds", TWO_SEEDS, "static/cfg_coef=3"),
    "pop909_final@large": ("pop909_final@musicgen-melody-large", STATIC + RULES, "static/cfg_coef=3"),  # the larger model
    "sdd_final@large": ("sdd_final@musicgen-melody-large", STATIC + RULES, "static/cfg_coef=3"),
}


def table(benchmark, rows, reference=None):
    if not (OUTPUTS / "metrics" / f"{benchmark}.csv").exists():
        return
    values = pd.read_csv(OUTPUTS / "metrics" / f"{benchmark}.csv").set_index("run")
    boot = np.load(OUTPUTS / "metrics" / f"{benchmark}_boot.npz")
    rows = [(text, run) for text, run in rows if run in values.index]
    columns = [c for c in COLUMNS if c[0] in values]
    print(f"### {benchmark}: {int(values['clips'].iloc[0])} clips per run\n")
    print("| | " + " | ".join(title for _, title, _ in columns) + " |\n|---|" + "---|" * len(columns))
    for text, run in rows:
        print(f"| {text} | " + " | ".join(fmt.format(values.loc[run, m]) for m, _, fmt in columns) + " |")
    if reference is None or reference not in values.index:
        return
    metrics = [(m, title) for m, title, _ in columns if m in DIFFERENCES]
    print(f"\nPaired differences to `{reference}` (95 % interval; * excludes zero):\n")
    print("| | " + " | ".join(title for _, title in metrics) + " |\n|---|" + "---|" * len(metrics))
    for text, run in rows:
        if run == reference:
            continue
        cells = []
        for m, _ in metrics:
            if f"{run}|{m}" not in boot or f"{reference}|{m}" not in boot:
                cells.append("")
                continue
            lo, hi = np.percentile(boot[f"{run}|{m}"] - boot[f"{reference}|{m}"], [2.5, 97.5])
            star = "*" if lo > 0 or hi < 0 else ""
            cells.append(f"{values.loc[run, m] - values.loc[reference, m]:+.3f} ({lo:+.3f} … {hi:+.3f}){star}")
        print(f"| {text} | " + " | ".join(cells) + " |")


def main():
    for name in sys.argv[1:] or TABLES:
        table(*TABLES[name])
        print()


if __name__ == "__main__":
    main()
