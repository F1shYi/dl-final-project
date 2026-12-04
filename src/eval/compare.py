"""Does a run leave the curve of constant guidance scales?  Quality gained at matched melody adherence.

    python -I -m eval.compare pop909_explore --filter local/ [--baseline '^static/cfg_coef=[0-9.]+$'] [--ref RUN]

The baseline is a set of constant-scale runs (by default the static sweep). For a candidate run and one adherence
measure, the matched baseline is the best one among the constant scales that adhere at least as well:

    gain(quality) = quality(candidate) - max over baseline runs with adherence >= adherence(candidate) of quality

(if no constant scale adheres as well, the one that adheres best is taken; for FAD the sign is turned so that a
positive gain is always an improvement). A candidate that only moves along the static curve has gains <= 0;
gains > 0 mean that no constant scale gives this quality without giving up adherence. The comparison is redone
in every bootstrap replicate of eval.metrics (songs resampled, paired across runs); `*` marks a 95 % interval
that excludes zero. It is printed for both readings of the adherence: frame-exact (`adh_stem`) and with a
constant offset removed (`adh_stem_c`).

`--ref RUN` adds plain paired differences of every metric against one run.
"""
import argparse
import re

import numpy as np
import pandas as pd

from common.paths import OUTPUTS

READINGS = (("adh_stem", "frame-exact"), ("adh_stem_c", "offset removed"))
QUALITIES = ("adh_f0_lag", "adh_mix_c", "clap_text", "pq", "ce", "se", "fad_vgg")
LOWER_IS_BETTER = {"fad_vgg"}
SHOWN = ("adh_stem", "adh_stem_c", "adh_stem_in", "adh_mix_c", "lag_ms", "adh_f0_lag", "clap_text", "pq", "ce", "se",
         "fad_vgg", "lam", "tail", "ent")
SHORT = {"adh_stem": "exact", "adh_stem_c": "comp", "adh_stem_in": "pitch", "adh_mix_c": "mix_c", "lag_ms": "lag",
         "adh_f0_lag": "note", "clap_text": "text", "fad_vgg": "fad"}


def load(benchmark):
    table = pd.read_csv(OUTPUTS / "metrics" / f"{benchmark}.csv").set_index("run")
    return table, np.load(OUTPUTS / "metrics" / f"{benchmark}_boot.npz")


def matched_gain(table, boot, run, baseline, adherence, quality):
    """(gain, lo, hi, matched baseline run) of `quality` for `run` against the baseline at matched `adherence`."""
    sign = -1.0 if quality in LOWER_IS_BETTER else 1.0
    def gain(adh_c, q_c, adh_b, q_b):  # arrays over the baseline runs in the last axis
        allowed = adh_b >= np.minimum(adh_c, adh_b.max(-1))[..., None]
        best = np.where(allowed, sign * q_b, -np.inf)
        return sign * q_c - best.max(-1), best.argmax(-1)
    point, which = gain(np.float64(table.loc[run, adherence]), np.float64(table.loc[run, quality]),
                        table.loc[baseline, adherence].to_numpy(), table.loc[baseline, quality].to_numpy())
    if f"{run}|{quality}" not in boot or f"{run}|{adherence}" not in boot:
        return point, np.nan, np.nan, baseline[int(which)]
    reps, _ = gain(boot[f"{run}|{adherence}"], boot[f"{run}|{quality}"],
                   np.stack([boot[f"{b}|{adherence}"] for b in baseline], -1),
                   np.stack([boot[f"{b}|{quality}"] for b in baseline], -1))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return point, lo, hi, baseline[int(which)]


def difference(table, boot, a, b, metric):
    """Paired difference a - b of one metric with its 95 % interval."""
    point = table.loc[a, metric] - table.loc[b, metric]
    if f"{a}|{metric}" not in boot or f"{b}|{metric}" not in boot:
        return point, np.nan, np.nan
    lo, hi = np.percentile(boot[f"{a}|{metric}"] - boot[f"{b}|{metric}"], [2.5, 97.5])
    return point, lo, hi


def _cell(point, lo, hi, width=7):
    star = "*" if (lo > 0 or hi < 0) else " "
    return f"{point:+{width}.3f}{star}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark")
    parser.add_argument("--filter", nargs="*", default=[""], help="show runs whose name contains one of these texts")
    parser.add_argument("--exclude", nargs="*", default=[], help="... and none of these")
    parser.add_argument("--baseline", nargs="*", default=[r"^static/cfg_coef=[0-9.]+$"],
                        help="regular expressions selecting the constant-scale runs")
    parser.add_argument("--ref", help="also print paired differences of every metric against this run")
    parser.add_argument("--sort", default="run")
    args = parser.parse_args()
    table, boot = load(args.benchmark)
    baseline = [run for run in table.index if any(re.search(pattern, run) for pattern in args.baseline)]
    runs = [run for run in table.index if any(text in run for text in args.filter)
            and not any(text in run for text in args.exclude)]
    runs = sorted(runs, key=lambda run: run if args.sort == "run" else -table.loc[run, args.sort])
    shown = [m for m in SHOWN if m in table]
    qualities = [q for q in QUALITIES if q in table]
    width = max(len(run) for run in runs + baseline) + 1

    print(f"{args.benchmark}: {int(table['clips'].iloc[0])} clips per run; baseline = {len(baseline)} constant-scale runs\n")
    print("values".ljust(width) + " ".join(f"{SHORT.get(m, m):>7}" for m in shown))
    for run in baseline + ["-"] + runs:
        if run == "-":
            print("-" * width)
        else:
            print(run.ljust(width) + " ".join(f"{table.loc[run, m]:7.3f}" if m != "lag_ms" else f"{table.loc[run, m]:7.0f}"
                                               for m in shown))
    for adherence, title in READINGS:
        print(f"\nquality gained at matched adherence ({title}); * = 95 % interval excludes 0; last column: matched run")
        print("".ljust(width) + " ".join(f"{SHORT.get(q, q):>8}" for q in qualities))
        for run in runs:
            if run in baseline:
                continue
            cells = [matched_gain(table, boot, run, baseline, adherence, q) for q in qualities]
            print(run.ljust(width) + " ".join(_cell(*c[:3]) for c in cells) + "   " + cells[-2][3].split("/", 1)[1])
    if args.ref:
        print(f"\npaired differences against {args.ref}; * = 95 % interval excludes 0")
        metrics = [m for m in shown if m not in ("lam", "tail", "ent", "lag_ms")]
        print("".ljust(width) + " ".join(f"{SHORT.get(m, m):>8}" for m in metrics))
        for run in runs:
            print(run.ljust(width) + " ".join(_cell(*difference(table, boot, run, args.ref, m)) for m in metrics))


if __name__ == "__main__":
    main()
