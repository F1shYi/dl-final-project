"""Compare runs with the static-CFG frontier: adherence gained at matched audio quality.

    python -I -m eval.frontier pop909_explore [--baseline static] [--adherence adh_stem] [--quality fad_vgg]

The baseline is the sweep `<baseline>/cfg_coef=<lambda>`, read as a curve in the (quality, adherence) plane and
interpolated linearly in lambda between the swept values. For a candidate run with adherence A and quality Q,

    gain = A - (best adherence anywhere on the static curve at quality no worse than Q)

so gain > 0 means that no static scale reaches the candidate's adherence without giving up quality: the
candidate lies beyond the static frontier. (A candidate with better quality than every static scale is compared
with the best-quality static point.) The dual, `quality_gain`, is the best static quality at adherence >= A
minus Q. No shape is assumed for the static curve. Confidence intervals use the song-level bootstrap replicates
written by eval.metrics, which are paired across runs; the whole comparison is redone in every replicate.
"""
import argparse

import numpy as np
import pandas as pd

from common.paths import OUTPUTS
from eval import stats

HIGHER_IS_BETTER = {"pq", "ce", "cu", "clap_text"}  # quality metrics that are scores rather than distances


def _curve(lam, adherence, cost, points=400):
    grid = np.linspace(lam[0], lam[-1], points)
    return np.interp(grid, lam, adherence), np.interp(grid, lam, cost), grid


def _static_adherence_at(lam, adherence, cost, cost_c):
    """Best adherence on the static curve at cost <= cost_c (cost = quality oriented so that lower is better)."""
    adh, cst, grid = _curve(lam, adherence, cost)
    allowed = cst <= max(cost_c, cst.min())
    best = np.argmax(np.where(allowed, adh, -np.inf))
    return adh[best], grid[best]


def _static_cost_at(lam, adherence, cost, adherence_c):
    """Lowest cost on the static curve at adherence >= adherence_c (nan if the curve never gets there)."""
    adh, cst, _ = _curve(lam, adherence, cost)
    reached = adh >= adherence_c
    return cst[reached].min() if reached.any() else np.nan


def frontier(benchmark, baseline="static", adherence="adh_stem", quality="fad_vgg"):
    """Table of adherence / quality gains of every non-baseline run against the static curve."""
    table = pd.read_csv(OUTPUTS / "metrics" / f"{benchmark}.csv").set_index("run")
    boot = np.load(OUTPUTS / "metrics" / f"{benchmark}_boot.npz")
    sign = -1.0 if quality in HIGHER_IS_BETTER else 1.0  # turn the quality metric into a cost
    prefix = f"{baseline}/cfg_coef="
    base = sorted((float(run[len(prefix):]), run) for run in table.index if run.startswith(prefix) and "," not in run)
    if base[0][0] > 1 and "static/cfg_coef=1" in table.index:  # lambda = 1 ignores the unconditional branch:
        base.insert(0, (1.0, "static/cfg_coef=1"))  # the unguided run belongs to every static curve
    lam = np.array([l for l, _ in base])
    point = lambda run, metric: float(table.loc[run, metric])
    reps = lambda run, metric: boot[f"{run}|{metric}"]
    base_adh = np.array([point(r, adherence) for _, r in base])
    base_cost = sign * np.array([point(r, quality) for _, r in base])
    base_adh_b = np.stack([reps(r, adherence) for _, r in base], 1)  # [n_boot, n_lambda]
    base_cost_b = sign * np.stack([reps(r, quality) for _, r in base], 1) if f"{base[0][1]}|{quality}" in boot else None

    out = []
    for run in table.index:
        if run in [r for _, r in base]:
            continue
        a, c = point(run, adherence), sign * point(run, quality)
        ref_adh, lam_eq = _static_adherence_at(lam, base_adh, base_cost, c)
        row = {"run": run, adherence: a, quality: sign * c, "matched_lambda": lam_eq, "gain": a - ref_adh,
               "quality_gain": _static_cost_at(lam, base_adh, base_cost, a) - c}
        if base_cost_b is not None and f"{run}|{quality}" in boot:
            a_b, c_b = reps(run, adherence), sign * reps(run, quality)
            gains = np.array([a_b[i] - _static_adherence_at(lam, base_adh_b[i], base_cost_b[i], c_b[i])[0]
                              for i in range(len(a_b))])
            row["gain_lo"], row["gain_hi"] = stats.interval(gains)
            row["p_gain>0"] = float((gains > 0).mean())
        out.append(row)
    return pd.DataFrame(out), pd.DataFrame({"lambda": lam, adherence: base_adh, quality: sign * base_cost})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark")
    parser.add_argument("--baseline", default="static", help="method whose cfg_coef sweep is the reference curve")
    parser.add_argument("--adherence", default="adh_stem")
    parser.add_argument("--quality", default="fad_vgg")
    parser.add_argument("--filter", default="", help="only show runs whose name contains this text")
    args = parser.parse_args()
    gains, curve = frontier(args.benchmark, args.baseline, args.adherence, args.quality)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print(f"static curve ({args.baseline}):\n{curve.to_string(index=False)}\n")
        if len(gains):
            shown = gains[gains["run"].str.contains(args.filter, regex=False)]
            print(shown.sort_values("gain", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
