"""Figures of the development log (docs/exploration/00 - 06), rebuilt from outputs/metrics and outputs/analysis.

    python -I -m eval.plot_figures_log [benchmark]    # default pop909_explore; writes docs/figures/<benchmark>_*.png
"""
import json
import sys

import numpy as np
import pandas as pd

from common.paths import OUTPUTS, ROOT
from eval.plotting import AXIS, CONTEXT, RAMP, colour, figure, label, save

FIGURES = ROOT / "docs" / "figures"
ANALYSIS = OUTPUTS / "analysis"


def load_table(benchmark):
    return pd.read_csv(OUTPUTS / "metrics" / f"{benchmark}.csv").set_index("run")


def sweep(table, method, metric):
    """(lambda values, metric values) of the static sweep `<method>/cfg_coef=<lambda>`."""
    prefix = f"{method}/cfg_coef="
    points = sorted((float(run[len(prefix):]), table.loc[run, metric]) for run in table.index
                    if run.startswith(prefix) and "," not in run)
    if points[0][0] > 1 and "static/cfg_coef=1" in table.index:  # lambda = 1 ignores the unconditional branch
        points.insert(0, (1.0, table.loc["static/cfg_coef=1", metric]))
    return np.array([p[0] for p in points]), np.array([p[1] for p in points])


def fig_static_sweep(benchmark, table):
    """What a constant guidance scale does: eight metrics against lambda, for the two unconditional branches."""
    panels = [("adh_stem", "Melody adherence (stems)"), ("adh_mix", "Chroma similarity (full mix)"),
              ("lag_ms", "Melody timing (ms, negative = early)"), ("adh_f0_lag", "Note accuracy, timing removed"),
              ("fad_vgg", "Fréchet audio distance (lower = better)"), ("pq", "Production quality score"),
              ("clap_text", "Text match (CLAP score)"), ("adh_tol", "Melody adherence, ±128 ms tolerance")]
    fig, axes = figure(ncols=4, nrows=2, width=3.7, height=3.0)
    for ax, (metric, title) in zip(axes.flat, panels):
        for method, role, marker, name in (("static", "static", "o", "static CFG as released"),
                                           ("static+zn", "static_zn", "s", "static CFG, zero null")):
            lam, values = sweep(table, method, metric)
            ax.plot(lam, values, marker=marker, color=colour(role), label=name)
        ax.set_title(title)
        ax.set_xticks([tick for tick in (1, 2, 3, 4, 6, 8, 10) if tick <= ax.get_xlim()[1]])
        ax.set_xlabel("guidance scale λ")
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, FIGURES / f"{benchmark}_static_sweep.png")


def fig_anticipation(benchmark, scales=("1", "1.5", "3", "6")):
    """The generated melody changes note earlier the stronger the guidance (f0 tracks around target changes)."""
    fig, ax = figure(width=6.6, height=4.0)
    for scale, shade in zip(scales, RAMP):
        r = json.load(open(ANALYSIS / f"timing_{benchmark}_static_cfg_coef{scale}_seed0.json"))
        ax.plot(r["ms"], r["new"], color=shade, marker="", label="no guidance (λ = 1)" if scale == "1" else f"λ = {scale}")
    ax.axvline(0, color=AXIS, linewidth=1)
    label(ax, 0, 0.03, "target note change", dx=6, dy=0)
    ax.set_xlabel("time relative to the change in the target melody (ms)")
    ax.set_ylabel("share of frames already on the new note")
    ax.set_title("Guidance makes the next note arrive early")
    ax.set_xlim(-400, 400)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", title="static CFG")
    save(fig, FIGURES / f"{benchmark}_anticipation.png")


def fig_evidence(benchmark):
    """Where the evidence s_t = KL(p_c || p_u) sits: position in the clip, and around melody changes."""
    teacher = json.load(open(ANALYSIS / "teacher_forced.json"))
    fig, (left, right) = figure(ncols=2, width=5.0, height=3.6)
    seconds = np.arange(10) + 0.5
    left.plot(seconds, teacher["s_k0_by_second"], marker="o", color=colour("static"))
    left.set_title("Evidence fades along the clip")
    left.set_xlabel("position in the clip (s)")
    left.set_ylabel("mean evidence of codebook 0 (nats)")
    left.set_ylim(0, None)
    ms = 20 * (np.arange(51) - 25)
    for scale, shade in (("1", RAMP[0]), ("3", RAMP[2])):
        r = json.load(open(ANALYSIS / f"onsets_{benchmark}_static_cfg_coef{scale}_seed0.json"))
        right.plot(ms, r["k0"]["event_triggered_average"], marker="", color=shade,
                   label="no guidance (λ = 1)" if scale == "1" else f"λ = {scale}")
    right.axvline(0, color=AXIS, linewidth=1)
    right.set_title("Evidence around a change of the target note")
    right.set_xlabel("time relative to the target change (ms)")
    right.set_ylabel("mean evidence of codebook 0 (nats)")
    right.set_ylim(0, None)
    right.legend(loc="upper right", title="generated with")
    fig.tight_layout()
    save(fig, FIGURES / f"{benchmark}_evidence.png")


def fig_pareto(benchmark, table, groups, name, quality="fad_vgg", adherence="adh_stem", title=None, note=None):
    """Adherence against audio quality. `groups`: list of (legend label, colour role, marker, [runs], connect?)."""
    fig, ax = figure(width=6.8, height=4.6)
    for text, role, marker, runs, connect in groups:
        runs = [r for r in runs if r in table.index]
        x, y = table.loc[runs, quality].to_numpy(), table.loc[runs, adherence].to_numpy()
        ax.plot(x, y, marker=marker, color=colour(role), linestyle="-" if connect else "", label=text,
                linewidth=1.5 if role in ("context",) else 2.0)
    ax.set_xlabel("Fréchet audio distance to real music (lower = better)" if quality == "fad_vgg" else quality)
    ax.set_ylabel({"adh_stem": "melody adherence, frame-exact", "adh_tol": "melody adherence, ±128 ms tolerance",
                   "adh_f0_lag": "note accuracy after removing the time shift"}.get(adherence, adherence))
    ax.set_title(title or "Melody adherence against audio quality")
    if note:
        for run, text in note.items():
            if run in table.index:
                label(ax, table.loc[run, quality], table.loc[run, adherence], text)
    ax.legend(loc="best")
    save(fig, FIGURES / f"{benchmark}_{name}.png")


FROZEN_SCALES = (1, 1.5, 2, 3, 6)  # the static grid of the full-scale run (docs/exploration/06_freeze.md)
CLIPPED = ("clipped+zn/cfg_coef=3,clip=0.25", "clipped+zn/cfg_coef=3,clip=0", "clipped+zn/cfg_coef=6,clip=0")
STATIC_DELAY = ("static+zn/cfg_coef=1.5,melody_delay=0.128", "static+zn/cfg_coef=3,melody_delay=0.128")
CLIPPED_DELAY = ("clipped+zn/cfg_coef=3,clip=0.25,melody_delay=0.128", "clipped+zn/cfg_coef=3,clip=0,melody_delay=0.064")
PROPOSAL = ("adaptive/lambda_max=3,tau=0.07_0.042_0.026_0.021", "adaptive+zn/lambda_max=3,tau=0.044_0.03_0.02_0.016")
REVERSED = ("capped+zn/lambda_max=3,tau=0.1_0.062_0.036_0.027",)  # the proposal's rule with the direction reversed


def fig_frontier(benchmark, table, direction=True, combined=True):
    """Adherence against FAD: the static curves and (a) the two evidence-driven scales per step, (b) clipping and
    the delay on both adherence measures."""
    present = lambda runs: [r for r in runs if r in table.index]
    unguided = "static/cfg_coef=1" if "static/cfg_coef=1" in table.index else "static+zn/cfg_coef=1"
    # lambda = 1 ignores the unconditional branch, so the unguided run starts the curve of either null
    lam = lambda method: [unguided] + present([f"{method}/cfg_coef={v:g}" for v in FROZEN_SCALES[1:]])
    xy = lambda runs, adherence="adh_stem": (table.loc[runs, "fad_vgg"].to_numpy(), table.loc[runs, adherence].to_numpy())
    fad = "Fréchet audio distance to real music (lower = better)"

    def name(run):
        hp = dict(item.split("=") for item in run.split("/")[1].split(","))
        return "λ = " + hp.get("cfg_coef", hp.get("lambda_max", "")) + (", clip " + hp["clip"] if "clip" in hp else "")

    def annotate(ax, runs, adherence="adh_stem", **offset):
        for run in present(runs):
            label(ax, table.loc[run, "fad_vgg"], table.loc[run, adherence], name(run), **offset)

    # (a) one statistic, two directions: the scale grows with the evidence (the proposal) or shrinks with it
    if direction:
        fig, ax = figure(width=6.0, height=4.4)
        ax.plot(*xy(lam("static")), marker="o", color=CONTEXT, linewidth=1.5, label="static CFG as released")
        ax.plot(*xy(lam("static+zn")), marker="s", color=colour("static_zn"), label="static CFG, zero null")
        ax.plot(*xy(present(PROPOSAL)), marker="D", linestyle="", color=colour("proposed"),
                label="scale grows with the evidence\n(the proposal), λ_max = 3")
        ax.plot(*xy(present(REVERSED)), marker="D", linestyle="", color=colour("final"),
                label="scale shrinks with the evidence\n(the rule reversed), λ_max = 3")
        annotate(ax, [unguided, "static/cfg_coef=3", "static/cfg_coef=6", "static+zn/cfg_coef=3"])
        ax.set_xlabel(fad)
        ax.set_ylabel("melody adherence (stems)")
        ax.set_title("The scale has to shrink, not grow, with the evidence")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        save(fig, FIGURES / f"{benchmark}_frontier_direction.png")

    # (b) clipping the evidence and delaying the melody, on both adherence measures
    if not combined:
        return
    fig, axes = figure(ncols=2, width=5.6, height=4.4)
    panels = (("adh_stem", "Melody adherence (stems)"), ("adh_mix", "Chroma similarity (full mix)"))
    for ax, (adherence, title) in zip(axes, panels):
        ax.plot(*xy(lam("static"), adherence), marker="o", color=CONTEXT, linewidth=1.5, label="static CFG as released")
        ax.plot(*xy(lam("static+zn"), adherence), marker="s", color=colour("static_zn"), label="static CFG, zero null")
        ax.plot(*xy(present(STATIC_DELAY), adherence), marker="^", markersize=10, linestyle="", color=colour("static_zn"),
                label="static CFG, zero null + melody delay")
        ax.plot(*xy(present(CLIPPED), adherence), marker="s", linestyle="", color=colour("final"),
                label="clipped CFG, zero null")
        ax.plot(*xy(present(CLIPPED_DELAY), adherence), marker="^", markersize=10, linestyle="", color=colour("final"),
                label="clipped CFG, zero null + melody delay")
        annotate(ax, ["static/cfg_coef=3", "static+zn/cfg_coef=3"], adherence)
        if adherence == "adh_stem":
            annotate(ax, [unguided], adherence)
            annotate(ax, CLIPPED, adherence, dx=-8, dy=-4, ha="right")  # left of the marks, clear of the static curves
        else:  # here the static curves leave the unguided point upwards, and the clipped marks nearly coincide
            annotate(ax, [unguided], adherence, dx=0, dy=-15, ha="center")
        annotate(ax, CLIPPED_DELAY, adherence, dx=-8, dy=-4, ha="right")
        annotate(ax, STATIC_DELAY, adherence, dx=8, dy=-4)
        left, right = ax.get_xlim()
        ax.set_xlim(left - 0.3 * (right - left), right)  # room for the labels left of the clipped marks
        ax.set_xlabel(fad)
        ax.set_title(title)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, FIGURES / f"{benchmark}_frontier_final.png")


def fig_timing_fixed(benchmark, runs):
    """Note-change timing of the fixes against static guidance. `runs`: list of (legend label, colour role, run)."""
    fig, ax = figure(width=6.6, height=4.0)
    for text, role, run in runs:
        path = ANALYSIS / ("timing_" + f"{benchmark}_{run}_seed0".replace("/", "_").replace("=", "") + ".json")
        if path.exists():
            r = json.load(open(path))
            ax.plot(r["ms"], r["new"], marker="", color=colour(role), label=text)
    ax.axvline(0, color=AXIS, linewidth=1)
    label(ax, 0, 0.03, "target note change", dx=6, dy=0)
    ax.set_xlabel("time relative to the change in the target melody (ms)")
    ax.set_ylabel("share of frames already on the new note")
    ax.set_title("Clipped guidance removes most of the early shift")
    ax.set_xlim(-400, 400)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    save(fig, FIGURES / f"{benchmark}_timing_fixed.png")


def main():
    benchmark = sys.argv[1] if len(sys.argv) > 1 else "pop909_explore"
    table = load_table(benchmark)
    notes = benchmark.startswith("pop909")  # the timing figures need the note-level ground truth of the MIDI melodies
    test_set = benchmark.endswith("_final")  # Fréchet distances of the 50 development clips are too noisy for (b)
    fig_frontier(benchmark, table, direction=notes, combined=test_set)
    if not notes:
        return
    fig_static_sweep(benchmark, table)
    if (ANALYSIS / f"timing_{benchmark}_static_cfg_coef1_seed0.json").exists():
        fig_anticipation(benchmark)
    fig_timing_fixed(benchmark, [("no guidance (λ = 1)", "context", "static/cfg_coef=1"),
                                 ("static CFG, λ = 3", "static_zn", "static+zn/cfg_coef=3"),
                                 ("clipped CFG, λ = 3, clip 0", "final", "clipped+zn/cfg_coef=3,clip=0")])
    if (ANALYSIS / f"onsets_{benchmark}_static_cfg_coef1_seed0.json").exists():
        fig_evidence(benchmark)


if __name__ == "__main__":
    main()
