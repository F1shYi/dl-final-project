"""Figures of the write-up, rebuilt from outputs/metrics and outputs/analysis.

    python -I -m eval.plot_figures            # writes docs/figures/*.png

Colour follows the kind of rule in every figure: a constant scale is blue (grey where it is only the reference
curve), amplifying rules orange, rules that lower the whole scale aqua, rules that lower only the promotion
violet, per-candidate rules yellow; controls are grey crosses. Marker shapes repeat the distinction.
"""
import json
import re

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common.paths import OUTPUTS, ROOT
from eval.plotting import CONTEXT, INK, INK_SECONDARY, colour, figure, label, save

FIGURES = ROOT / "docs" / "figures"
ANALYSIS = OUTPUTS / "analysis"
SCALES = ("1", "1.5", "2", "3", "6")
FAMILY = {  # kind of rule: (colour, marker, legend)
    "amplify": ("#f47230", "^", "scale up where the signal is high"),
    "suppress": ("#00b894", "v", "whole scale down where the signal is high"),
    "promotion": ("#6a4ce2", "o", "only the promotion down"),
    "candidate": ("#f2a600", "s", "one scale per candidate token"),
    "control": (CONTEXT, "X", "placement controls (shuffled, random)"),
    "suppress by evidence": ("#00b894", "<", "the proposal reversed: whole scale down with the step evidence"),
    "promotion by evidence": ("#6a4ce2", "<", "only the promotion down with the step evidence"),
    "separate": (CONTEXT, "D", "separate constant scales (text 3, melody 2)"),
    "separate hold": ("#6a4ce2", "D", "separate scales (text 3, melody 2) + promotion hold"),
}
Q75, Q90, Q95 = "0.07_0.042_0.026_0.021", "0.19_0.1_0.05_0.036", "0.32_0.17_0.078_0.051"
ENTROPY = "hi=3.49_4.29_4.58_4.84,{},lo=1.78_2.85_3.3_3.55,signal=entropy"
DEVELOPMENT = {  # the rules of docs/exploration/09_local_scale.md on the joint scale
    "amplify": [f"adaptive/lambda_max=3,tau={Q75}", f"adaptive/lambda_max=3,tau={Q95}", f"adaptive/lambda_max=6,tau={Q75}",
                "local/" + ENTROPY.format("lam_hi=3,lam_lo=1"), f"gated/cfg_coef=3,keep=high,threshold={Q90}",
                "scheduled/schedule=window@lo=3+hi=1+pre=0.3+post=0"],
    "suppress": [f"capped/lambda_max=3,tau={Q75}", f"capped/lambda_max=3,tau={Q90}", f"capped/lambda_max=3,tau={Q95}",
                 "local/" + ENTROPY.format("lam_hi=1,lam_lo=3"), "scheduled/schedule=window@lo=1+hi=3+pre=0.3+post=0",
                 "scheduled/schedule=window@lo=1+hi=3+pre=0.2+post=0", "static/cfg_coef=1_1.5_2_3"],
    "promotion": [f"splitlocal/hi={Q75},lam_down=3,lam_hi=1,lam_lo=3,lo=0", "clipped/cfg_coef=3,clip=0"]
                 + [f"splitscheduled/lam_down=3,schedule=window@lo={lo}+hi=3+pre={pre}+post=0"
                    for lo, pre in (("1", "0.3"), ("0.5", "0.3"), ("0", "0.3"), ("0", "0.25"), ("0", "0.2"), ("0", "0.4"))]
                 + [f"splitscheduled/lam_down=3,schedule=cwindow@lo=0+hi=3+pre={pre}+post=0" for pre in ("0.2", "0.3")],
    "candidate": ["clipped/cfg_coef=4,clip=0.05", "clipped/cfg_coef=6,clip=0.1", "clipped/cfg_coef=3,clip=0.1",
                  "split/lam_down=6,lam_up=0.75"],
    "control": [f"scheduled/schedule=shuffle@capped@lambda_max=3+tau={Q90}", "scheduled/schedule=random@lo=1+hi=3+pre=0.3+post=0",
                "splitscheduled/lam_down=3,schedule=random@lo=1+hi=3+pre=0.3+post=0"],
}
HELD_OUT = {  # the rules taken to the held-out sets
    "amplify": [f"adaptive/lambda_max=3,tau={Q75}"],
    "suppress by evidence": [f"capped/lambda_max=3,tau={Q90}"],
    "suppress": ["scheduled/schedule=cwindow@lo=1+hi=3+pre=0.3+post=0", "scheduled/schedule=cwindow@lo=1+hi=3+pre=0.2+post=0"],
    "promotion by evidence": [f"splitlocal/hi={Q75},lam_down=3,lam_hi=1,lam_lo=3,lo=0"],
    "promotion": [f"splitscheduled/lam_down=3,schedule=cwindow@lo=0+hi=3+pre={pre}+post=0" for pre in ("0.15", "0.2", "0.25")]
                 + ["hold/cfg_coef=3,hold=0.2,lam_hold=-1,share=0", "hold/cfg_coef=3,hold=0.2,lam_hold=0,share=0.5",
                    "hold/cfg_coef=3,hold=0.2,lam_hold=-1,share=0.5", "hold/cfg_coef=3,hold=0.3,lam_hold=-1,share=0.5"],
    "candidate": ["clipped/cfg_coef=6,clip=0.1"],
    "control": ["scheduled/schedule=random@lo=1+hi=3+pre=0.3+post=0", "scheduled/schedule=random@lo=1+hi=3+pre=0.2+post=0",
                "splitscheduled/lam_down=3,schedule=random@lo=0+hi=3+pre=0.25+post=0",
                "splitscheduled/lam_down=3,schedule=random@lo=0+hi=3+pre=0.2+post=0"],
}
NAMES = {f"adaptive/lambda_max=3,tau={Q75}": ("the proposal", 7, -12),  # run: (direct label, offset in points)
         f"capped/lambda_max=3,tau={Q90}": ("proposal reversed", 8, -4), "clipped/cfg_coef=6,clip=0.1": ("clipped CFG", 8, -3)}
NAMES_DEVELOPMENT = dict(NAMES, **{"splitscheduled/lam_down=3,schedule=window@lo=0+hi=3+pre=0.25+post=0": ("promotion hold", 8, -3)})
HOLD = "hold/cfg_coef=3,hold=0.2,lam_hold=0,share=0.5"  # the rule with its defaults
LEGEND_HELD_OUT = {"amplify": "the proposal: scale up with the step evidence", "suppress": "whole scale 1 before a change of the melody",
                   "promotion": "only the promotion held before a change of the melody",
                   "candidate": "clipped CFG: one scale per candidate",
                   "control": "the same windows at random times"}


def load_table(benchmark):
    return pd.read_csv(OUTPUTS / "metrics" / f"{benchmark}.csv").set_index("run")


def static_curve(table, metric):
    runs = [f"static/cfg_coef={lam}" for lam in SCALES if f"static/cfg_coef={lam}" in table.index]
    return [float(run.split("=")[1]) for run in runs], table.loc[runs, metric].to_numpy(), runs


def fig_static_tradeoff(benchmark="pop909_final"):
    """What one constant scale buys and costs: six measures against lambda."""
    table = load_table(benchmark)
    panels = [(None, "Melody adherence"), ("adh_f0_lag", "Note accuracy"), ("clap_text", "Text match (CLAP)"),
              ("pq", "Production quality (AudioBox)"), ("se", "Song aesthetics (SongEval)"),
              ("fad_vgg", "Fréchet audio distance (lower = better)")]
    fig, axes = figure(ncols=3, nrows=2, width=3.9, height=3.0)
    for ax, (metric, title) in zip(axes.flat, panels):
        if metric is None:  # three readings of the adherence: same entity, told apart by line style and label
            for m, style, text, dy in (("adh_stem", "-", "frame-exact", 7), ("adh_stem_c", "--", "offset removed", -15),
                                       ("adh_stem_in", ":", "pitch only", -15)):
                lam, values, _ = static_curve(table, m)
                ax.plot(lam, values, marker="o", linestyle=style, color=colour("static") if m != "adh_stem_in" else CONTEXT)
                label(ax, lam[-1], values[-1], text, dx=-4, dy=dy, ha="right")
        else:
            lam, values, _ = static_curve(table, metric)
            ax.plot(lam, values, marker="o", color=colour("static"))
        ax.set_title(title)
        ax.set_xticks([1, 2, 3, 6])
        ax.set_xlabel("guidance scale λ")
    fig.tight_layout()
    save(fig, FIGURES / "static_tradeoff.png")


def fig_separate_scales(benchmark="pop909_explore"):
    """Separate text and melody scales: three measures over the grid; the outlined cells are the joint scale."""
    table = load_table(benchmark)
    grid = table[table.index.str.match(r"^dual/lam_melody=[0-9.]+,lam_text=[0-9.]+$")].copy()
    grid["melody"] = grid.index.str.extract(r"lam_melody=([0-9.]+)")[0].astype(float).to_numpy()
    grid["text"] = grid.index.str.extract(r"lam_text=([0-9.]+)")[0].astype(float).to_numpy()
    blues = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#1b64be"])
    panels = [("clap_text", "Text match", "{:.2f}"), ("adh_mix_c", "Full-mix melody similarity (offset removed)", "{:.2f}"),
              ("fad_vgg", "Fréchet audio distance (lower = better)", "{:.1f}")]
    fig, axes = figure(ncols=3, width=4.3, height=3.3)
    for ax, (metric, title, fmt) in zip(axes, panels):
        values = grid.pivot(index="text", columns="melody", values=metric)
        ax.imshow(values.to_numpy(), cmap=blues, aspect="auto", origin="lower")
        for i, text_scale in enumerate(values.index):
            for j, melody_scale in enumerate(values.columns):
                v = values.iloc[i, j]
                dark = v > values.to_numpy().min() + 0.6 * np.ptp(values.to_numpy())
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9, color="white" if dark else INK)
                if text_scale == melody_scale:  # equal scales: Eq. (1)
                    ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                                                           edgecolor=INK, linewidth=1.5))
        ax.set_xticks(range(len(values.columns)), [f"{v:g}" for v in values.columns])
        ax.set_yticks(range(len(values.index)), [f"{v:g}" for v in values.index])
        ax.set_xlabel("melody scale")
        ax.set_ylabel("text scale")
        ax.set_title(title)
        ax.grid(False)
    fig.tight_layout()
    save(fig, FIGURES / "separate_scales.png")


def fig_alignment():
    """Likelihood of real music against a shift of its melody: the trained alignment, and what guidance prefers."""
    r = json.load(open(ANALYSIS / "alignment.json"))
    shift = np.array(r["shift_ms"])
    fig, axes = figure(ncols=2, width=4.4, height=3.2)
    for ax, key, title in ((axes[0], "nll_conditional", "Conditional model"),
                           (axes[1], "nll_guided", f"Guided distribution, λ = {r['lam']:g}")):
        nll = np.array(r[key])[:, 0]  # first codebook
        ax.plot(shift, nll, marker="o", color=colour("static"))
        best = int(nll.argmin())
        label(ax, shift[best], nll[best], f"best: audio {shift[best]:+d} ms ahead", dx=0, dy=16, ha="center")
        ax.axvline(0, color=CONTEXT, linewidth=1)
        ax.set_xlabel("audio ahead of its melody (ms)")
        ax.set_ylabel("NLL of real tokens (nats)")
        ax.set_title(title)
    fig.tight_layout()
    save(fig, FIGURES / "alignment.png")


def _families(ax, table, groups, x, y, names, legend=None, ring=None):
    """One mark per rule, by kind; `names` gives direct labels, `legend` other legend texts, `ring` a run to circle."""
    for kind, runs in groups.items():
        shade, marker, text = FAMILY[kind]
        runs = [r for r in runs if r in table.index]
        if runs:
            ax.plot(table.loc[runs, x], table.loc[runs, y], marker=marker, linestyle="", color=shade,
                    label=(legend or {}).get(kind, text), markersize=9 if kind != "control" else 7, markeredgewidth=1.0)
        for run in runs:
            if run in names:
                text, dx, dy = names[run]
                label(ax, table.loc[run, x], table.loc[run, y], text, dx=dx, dy=dy)
    if ring in table.index:
        ax.plot([table.loc[ring, x]], [table.loc[ring, y]], marker="o", linestyle="", markersize=15, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.2, label="promotion hold with its defaults")


def _static(ax, table, x, y, every=True):
    lam, xs, runs = static_curve(table, x)
    ys = table.loc[runs, y].to_numpy()
    ax.plot(xs, ys, marker="o", color=CONTEXT, linewidth=1.5, label="constant scale λ", zorder=1)
    for scale, a, b in zip(lam, xs, ys):
        if every or scale in (1, 3):
            label(ax, a, b, f"λ = {scale:g}", dx=-6, dy=6, ha="right")


def fig_local_map(benchmark="pop909_explore"):
    """Every local rule in the plane of the two adherence readings, and what it keeps of the note accuracy."""
    table = load_table(benchmark)
    fig, axes = figure(ncols=2, width=5.4, height=4.4)
    panels = (("adh_stem_c", "melody adherence, offset removed", "Time alignment against adherence up to a shift"),
              ("adh_f0_lag", "note accuracy", "Time alignment against note accuracy"))
    for ax, (y, ylabel, title) in zip(axes, panels):
        _static(ax, table, "adh_stem", y)
        _families(ax, table, DEVELOPMENT, "adh_stem", y, NAMES_DEVELOPMENT)
        ax.set_xlabel("melody adherence, frame-exact")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, FIGURES / "local_scale_map.png")


def fig_held_out(benchmarks=(("pop909_final", "POP909, 859 melodies"), ("sdd_final", "real audio, 656 melodies"))):
    """Held-out check: the two readings of adherence against each other, and each against the Fréchet audio
    distance, for the constant scales and the rules taken to the held-out sets."""
    fig, grid = figure(ncols=3, nrows=len(benchmarks), width=4.5, height=3.9)
    panels = (("adh_stem", "adh_stem_c", "melody adherence, frame-exact", "melody adherence, offset removed"),
              ("fad_vgg", "adh_stem", "Fréchet audio distance (lower = better)", "melody adherence, frame-exact"),
              ("fad_vgg", "adh_stem_c", "Fréchet audio distance (lower = better)", "melody adherence, offset removed"))
    for axes, (benchmark, title) in zip(grid, benchmarks):
        table = load_table(benchmark)
        for ax, (x, y, xlabel, ylabel) in zip(axes, panels):
            _static(ax, table, x, y)
            _families(ax, table, HELD_OUT, x, y, {}, LEGEND_HELD_OUT, ring=HOLD)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
        axes[0].set_title(title)
    handles, names = grid[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout()
    save(fig, FIGURES / "held_out.png")


def main():
    fig_static_tradeoff()
    fig_separate_scales()
    if (ANALYSIS / "alignment.json").exists():
        fig_alignment()
    fig_local_map()
    fig_held_out()


if __name__ == "__main__":
    main()
