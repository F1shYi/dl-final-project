"""Shared figure style: quiet chrome, fixed colour per method, selective direct labels.

Colours are assigned to entities, never to plot order, so a method keeps its colour in every figure. The hues
come from a categorical palette validated for colour-vision deficiency; at most three of them share a figure
(the combinations used were checked for the case where any two marks can sit side by side), and anything that
is only context is drawn in neutral grey. Ordered series (increasing guidance scale) use one blue ramp.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK_SECONDARY, GRID, AXIS, CONTEXT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
SERIES = {"static": "#257de0",  # blue: static CFG as released (MusicGen's own unconditional branch)
          "static_zn": "#00b894",  # aqua: static CFG with the zero null
          "proposed": "#f47230",  # orange: the proposal (evidence-gated scale)
          "final": "#6a4ce2"}  # violet: the final method (never shown next to blue; static is then grey context)
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # one hue, light -> dark, for ordered values


def colour(role):
    return SERIES.get(role, CONTEXT)


def figure(ncols=1, nrows=1, width=6.4, height=4.4, **kwargs):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2.0, "lines.markersize": 8, "lines.markeredgecolor": "white", "lines.markeredgewidth": 2.0,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 9, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 160, "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows), **kwargs)
    return fig, axes


def label(ax, x, y, text, dx=6, dy=6, **kwargs):
    """A direct label next to a mark, in text ink (never in the series colour)."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK_SECONDARY, fontsize=8.5, **kwargs)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
