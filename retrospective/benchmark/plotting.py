"""Figure 2 / Supplementary figure styles for the retrospective benchmark."""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "BO": "#2166AC",
    "GP-UCB": "#2166AC",
    "GP-UCB, LiON FPs": "#2166AC",
    "GP-UCB, Morgan+Mordred FPs": "#762A83",
    "Random": "gray",
    "LiON": "#B2182B",
    "LiON (greedy)": "#B2182B",
    "RF": "#E08214",
    "RF-UCB": "#E08214",
    "RF (UCB)": "#E08214",
    "RF (greedy)": "#8C510A",
    "XGB-UCB": "#35978F",
    "BO (6 PC)": "#2166AC",
    "BO (20 PC)": "#67A9CF",
    "Tuned": "#C51B7D",
}
MAX_LINE_COLOR = "#005F1B"
# Legend order, bottom curve first; anything not listed is drawn after these.
PLOT_ORDER = ["Random", "RF (greedy)", "RF (UCB)", "RF-UCB", "RF", "LiON (greedy)", "LiON",
              "XGB-UCB", "BO (20 PC)", "BO (6 PC)", "GP-UCB, Morgan+Mordred FPs",
              "GP-UCB, LiON FPs", "GP-UCB", "BO"]


def _arms(summaries):
    return ([a for a in PLOT_ORDER if a in summaries]
            + [a for a in summaries if a not in PLOT_ORDER])


def _color(label, index=0):
    if label in COLORS:
        return COLORS[label]
    for known, color in COLORS.items():
        if label.startswith(known):
            return color
    return plt.get_cmap("tab10")(index % 10)


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.5,
        "xtick.major.width": 2,
        "ytick.major.width": 2,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "legend.framealpha": 1,
        "legend.edgecolor": "lightgray",
    })


def _finish(ax, ylabel, yticks, num_batches, handles, labels, legend_fs=18):
    ax.set_xlabel("Experiment batch", color="black", fontsize=22)
    ax.set_ylabel(ylabel, color="black", fontsize=22)
    ax.set_xticks(list(range(0, num_batches + 1, 2)))
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_xlim(-0.45, num_batches + 0.2)
    ax.tick_params(labelsize=20)
    ax.legend(handles=handles, labels=labels, loc="lower right", fontsize=legend_fs, frameon=True)
    ax.figure.tight_layout()


def plot_mean_sd(summaries: dict, max_value: float, ylabel="FLuc RLU z-score",
                 yticks=(2.5, 3, 3.5, 4), save_path=None):
    """Mean +/- SD across seeds.

    summaries: {"BO": metrics.summarize(...), "Random": ...}
    """
    _style()
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
    ax.axhline(max_value, linestyle="--", color=MAX_LINE_COLOR, linewidth=4)
    handles, labels = [], []
    for i, label in enumerate(_arms(summaries)):
        s = summaries[label]
        x = range(len(s["mean"]))
        line, = ax.plot(x, s["mean"], linewidth=2, color=_color(label, i))
        ax.errorbar(x, s["mean"], yerr=s["std"], fmt="none", linewidth=2, capsize=6,
                    capthick=1.5, color=_color(label, i))
        handles.insert(0, line)
        labels.insert(0, label)
    _finish(ax, ylabel, yticks, len(s["mean"]) - 1, handles, labels)
    if save_path:
        fig.savefig(save_path, format="svg", bbox_inches="tight", dpi=1000)
    return fig, ax


def plot_median_band(summaries: dict, max_value: float, ylabel="FLuc RLU z-score",
                     yticks=(2.5, 3, 3.5, 4), save_path=None, legend_fs=18,
                     top_first=False):
    """Median with a 5th-95th percentile band across seeds (the final figure style).

    The band is the spread of individual campaigns, not a confidence interval of
    the median. `top_first=True` draws the first arm in `summaries` on top.
    """
    _style()
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
    ax.axhline(max_value, linestyle="--", color=MAX_LINE_COLOR, linewidth=4)
    handles, labels = [], []
    arms = _arms(summaries)
    order = list(summaries)[::-1] if top_first else arms
    for i, label in enumerate(order):
        s = summaries[label]
        x = list(range(len(s["median"])))
        line, = ax.plot(x, s["median"], linewidth=2, color=_color(label, i))
        ax.fill_between(x, s["p5"], s["p95"], alpha=0.2, color=_color(label, i), linewidth=0)
        handles.insert(0, line)
        labels.insert(0, label)
    if top_first:  # legend follows `summaries` order, not the drawing order
        pairs = dict(zip(labels, handles))
        labels = list(summaries)
        handles = [pairs[name] for name in labels]
    _finish(ax, ylabel, yticks, len(s["median"]) - 1, handles, labels, legend_fs=legend_fs)
    if save_path:
        fig.savefig(save_path, format="svg", bbox_inches="tight", dpi=1000)
    return fig, ax


def plot_found_fraction(batches_by_arm: dict, num_batches: int = 15, n_seeds: int | None = None,
                        save_path=None):
    """Fraction of seeds that have found all of the top N, against batch number.

    batches_by_arm: {"BO": array of per-seed batch numbers (inf = never), ...}
    """
    _style()
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
    for i, (label, found) in enumerate(reversed(list(batches_by_arm.items()))):
        found = np.asarray(found, dtype=float)
        total = n_seeds or len(found)
        ax.step(range(num_batches + 1), [(found <= b).mean() for b in range(num_batches + 1)],
                where="post", linewidth=2.5, color=_color(label, i),
                label=f"{label}: {int(np.isfinite(found).sum())}/{total}")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=12, frameon=True)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-0.45, num_batches + 0.2)
    ax.set_xticks(range(0, num_batches + 1, 2))
    ax.set_xlabel("Experiment batch", fontsize=20)
    ax.set_ylabel("Fraction of seeds with\nall top 5 LNPs selected", fontsize=18)
    ax.tick_params(labelsize=16)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, format="svg", bbox_inches="tight", dpi=1000)
    return fig, ax
