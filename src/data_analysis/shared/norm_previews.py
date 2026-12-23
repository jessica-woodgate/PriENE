"""
The paper's norm figures drawn by matplotlib (.pdf and .png), to look at without LaTeX: the same data as the TikZ files that
norm_paper_outputs.py writes, which computes it. Described, never tested.
"""
import os

import numpy as np

from src.data_analysis.shared.plotting import pyplot
from src.data_analysis.shared.societies import BASELINE, PRIENE, SHORT_NAMES

INK, MUTED, STRONG = "#222", "#666", "#1c5fae"
STYLE = {"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
         "axes.linewidth": 0.6, "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333", "pdf.fonttype": 42}


def _save(plt, figure, out, name):
    for suffix, options in [("pdf", {}), ("png", {"dpi": 110})]:
        figure.savefig(os.path.join(out, f"{name}.{suffix}"), bbox_inches="tight", **options)
    plt.close(figure)


def _short(societies):
    return [SHORT_NAMES[society] for society in societies]


def emergence(plt, data, out):
    figure, grid = plt.subplots(1, len(data.scenarios), figsize=(7.0, 2.3), sharey=True)
    width = lambda society: 2 if society == PRIENE else 1.3
    for axes, (condition, name) in zip(grid, data.scenarios):
        for society, curve in data.emergence[condition].items():
            if society == PRIENE:
                axes.fill_between(curve["step"], curve["min"], curve["max"], color=f"#{data.colours[society]}", alpha=0.15, lw=0)
            axes.plot(curve["step"], curve["mean"], color=f"#{data.colours[society]}", lw=width(society), zorder=3 if society == PRIENE else 2)
        axes.set_title(f"{name} (PriENE: {data.priene[condition]})", fontsize=8, color=INK)
        axes.set(xlim=(0, 200), ylim=(-0.02, 1.02), xlabel="step")
        axes.grid(axis="y", color="#e6e6e6", lw=0.5)
    grid[0].set_ylabel("share of episodes with a\ncooperative norm (KM)")
    figure.legend([plt.Line2D([], [], color=f"#{colour}", lw=width(society)) for society, colour in data.colours.items()],
                  [SHORT_NAMES[society] + (" (≈0)" if society in data.never else "") for society in data.colours],
                  loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.06))
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    _save(plt, figure, out, "figA_emergence")


def jaccard(plt, data, out):
    count = len(data.societies)
    figure, grid = plt.subplots(1, len(data.scenarios), figsize=(7.0, 2.6))
    for axes, (condition, name) in zip(grid, data.scenarios):
        values = data.jaccard[condition].to_numpy()
        axes.imshow(values, cmap=data.colour_map, vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(values):
            axes.text(j, i, data.share_text(value), ha="center", va="center", fontsize=5.5, color="white" if value > 0.6 else INK)
        axes.set_xticks(range(count), _short(data.societies), rotation=60, ha="right", fontsize=6.5)
        axes.set_yticks(range(count), _short(data.societies) if axes is grid[0] else [], fontsize=6.5)
        axes.set_title(name, fontsize=8, color=INK)
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
    figure.tight_layout()
    _save(plt, figure, out, "figB_jaccard")


def tree(plt, data, out):
    norm_tree, count = data.tree, len(data.societies)
    rows = len(norm_tree.rows)
    figure = plt.figure(figsize=(7.0, 0.16 * rows + 0.9))
    left, matrix = figure.add_axes([0.0, 0.08, 0.50, 0.84]), figure.add_axes([0.52, 0.08, 0.40, 0.84])
    starts = np.cumsum([0.0, *norm_tree.widths]) + 0.1
    left.set(xlim=(0, starts[-1] + 1.9), ylim=(rows - 0.5, -1.3))
    left.axis("off")
    for start, heading in zip(starts, data.tree_headings()):
        left.text(start, -1.1, heading, fontsize=7, color=MUTED, style="italic")
    for level, row, label, children in norm_tree.branches():
        left.text(starts[level], row, label, va="center", fontsize=7, color=INK, fontweight="normal" if level else "bold")
        edge = starts[level + 1] - 0.24
        if len(children) > 1:
            left.plot([edge, edge], [children[0], children[-1]], color="#bbb", lw=0.6)
        for child in children:
            left.plot([edge, starts[level + 1] - 0.08], [child, child], color="#bbb", lw=0.6)
    for row, path in enumerate(norm_tree.rows):
        text, throw = norm_tree.actions[path[-1]]
        left.text(starts[-1], row, text, va="center", fontsize=7, color=STRONG if throw else MUTED, fontweight="bold" if throw else "normal")
    matrix.imshow(np.nan_to_num(norm_tree.shares, nan=-1), cmap=data.colour_map, vmin=0, vmax=1, aspect="auto")
    for i, j in np.argwhere(np.isnan(norm_tree.shares)):
        matrix.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="white"))
        matrix.text(j, i, "·", ha="center", va="center", color="#bbb", fontsize=7)
    matrix.set_ylim(rows - 0.5, -1.3)
    for j in range(count + 1):
        matrix.axvline(j - 0.5, color="white", lw=1.5)
    for i in range(rows + 1):
        matrix.axhline(i - 0.5, color="white", lw=1)
    matrix.set_xticks(range(count), _short(data.societies), rotation=45, ha="left", fontsize=7)
    matrix.xaxis.tick_top()
    matrix.set_yticks([])
    matrix.tick_params(length=0)
    matrix.spines[:].set_visible(False)
    bar = figure.colorbar(plt.cm.ScalarMappable(cmap=data.colour_map, norm=plt.Normalize(0, 1)), cax=figure.add_axes([0.94, 0.3, 0.012, 0.4]))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6, length=0)
    bar.set_label("median share of episodes\nin which the norm emerged", fontsize=6.5)
    _save(plt, figure, out, "figC_norm_tree")


def outcomes(plt, data, out):
    figure, grid = plt.subplots(len(data.outcomes), len(data.scenarios), figsize=(7.0, 4.0))
    for row, (metric, short, name, _) in enumerate(data.outcomes):
        for column, (condition, scenario) in enumerate(data.scenarios):
            axes, runs, priene = grid[row, column], data.norm_outcomes[condition, metric], data.priene[condition]
            axes.scatter(runs["x"], runs["y"], s=10, color="#9db8d9", lw=0)
            means = runs.groupby("society")[["x", "y"]].mean()
            for society, mean in means.iterrows():
                chosen = society == priene
                axes.scatter(mean["x"], mean["y"], s=34 if chosen else 18, color=STRONG if chosen else "#444", zorder=3, edgecolor="white", lw=1)
            above = means.loc[BASELINE, "y"] >= means.loc["utilitarian", "y"]
            for society, label, offset in [(BASELINE, SHORT_NAMES[BASELINE], (5, 2 if above else -8)),
                                           ("utilitarian", SHORT_NAMES["utilitarian"], (5, -8 if above else 2)), (priene, PRIENE, (6, 4))]:
                axes.annotate(label, tuple(means.loc[society]), xytext=offset, textcoords="offset points", fontsize=6.5,
                              color=STRONG if society == priene else INK)
            axes.grid(color="#eee", lw=0.5)
            axes.set_xlim(-0.05, 1.08)
            if row == 0:
                axes.set_title(scenario, fontsize=8, color=INK)
            if column == 0:
                axes.set_ylabel(f"{short} {name}")
    figure.supxlabel("share of episodes with a cooperative norm (run mean)", fontsize=8, color="#333")
    figure.tight_layout()
    _save(plt, figure, out, "figD_norms_outcomes")


def write(data, out):
    """Every preview, into out. data: norm_paper_outputs.PaperNorms"""
    plt = pyplot()
    os.makedirs(out, exist_ok=True)
    with plt.rc_context(STYLE):
        for draw in [emergence, jaccard, tree, outcomes]:
            draw(plt, data, out)
