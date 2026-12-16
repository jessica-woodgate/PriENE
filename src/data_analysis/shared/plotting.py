"""
The figures: the societies' colours, the box and line panels, and a condition's figures with its A3 sheet. A society has the same colour and
line style in every figure. The environment (src/data_analysis/environments/) gives the variables and their labels.
"""
import os
import textwrap

import numpy as np
import pandas as pd

from src.data_analysis.environments import LOWER_IS_BETTER
from src.data_analysis.shared.selection import as_tuple
from src.data_analysis.shared.societies import SOCIETY_ORDER, ordered_societies
from src.data_analysis.shared.statistics import ALPHA, best_and_ties, run_level_contrasts
from src.data_analysis.shared.step_metrics import M5, M6, step_variables

#four hues (blue, yellow, red, aqua: distinct in every pair for colour-blind readers too), solid for the societies that aren't aggregations
#and dashed for the aggregations
HUES = ["#257de0", "#f2a600", "#ec4647", "#00b894"]
#the outline and name of the aggregation chosen as PriENE
PRIENE_EDGE = "#6a4ce2"
#the best society's column: grey, since the boxes have the societies' colours
BEST_SHADE = "#ededed"
STATISTIC_LABELS = {"M1_inequality": "M1 inequality (Gini)", "M2_minimum": "M2 minimum", "M3_maximum": "M3 maximum", "M4_total": "M4 total"}
BOX_CAPTION = "Box: all episodes pooled over seeds. Dots: the mean of each training run, used for the significance tests."
MARK_CAPTION = (f"★, shaded: the best mean of run means. *: significantly different from the best (run means, Holm-corrected p < {ALPHA} over all pairs of "
                "societies). No mark: no significant difference found, which doesn't show they are equal.")
#A3, landscape (inches)
SHEET_SIZE = (16.5, 11.7)


# ── shared pieces ───────────────────────────────────────────────

def pyplot():
    """matplotlib's pyplot, drawing to files only (no display needed); imported when a plot is made, so the tables don't need it"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def value_label(value):
    """A number short enough to print over a box"""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}"


def society_styles(societies):
    """{society: (hue, line style)}: four hues, solid for the societies that aren't aggregations, dashed for the aggregations"""
    principles = [s for s in societies if s in SOCIETY_ORDER[:4]]
    others = [s for s in societies if s not in principles]
    return {**{s: (HUES[i % 4], "-") for i, s in enumerate(principles)}, **{s: (HUES[i % 4], "--") for i, s in enumerate(others)}}


def metric_title(metric):
    """A metric's title in figures and tables (M1-M4: <statistic>_<variable>)"""
    if metric == M5:
        return "M5"
    if metric == M6:
        return "M6 share of episodes all agents survive"
    statistic = next(s for s in STATISTIC_LABELS if metric.startswith(s))
    return f"{STATISTIC_LABELS[statistic]}: {metric[len(statistic) + 1:].replace('_', ' ')}"


def direction(metric):
    return "lower is better" if metric in LOWER_IS_BETTER else "higher is better"


def tidy(axes, size, grid_axis="y"):
    axes.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    axes.tick_params(labelsize=size)


def _darker(colour, by=0.45):
    """A darker shade of a hex colour"""
    return "#" + "".join(f"{round(int(colour[i:i + 2], 16) * (1 - by)):02x}" for i in (1, 3, 5))


def _society_ticks(axes, societies, priene):
    """The societies' names under their columns, PriENE's in bold and its colour"""
    axes.set_xticks(range(1, len(societies) + 1), [s + ("\n(PriENE)" if s in priene else "") for s in societies], rotation=30, ha="right")
    for society, tick in zip(societies, axes.get_xticklabels()):
        if society in priene:
            tick.set_fontweight("bold")
            tick.set_color(PRIENE_EDGE)


# ── panels ──────────────────────────────────────────────────────

def box_panel(axes, data, means, priene=None, styles=None, society_means=None):
    """
    One condition's box plot of one metric, on axes: each society's values (box), and its run means (dots). priene, the aggregation chosen
    as PriENE in the condition (each of an unresolved tie), gets a thick outline and "(PriENE)" under its name
    styles -- society_styles', for boxes in the societies' colours (the aggregations' hatched) with their outliers drawn (hollow, grey) and
        the run means in a darker shade of the colour; None for white boxes without outliers
    society_means -- each society's mean of run means, to draw (dashed) and label
    """
    priene = as_tuple(priene)
    societies = ordered_societies(data["society"].unique())
    outliers = {"showfliers": False} if styles is None else {"flierprops": {
        "marker": "o", "markersize": 2, "markerfacecolor": "none", "markeredgecolor": "#b0b0b0", "markeredgewidth": 0.4, "rasterized": True}}
    boxes = axes.boxplot([data[data["society"] == s]["value"] for s in societies], patch_artist=True,
                         medianprops={"color": "tab:orange" if styles is None else "black"}, **outliers)
    for i, (society, box) in enumerate(zip(societies, boxes["boxes"]), start=1):
        box.set_facecolor("white")
        dots = {"s": 18, "color": "tab:blue", "linewidths": 0.5}
        if styles is not None:
            colour, line = styles[society]
            #a light tint, so the darker dots stand out; the hatch (aggregations) takes the edge's colour
            box.set_facecolor(colour + "59")
            box.set_edgecolor(colour)
            box.set_hatch("////" if line == "--" else "")
            dots = {"s": 22, "color": _darker(colour), "linewidths": 0.6}
        if society in priene:
            box.set_edgecolor(PRIENE_EDGE)
            box.set_linewidth(2.5)
        values = means[means["society"] == society]["mean"]
        axes.scatter(np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values)), values, zorder=3, edgecolors="white", **dots)
        if society_means is not None and society in society_means:
            mean = society_means[society]
            axes.hlines(mean, i - 0.3, i + 0.3, colors="black", linestyles="--", zorder=4)
            #the label above the box's upper whisker and its seed means
            top = max([boxes["whiskers"][2 * i - 1].get_ydata().max()] + values.tolist())
            axes.annotate(f"mean {value_label(mean)}", (i, top), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    axes.margins(y=0.12)
    _society_ticks(axes, societies, priene)


def _share_panel(axes, means, priene, styles):
    """A bar per society, the mean of its run means (dots), in the box plots' style: for an episode metric that is 1 or 0, which has no box"""
    priene = as_tuple(priene)
    societies = ordered_societies(means["society"].unique())
    for i, society in enumerate(societies, start=1):
        (colour, line), values = styles[society], means[means["society"] == society]["mean"]
        chosen = society in priene
        axes.bar(i, values.mean(), width=0.5, facecolor=colour + "59", edgecolor=PRIENE_EDGE if chosen else colour, linewidth=2.5 if chosen else 1,
                 hatch="////" if line == "--" else "")
        axes.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, zorder=3, edgecolors="white", s=22, color=_darker(colour), linewidths=0.6)
    axes.set_ylim(0, max(1.12 * means["mean"].max(), 0.01))
    axes.set_xlim(0.5, len(societies) + 0.5)
    _society_ticks(axes, societies, priene)


def _line_panel(axes, data, styles, days, highest=None):
    """A line per society of value by day, with a band of +/- 1 sd across seeds centred on it (drawn only where values can be: not below 0,
    nor above highest, e.g. M5's number of agents)"""
    for society, (colour, line) in styles.items():
        rows = data[data["society"] == society].set_index("day").reindex(range(1, days + 1))
        sd = rows["sd"].fillna(0)
        axes.fill_between(rows.index, (rows["value"] - sd).clip(lower=0), (rows["value"] + sd).clip(upper=highest), color=colour, alpha=0.10, linewidth=0)
        axes.plot(rows.index, rows["value"], color=colour, linestyle=line, linewidth=1.5)
    axes.set_xlim(1, days)


def _line_legend(styles):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=c, linestyle=l, linewidth=2, label=s) for s, (c, l) in styles.items()]


def _box_legend(styles, unit="episode"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    boxes = [Patch(facecolor=c + "59", edgecolor=c, hatch="////" if l == "--" else "", label=s) for s, (c, l) in styles.items()]
    return boxes + [Patch(facecolor="white", edgecolor=PRIENE_EDGE, linewidth=2.5, label="outlined: the selected PriENE"),
                    Line2D([], [], color="black", label=f"median of the {unit}s"),
                    Line2D([], [], marker="o", color="#444444", linestyle="", markersize=5, label="mean of one training run"),
                    Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#b0b0b0", linestyle="", markersize=3,
                           label=f"outlier {unit} (beyond 1.5 IQR)"),
                    Line2D([], [], marker="*", color="black", linestyle="", markersize=8, label="best society (column shaded)"),
                    Line2D([], [], marker="$*$", color="black", linestyle="", markersize=6, label="significantly different from best")]


# ── the best society, for the box plots' marks ──────────────────

BEST, DIFFERENT, NOT_DIFFERENT, NOT_TESTED = "best", "significantly different from best", "not significantly different from best", "not tested"


def best_societies(run_means):
    """
    Each society's status against the best one, per condition and metric (statistics.best_and_ties: the best mean of run means, every pair of
    societies tested on run means, Holm over all the pairs): mean, status, best (the best society), and difference_from_best with its
    p_holm (missing for the best itself)
    """
    tests = {(r.test_condition, r.metric, *pair): (sign * r.difference, r.p_holm) for r in run_level_contrasts(run_means).itertuples()
             for pair, sign in [((r.society_a, r.society_b), 1), ((r.society_b, r.society_a), -1)]}
    rows = []
    for (condition, metric), (means, best, same, different) in best_and_ties(run_means, ALPHA).items():
        for society in ordered_societies(means.index):
            status = BEST if society == best else DIFFERENT if society in different else NOT_DIFFERENT if society in same else NOT_TESTED
            difference, p = tests.get((condition, metric, society, best), (np.nan, np.nan))
            rows.append({"test_condition": condition, "metric": metric, "society": society, "mean": means[society], "status": status, "best": best,
                         "difference_from_best": difference, "p_holm": p})
    return pd.DataFrame(rows)


def _mark_best(axes, statuses):
    """Over a box panel, in a strip added above the boxes: a star for the best society, its column shaded, and an asterisk for each society
    significantly different from it. statuses: {society: best_societies' status}"""
    low, high = axes.get_ylim()
    #no ticks in the strip: it has no values (e.g. a share over 1)
    axes.set_yticks([tick for tick in axes.get_yticks() if low <= tick <= high])
    axes.set_ylim(low, high + 0.1 * (high - low))
    for i, society in enumerate(ordered_societies(statuses), start=1):
        if statuses[society] == BEST:
            axes.axvspan(i - 0.45, i + 0.45, color=BEST_SHADE, linewidth=0, zorder=0)
        mark = {BEST: "★", DIFFERENT: "*", NOT_TESTED: "?"}.get(statuses[society])
        if mark:
            axes.text(i, 0.95, mark, transform=axes.get_xaxis_transform(), ha="center", va="center_baseline" if mark == "★" else "center",
                      fontsize=10 if mark == "★" else 12)


# ── a condition's figures, and its sheet ────────────────────────

def _save(plt, figure, path, formats=("png",)):
    for extension in formats:
        figure.savefig(f"{path}.{extension}", dpi=200 if "sheets" in path else 110)
    plt.close(figure)


def _draw_figures(environment, out, folder, conditions, variables, panel, survival_panel, legend, caption, sheet_title, x_label, boxes, sheet_suffix):
    """
    Every condition's figures: one per metric (<out>/<folder>/<condition>_<metric>.png), and its sheet of all of them on an A3 page
    (<out>/sheets/<condition><sheet_suffix>.pdf and .png: a row per variable, a column per metric, then a column of M5, M6 and the
    legend; and the caption). panel(axes, condition, metric), and survival_panel for M5 and M6, draw one and return its label; boxes: the
    x axis is societies, named only under the lowest panels
    """
    plt = pyplot()
    for name in [folder, "sheets"]:
        os.makedirs(os.path.join(out, name), exist_ok=True)
    statistics = [name for name, _ in environment.STATISTICS]
    for condition in conditions:
        for metric in [f"{s}_{v}" for v in variables for s in statistics if f"{s}_{v}" not in environment.DUPLICATES] + [M5, M6]:
            figure, axes = plt.subplots(figsize=(9.5, 4.8))
            label = (survival_panel if metric in (M5, M6) else panel)(axes, condition, metric)
            tidy(axes, 8)
            axes.set_title(f"{condition}: {metric_title(metric)} ({direction(metric)})", fontsize=10)
            axes.set_ylabel(label, fontsize=9)
            axes.set_xlabel(x_label, fontsize=9)
            figure.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.765, 0.92), fontsize=7.5, frameon=False)
            wrapped = "\n".join(textwrap.fill(line, 165) for line in caption.split("\n"))
            figure.text(0.01, 0.015, wrapped, fontsize=7, color="#555555")
            figure.tight_layout(rect=(0, 0.035 + 0.025 * wrapped.count("\n"), 0.77, 1))
            _save(plt, figure, os.path.join(out, folder, f"{condition}_{metric}"))
        rows = len(variables)
        figure, grid = plt.subplots(rows, 5, figsize=SHEET_SIZE, squeeze=False)
        for row, variable in enumerate(variables):
            for column, statistic in enumerate(statistics):
                axes, metric = grid[row][column], f"{statistic}_{variable}"
                if metric in environment.DUPLICATES:
                    axes.axis("off")
                    axes.text(0.5, 0.5, "M3 of days alive is the episode's\nlength: see M5, top right", ha="center", va="center", fontsize=9, color="#555555")
                    continue
                panel(axes, condition, metric)
                tidy(axes, 7.5)
                axes.set_title(STATISTIC_LABELS[statistic] + (" (lower is better)" if metric in LOWER_IS_BETTER else ""), fontsize=9.5)
                if column == 0:
                    axes.set_ylabel(environment.VARIABLE_LABELS[variable], fontsize=10)
                if row == rows - 1 or (row == rows - 2 and f"{statistic}_{variables[-1]}" in environment.DUPLICATES):
                    axes.set_xlabel("" if boxes else x_label, fontsize=8.5)
                elif boxes:
                    axes.set_xticklabels([])
        for row, metric in enumerate([M5, M6]):
            label = survival_panel(grid[row][4], condition, metric)
            tidy(grid[row][4], 7.5)
            grid[row][4].set_title(f"{metric[:2]}: {label}", fontsize=9.5)
        for row in range(2, rows):
            grid[row][4].axis("off")
        grid[2][4].legend(handles=legend, loc="upper left", bbox_to_anchor=(0, 0.95), fontsize=9, frameon=False)
        figure.suptitle(f"{condition}: {sheet_title}", fontsize=14)
        figure.text(0.01, 0.01, caption, fontsize=9, color="#555555")
        figure.tight_layout(rect=(0, 0.025 + 0.015 * caption.count("\n"), 1, 0.985))
        _save(plt, figure, os.path.join(out, "sheets", condition + sheet_suffix), ("pdf", "png"))


def line_figures(environment, out, table, survival, days, caption, sheet_title, m5_label="agents alive", sheet_suffix=""):
    """The step-level figures (_draw_figures) of a table of value and sd per society, metric and day, and of survival's: {M5: the same for M5,
    M6: for M6}"""
    styles = society_styles(ordered_societies(table["society"].unique()))
    panels = {key: group for key, group in table.groupby(["test_condition", "metric"])}

    def panel(axes, condition, metric):
        _line_panel(axes, panels[(condition, metric)], styles, days)
        return environment.VARIABLE_LABELS[panels[(condition, metric)]["variable"].iloc[0]]

    def survival_panel(axes, condition, metric):
        data = survival[metric]
        #every agent is alive, and every episode running, on the first day, so the most there can be is its value
        _line_panel(axes, data[data["test_condition"] == condition], styles, days, highest=data["value"].max())
        axes.set_ylim(bottom=0)
        return m5_label if metric == M5 else "share with all agents alive"
    _draw_figures(environment, out, "lines", sorted(table["test_condition"].unique()), step_variables(environment), panel, survival_panel, _line_legend(styles),
                  caption, sheet_title, "step (day of the episode)", False, sheet_suffix)


def box_figures(environment, out, long, run_means, priene, best, variables, unit, caption, sheet_title, m5_label, sheet_suffix=""):
    """The box plots (_draw_figures): box_panel in the societies' colours, with the run means as dots. long: a value per unit ("episode" or
    "step") of each society, condition and metric; best: best_societies' table of the run means, for the marks. An episode's M6 is 1 or 0,
    so it has bars (_share_panel)"""
    styles = society_styles(ordered_societies(long["society"].unique()))
    values = {key: group for key, group in long.groupby(["test_condition", "metric"])}
    means = {key: group for key, group in run_means.groupby(["test_condition", "metric"])}
    statuses = {key: group.set_index("society")["status"].to_dict() for key, group in best.groupby(["test_condition", "metric"])}

    def panel(axes, condition, metric):
        if metric == M6 and unit == "episode":
            _share_panel(axes, means[(condition, metric)], priene[condition], styles)
        else:
            box_panel(axes, values[(condition, metric)], means[(condition, metric)], priene=priene[condition], styles=styles)
        _mark_best(axes, statuses[(condition, metric)])
        axes.tick_params(axis="x", labelsize=7)
        return environment.VARIABLE_LABELS.get(metric.split("_", 2)[-1], "days")

    def survival_panel(axes, condition, metric):
        panel(axes, condition, metric)
        return m5_label if metric == M5 else "share all agents survive" if unit == "episode" else "share with all agents alive"
    _draw_figures(environment, out, "boxplots", sorted(long["test_condition"].unique()), variables, panel, survival_panel, _box_legend(styles, unit),
                  f"{caption}\n{MARK_CAPTION}", sheet_title, "", True, sheet_suffix)
