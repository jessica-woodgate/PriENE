"""The figures of the norm analysis (norms.py): emergence curves, norms against outcomes, and box plots. Described, never tested."""
import os

from src.data_analysis.shared.norms import EMERGENCE_KINDS, MEDIAN_SHARE, NORM_METRICS, NORM_OUTCOME_PAIRS, number
from src.data_analysis.shared.plotting import box_panel, pyplot, society_styles, tidy
from src.data_analysis.shared.societies import ordered_societies

#the runs' points: round for the societies that aren't aggregations (solid lines), triangles for the aggregations (dashed)
MARKERS = {"-": "o", "--": "^"}


def emergence_plots(across, out):
    """emergence/<condition>.png: a panel per kind, a line per society (the mean of its runs' curves) and a band (their range)"""
    from matplotlib.lines import Line2D
    plt = pyplot()
    os.makedirs(os.path.join(out, "emergence"), exist_ok=True)
    societies = ordered_societies(across["society"].unique())
    styles = society_styles(societies)
    for condition, data in across.groupby("test_condition", sort=True):
        figure, grid = plt.subplots(1, len(EMERGENCE_KINDS), figsize=(12, 4.5), sharey=True, squeeze=False)
        for axes, (kind, _) in zip(grid[0], EMERGENCE_KINDS):
            panel = data[data["kind"] == kind]
            for society in societies:
                rows = panel[panel["society"] == society].sort_values("step")
                if rows.empty:
                    continue
                colour, line = styles[society]
                axes.plot(rows["step"], rows["mean"], color=colour, linestyle=line, linewidth=1.6)
                axes.fill_between(rows["step"], rows["min"], rows["max"], color=colour, alpha=0.10, linewidth=0)
            axes.axhline(MEDIAN_SHARE, color="#999999", linewidth=0.8, linestyle=":")
            axes.set_title(f"first {kind}", fontsize=10)
            axes.set_xlabel("step of the episode", fontsize=9)
            axes.set_ylim(0, 1)
            tidy(axes, 8, "both")
        grid[0][0].set_ylabel("share of episodes with one", fontsize=9)
        handles = [Line2D([], [], color=styles[s][0], linestyle=styles[s][1], linewidth=1.8, label=s) for s in societies]
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.86, 0.9), fontsize=8, frameon=False,
                      title="solid: not aggregations\ndashed: aggregations", title_fontsize=8, alignment="left")
        figure.suptitle(f"{condition}: emergence of norms (description, not tested)", fontsize=11)
        figure.text(0.01, 0.015, "Kaplan-Meier per run, an episode with none censored at its norm_window_end (the end, or when fewer than "
                                 "the minimum agents were alive). Line: mean of the runs' curves; band: their range across training "
                                 "seeds; dotted: 50%.", fontsize=7.5, color="#555555")
        figure.tight_layout(rect=(0, 0.05, 0.86, 0.95))
        figure.savefig(os.path.join(out, "emergence", f"{condition}.png"), dpi=110)
        plt.close(figure)


def norm_outcome_plots(wide, correlations, outcomes, out):
    """norm_outcomes/<condition>_<norm metric>.png: a panel per outcome, one point per run, coloured (and shaped) by society, with
    Spearman's rho over all runs in the panel's title"""
    from matplotlib.lines import Line2D
    plt = pyplot()
    os.makedirs(os.path.join(out, "norm_outcomes"), exist_ok=True)
    societies = ordered_societies(wide["society"].unique())
    styles = society_styles(societies)
    for condition, group in wide.groupby("test_condition", sort=True):
        for norm_metric, kinds, note in NORM_OUTCOME_PAIRS:
            present = [outcomes[k] for k in kinds if outcomes.get(k) in group]
            if norm_metric not in group or not present or group[norm_metric].isna().all():
                continue
            figure, grid = plt.subplots(1, len(present), figsize=(4.2 * len(present) + 2, 4), squeeze=False)
            for axes, outcome in zip(grid[0], present):
                for society in societies:
                    runs = group[group["society"] == society]
                    colour, line = styles[society]
                    axes.scatter(runs[norm_metric], runs[outcome], s=36, color=colour, marker=MARKERS[line], edgecolors="white", linewidths=0.8)
                rho = correlations[(correlations["test_condition"] == condition) & (correlations["norm_metric"] == norm_metric)
                                   & (correlations["outcome"] == outcome) & (correlations["scope"] == "all runs")]["spearman_rho"]
                axes.set_title(f"{outcome}\nrho over all runs {number(rho.iloc[0]) if len(rho) else '–'}", fontsize=9)
                axes.set_xlabel(norm_metric, fontsize=9)
                tidy(axes, 8, "both")
            handles = [Line2D([], [], color=styles[s][0], marker=MARKERS[styles[s][1]], linestyle="", markersize=7, label=s) for s in societies]
            figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.86, 0.9), fontsize=8, frameon=False, title="one point per run",
                          title_fontsize=8, alignment="left")
            figure.suptitle(f"{condition}: {norm_metric} and outcomes (association, not cause)", fontsize=11)
            if note:
                figure.text(0.01, 0.015, note, fontsize=7.5, color="#555555")
            figure.tight_layout(rect=(0, 0.05, 0.86, 0.93))
            figure.savefig(os.path.join(out, "norm_outcomes", f"{condition}_{norm_metric}.png"), dpi=110)
            plt.close(figure)


def norm_box_plots(long, seed_means, out):
    """boxplots/<condition>_<norm metric>.png: each society's test episodes and run means of a norm metric, with no best society or
    ties marked, since norms aren't tested (the run-level cooperative proportion has no episodes, so no box)"""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    data = long[long["metric"].isin(NORM_METRICS)]
    if data.empty:
        return
    plt = pyplot()
    os.makedirs(os.path.join(out, "boxplots"), exist_ok=True)
    legend = [Patch(facecolor="white", edgecolor="black", label="box: test episodes' quartiles\n(whiskers 1.5 IQR, outliers not shown)"),
              Line2D([], [], color="black", linestyle="--", label="mean of the society's run means\n(the labelled number)"),
              Line2D([], [], color="tab:orange", label="median of the test episodes"),
              Line2D([], [], marker="o", color="tab:blue", linestyle="", markersize=4, label="run (seed) means")]
    for (condition, metric), panel in data.groupby(["test_condition", "metric"]):
        means = seed_means[(seed_means["test_condition"] == condition) & (seed_means["metric"] == metric)]
        figure, axes = plt.subplots(figsize=(max(6, 1.1 * panel["society"].nunique()) + 2.5, 4.5))
        box_panel(axes, panel, means, society_means=means.groupby("society")["mean"].mean())
        axes.set_title(f"{condition}: {metric} (described, not tested)")
        axes.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
        figure.tight_layout()
        figure.savefig(os.path.join(out, "boxplots", f"{condition}_{metric}.png"), dpi=110)
        plt.close(figure)
