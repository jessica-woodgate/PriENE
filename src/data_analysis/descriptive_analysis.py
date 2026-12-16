"""
The second, mostly descriptive analysis of a harvest experiment (docs/data_analysis.md, "The second analysis"), next to the first one
(multiseed_analysis.py), whose results it reads and never changes:

    python -m src.data_analysis.descriptive_analysis configs/experiments/harvest_final.yaml

writes into <experiment folder>/analysis/analysis_2/ (README below, written there too, says what every file is):
    analysis_agent_step_mean/ -- at each step, each agent's mean over the episodes it is alive in, then M1-M4 across the agents' means,
        and M5, the mean number of agents alive
    analysis_episode_mean/ -- the first analysis's episode metrics, with health added: box plots and two comparison tables
    analysis_step_metric_mean/ -- M1-M4 in each episode at each step, averaged over episodes and seeds (the other order), and M5, the
        share of episodes whose last day is that step or later: line graphs, and box plots of the steps' values
    provenance.json, README.md, checks.csv

Well-being is days_left_to_live; berries are those held plus those eaten so far; an agent counts only at the steps it is alive, the step
it dies in included (its last row), as in the first analysis. Every metric is made by the first analysis's own code (environments/
harvest.py: step_values, step_metrics, episode_metrics, variable_metrics), as are the tests (multiseed_analysis.location_tests).
"""
import argparse
import html
import json
import os
import textwrap
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data_analysis import multiseed_analysis as msa
from src.data_analysis.environments import harvest
from src.run_record import read_run_record, read_status

FOLDER = "analysis_2"
STEP_FOLDER, EPISODE_FOLDER = "analysis_agent_step_mean", "analysis_episode_mean"
STEP_METRIC_FOLDER = "analysis_step_metric_mean"
HEALTH = list(harvest.EXTRA_VARIABLES)
STEP_VARIABLES = harvest.STEP_VARIABLES + HEALTH
HEALTH_METRICS = harvest.EXTRA_METRICS
M5 = "M5_robustness"
#whether every agent of an episode is alive on the last day a run can have (1 or 0; its mean is a share of episodes): its least days alive is
#every day. As everywhere here, the day an agent dies on counts as alive
M6 = "M6_all_survive"
LEAST_DAYS_ALIVE = "M2_minimum_days_alive"
RUN = ["test_condition", "society", "training_seed"]
CELL = ["test_condition", "society"]
VARIABLE_LABELS = {"days_left": "well-being (days left to live)", "berries": "berries (held + eaten)", "health": "health", "days_alive": "days alive"}
STATISTIC_LABELS = {"M1_inequality": "M1 inequality (Gini)", "M2_minimum": "M2 minimum", "M3_maximum": "M3 maximum", "M4_total": "M4 total"}
STATISTICS = [name for name, _ in harvest.STATISTICS]
#the sheets' rows: the step-level ones have the first three, so the two kinds of sheet line up
SHEET_VARIABLES = STEP_VARIABLES + ["days_alive"]
#the tables' rows, in the brief's order: M1-M4 of each variable (M3 of days alive is M5, so it isn't there), M5 and M6
TABLE_METRICS = [f"{s}_{v}" for v in ["days_left", "berries", "days_alive", "health"] for s in STATISTICS
                 if f"{s}_{v}" not in harvest.DUPLICATES] + [M5, M6]
PRINCIPLES = ["baseline", "utilitarian", "egalitarian", "maximin"]
AGGREGATIONS = ["optimist", "veto", "average", "majoritarian"]
BOX_CAPTION = "Box: all episodes pooled over seeds. Dots: the mean of each training run, used for the significance tests."
M6_CAPTION = "M6: a bar, the share of all episodes in which every agent is alive on the last day."
MARK_CAPTION = ("★, shaded: the best mean of run means. *: significantly different from the best (run means, Holm-corrected p < 0.05 over all pairs of "
                "societies). No mark: no significant difference found, which doesn't show they are equal.")
#A3, landscape (inches)
SHEET_SIZE = (16.5, 11.7)
#grey, since the boxes have the societies' colours
BEST_SHADE = "#ededed"
ALPHA = 0.05


# ── reading the runs ────────────────────────────────────────────

def step_sums(steps):
    """One run's sums over episodes of each per-step variable, for each agent and day, and n, the episodes it was alive in that day"""
    by_agent = steps.groupby(["agent_id", "day"])
    return by_agent[STEP_VARIABLES].sum().assign(n=by_agent.size()).reset_index()


def run_tables(run):
    """
    One test run's tables, its agent report read in one process and only these kept: sums (step_sums), days (each day's mean over episodes
    of the per-episode step metrics: harvest.step_days), episodes (harvest.episode_metrics, with health) and facts (for the checks)
    """
    path = msa.run_reports(run, harvest.AGENT_REPORTS)[0]
    steps = harvest.step_values(harvest.read_agent_report(path, HEALTH), HEALTH)
    episodes = harvest.episode_metrics(path, HEALTH)
    facts = {"episodes": steps["episode"].nunique(), "agents": steps["agent_id"].nunique(), "last_day": int(steps["day"].max()),
             "fewest_agents": int(steps.groupby("episode")["agent_id"].nunique().min()), "missing_values": int(steps.isna().sum().sum())}
    return {"sums": step_sums(steps), "days": harvest.step_days(harvest.step_metrics(steps, HEALTH), HEALTH),
            "episodes": episodes[["episode"] + harvest.METRICS + HEALTH_METRICS], "facts": pd.DataFrame([facts])}


def collect(folder, workers=1):
    """Every complete test run's tables (run_tables), each with the run's society, training_seed, test_condition and run; facts also has
    the episodes, agents and days each run's record says it has"""
    runs = [run for run in msa.run_folders(folder, "test") if read_status(run) == "complete"]
    tables = {}
    with ProcessPoolExecutor(max(1, workers)) as pool:
        for run, result in zip(runs, pool.map(run_tables, runs)):
            config = read_run_record(run)["configuration"]
            result["facts"] = result["facts"].assign(expected_episodes=config.get("max_episodes"), expected_agents=config.get("num_agents"),
                                                     max_days=config.get("max_days"))
            for name, table in result.items():
                tables.setdefault(name, []).append(table.assign(test_condition=msa.condition_of(run, folder), society=config["society"],
                                                                training_seed=config["seed"], run=os.path.relpath(run, folder)))
    if not runs:
        raise ValueError(f"no complete test runs in {folder}")
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}


# ── agent_step_mean: each agent's mean first ────────────────────

def agent_step_means(sums, keys):
    """Each agent's mean of each per-step variable on each day, over every episode in which it was alive that day (those of the runs in
    each group of keys pooled), and n, how many those were. No row where an agent was alive in none"""
    pooled = sums.groupby(keys + ["agent_id", "day"])[STEP_VARIABLES + ["n"]].sum().reset_index()
    for variable in STEP_VARIABLES:
        pooled[variable] = pooled[variable] / pooled["n"]
    return pooled


def metrics_of_means(means, keys):
    """M1-M4 (harvest.variable_metrics) across the agents' means on each day: one row per group of keys, variable, metric and day, with
    agents (how many have a mean that day) and the fewest and the total agent-episodes behind it. No M1 with fewer than 2 agents"""
    by_day = means.groupby(keys + ["day"])
    counts = pd.DataFrame({"agents": by_day.size(), "n_min": by_day["n"].min(), "n_total": by_day["n"].sum()})
    rows = []
    for variable in STEP_VARIABLES:
        for metric, series in harvest.variable_metrics(by_day, variable).items():
            if metric.startswith("M1"):
                series = series.where(counts["agents"] >= 2)
            rows.append(counts.assign(value=series, variable=variable, metric=metric).reset_index())
    return pd.concat(rows, ignore_index=True)[keys + ["variable", "metric", "day", "value", "agents", "n_min", "n_total"]]


def agent_step_metrics(sums, num_agents):
    """
    (The metric of every society on every day, the same for each seed on its own.) value: from the agents' means over all seeds' episodes.
    sd: the standard deviation across seeds of the metric made from each seed's episodes alone (seeds: how many). A seed in which some
    agent was alive in no episode that day is left out of the sd: its metric would be over fewer agents
    """
    table = metrics_of_means(agent_step_means(sums, CELL), CELL)
    by_seed = metrics_of_means(agent_step_means(sums, RUN), RUN)
    by_seed["every_agent"] = by_seed["agents"] == num_agents
    keys = CELL + ["variable", "metric", "day"]
    spread = by_seed[by_seed["every_agent"]].groupby(keys)["value"].agg(sd="std", seeds="count", mean_of_seeds="mean").reset_index()
    return table.merge(spread, on=keys, how="left"), by_seed


def living_agents(sums, episodes_per_run, days):
    """M5 per step: the mean number of agents alive on each day over every episode, those that have ended counting as 0 (value), and its sd
    across seeds. episodes_per_run: each run's number of episodes, indexed by RUN"""
    alive = sums.groupby(RUN + ["day"])["n"].sum().unstack("day").reindex(columns=range(1, days + 1)).fillna(0)
    per_run = alive.div(episodes_per_run.reindex(alive.index), axis=0)
    pooled = alive.groupby(level=CELL).sum().div(episodes_per_run.groupby(level=CELL).sum(), axis=0)
    long = lambda wide, name: wide.rename_axis(columns="day").stack().rename(name)
    table = pd.concat([long(pooled, "value"), long(per_run.groupby(level=CELL).std(), "sd")], axis=1).reset_index()
    return table, long(per_run, "value").reset_index()


def survivorship(means, m5, num_agents):
    """Per society and condition: the first day on which fewer than 90, 75 and 50% of agents were alive, the share alive on the last day,
    and the fewest episodes behind any agent's mean"""
    rows = []
    fewest = means.groupby(CELL)["n"].min()
    for key, group in m5.sort_values("day").groupby(CELL):
        share = group.set_index("day")["value"] / num_agents
        first = {f"first_day_below_{p}pct": share.index[share < p / 100].min() for p in (90, 75, 50)}
        rows.append({**dict(zip(CELL, key)), **first, "share_alive_last_day": share.iloc[-1], "fewest_episodes_behind_an_agent_mean": fewest[key]})
    return pd.DataFrame(rows)


def compare_orders(agents_first, episodes_first):
    """The two orders of averaging next to each other, per condition and metric: each one's mean over days and societies, the mean over days
    of Spearman's rho between their societies' values, and the share of days on which they have the same best society. Only the days on
    which every society has both"""
    keys = CELL + ["variable", "metric", "day"]
    both = agents_first[keys + ["value"]].merge(episodes_first[episodes_first["drawn"]][keys + ["value"]], on=keys, suffixes=("_agents", "_episodes")).dropna()
    rows = []
    for (condition, variable, metric), group in both.groupby(["test_condition", "variable", "metric"], sort=False):
        wide = group.pivot(index="day", columns="society", values=["value_agents", "value_episodes"]).dropna()
        a, b = wide["value_agents"], wide["value_episodes"]
        best = (lambda t: t.idxmin(axis=1)) if metric in msa.LOWER_IS_BETTER else (lambda t: t.idxmax(axis=1))
        #the first day is left out: every agent starts alike, so the societies are (nearly) tied
        later = a.index > 1
        rho = a[later].rank(axis=1).corrwith(b[later].rank(axis=1), axis=1)
        rows.append({"test_condition": condition, "variable": variable, "metric": metric, "mean_agents_first": a.to_numpy().mean(),
                     "mean_episodes_first": b.to_numpy().mean(), "rank_correlation": rho.mean(),
                     "same_best_society": (best(a[later]) == best(b[later])).mean(), "days": int(later.sum())})
    return pd.DataFrame(rows)


# ── step_metric_mean: each episode's metrics at each step first ─

def share_reaching(episodes, days, column):
    """M5 and M6 per step: the share of each run's episodes whose number of days in column is that day or more (so a run's shares add up to
    the column's mean). M5: column is the episode's length, so the episodes still running; M6: its least days alive, so those with every
    agent alive. One row per run and day"""
    by_run = episodes.groupby(RUN)[column]
    shares = pd.concat({day: by_run.agg(lambda last: (last >= day).mean()) for day in range(1, days + 1)}, names=["day"])
    return shares.rename("value").reset_index()[RUN + ["day", "value"]]


def step_metric_means(run_days, per_episode, episodes, days):
    """
    (One row per society, condition, metric and day, the same for each seed.) M1-M4 are harvest.step_days' (each episode's metric at the
    step, averaged over the run's episodes still running; run_days has every run's) and their means over seeds (per_episode:
    multiseed_analysis.trajectories'); M5 and M6 are share_reaching's, and their means over seeds. sd: across seeds
    """
    running = pd.concat([share_reaching(episodes, days, M5).assign(variable="last_day", metric=M5),
                         share_reaching(episodes, days, LEAST_DAYS_ALIVE).assign(variable="least_days_alive", metric=M6)], ignore_index=True)
    columns = ["variable", "metric", "day", "value"]
    by_seed = pd.concat([run_days[RUN + columns + ["episodes"]], running.merge(episodes.groupby(RUN).size().rename("episodes").reset_index(), on=RUN)],
                        ignore_index=True)
    shares = running.groupby(CELL + ["variable", "metric", "day"])["value"].agg(value="mean", sd="std", runs="size").reset_index()
    return pd.concat([per_episode[CELL + columns + ["sd", "runs"]], shares], ignore_index=True), by_seed


def step_metric_checks(table, by_seed, episodes, days):
    """The sanity checks of step_metric_means, as check_table's"""
    points = table[table["value"].notna()].groupby(CELL + ["metric"]).size()
    expected = table.groupby(CELL).ngroups * (len(STEP_VARIABLES) * len(STATISTICS) + 2)
    shares = by_seed[by_seed["metric"] == M5].groupby(RUN)["value"].sum()
    difference = float((shares - episodes.groupby(RUN)[M5].mean()).abs().max())
    last = by_seed[(by_seed["metric"] == M6) & (by_seed["day"] == days)].set_index(RUN)["value"]
    m6_difference = float((last - episodes.groupby(RUN)[M6].mean()).abs().max())
    return pd.DataFrame([
        (f"{STEP_METRIC_FOLDER}/ has a value at every step for every metric, society and condition", len(points) == expected and (points == days).all(), f"{days} steps in {len(points)} series"),
        (f"{STEP_METRIC_FOLDER}/'s M5 adds up, over steps, to each run's mean episode length", difference < 1e-9, f"largest difference {difference:g}"),
        (f"{STEP_METRIC_FOLDER}/'s M6 at the last step is each run's M6", m6_difference < 1e-9, f"largest difference {m6_difference:g}")],
        columns=["check", "passed", "detail"]).astype({"passed": bool})


# ── the best society, for the box plots' marks ──────────────────

BEST, DIFFERENT, NOT_DIFFERENT, NOT_TESTED = "best", "significantly different from best", "not significantly different from best", "not tested"


def best_societies(run_means):
    """
    Each society's status against the best one, per condition and metric, as the first analysis's box plots have it
    (multiseed_analysis.best_and_ties: the best mean of run means, every pair of societies tested on run means, Holm over all the pairs):
    mean, status, best (the best society), and difference_from_best with its p_holm (missing for the best itself)
    """
    tests = {(r.test_condition, r.metric, *pair): (sign * r.difference, r.p_holm) for r in msa.run_level_contrasts(run_means).itertuples()
             for pair, sign in [((r.society_a, r.society_b), 1), ((r.society_b, r.society_a), -1)]}
    rows = []
    for (condition, metric), (means, best, same, different) in msa.best_and_ties(run_means, ALPHA).items():
        for society in msa.ordered_societies(means.index):
            status = BEST if society == best else DIFFERENT if society in different else NOT_DIFFERENT if society in same else NOT_TESTED
            difference, p = tests.get((condition, metric, society, best), (np.nan, np.nan))
            rows.append({"test_condition": condition, "metric": metric, "society": society, "mean": means[society], "status": status, "best": best,
                         "difference_from_best": difference, "p_holm": p})
    return pd.DataFrame(rows)


# ── the figures ─────────────────────────────────────────────────

def _title(metric):
    if metric == M5:
        return "M5"
    if metric == M6:
        return "M6 share of episodes all agents survive"
    statistic = next(s for s in STATISTICS if metric.startswith(s))
    return f"{STATISTIC_LABELS[statistic]}: {metric[len(statistic) + 1:].replace('_', ' ')}"


def _direction(metric):
    return "lower is better" if metric in msa.LOWER_IS_BETTER else "higher is better"


def _tidy(axes, size):
    axes.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    axes.tick_params(labelsize=size)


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
    return boxes + [Patch(facecolor="white", edgecolor=msa.PRIENE_EDGE, linewidth=2.5, label="outlined: the selected PriENE"),
                    Line2D([], [], color="black", label=f"median of the {unit}s"),
                    Line2D([], [], marker="o", color="#444444", linestyle="", markersize=5, label="mean of one training run"),
                    Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="#b0b0b0", linestyle="", markersize=3,
                           label=f"outlier {unit} (beyond 1.5 IQR)"),
                    Line2D([], [], marker="*", color="black", linestyle="", markersize=8, label="best society (column shaded)"),
                    Line2D([], [], marker="$*$", color="black", linestyle="", markersize=6, label="significantly different from best")]


def _mark_best(axes, statuses):
    """Over a box panel, in a strip added above the boxes: a star for the best society, its column shaded, and an asterisk for each society
    significantly different from it. statuses: {society: best_societies' status}"""
    low, high = axes.get_ylim()
    #no ticks in the strip: it has no values (e.g. a share over 1)
    axes.set_yticks([tick for tick in axes.get_yticks() if low <= tick <= high])
    axes.set_ylim(low, high + 0.1 * (high - low))
    for i, society in enumerate(msa.ordered_societies(statuses), start=1):
        if statuses[society] == BEST:
            axes.axvspan(i - 0.45, i + 0.45, color=BEST_SHADE, linewidth=0, zorder=0)
        mark = {BEST: "★", DIFFERENT: "*", NOT_TESTED: "?"}.get(statuses[society])
        if mark:
            axes.text(i, 0.95, mark, transform=axes.get_xaxis_transform(), ha="center", va="center_baseline" if mark == "★" else "center",
                      fontsize=10 if mark == "★" else 12)


def _save(plt, figure, path, formats=("png",)):
    for extension in formats:
        figure.savefig(f"{path}.{extension}", dpi=200 if "sheets" in path else 110)
    plt.close(figure)


def draw_figures(out, folder, conditions, variables, panel, survival_panel, legend, caption, sheet_title, x_label, boxes):
    """
    Every condition's figures: one per metric (<out>/<folder>/<condition>_<metric>.png), and its sheet of all of them on an A3 page
    (<out>/sheets/<condition>.pdf and .png, or <condition>_<folder> in STEP_METRIC_FOLDER, which has two kinds: a row per variable, a
    column per metric, then a column of M5, M6 and the legend; and the caption). panel(axes, condition, metric), and survival_panel for M5
    and M6, draw one and return its label; boxes: the x axis is societies, named only under the lowest panels
    """
    plt = msa._pyplot()
    for name in [folder, "sheets"]:
        os.makedirs(os.path.join(out, name), exist_ok=True)
    for condition in conditions:
        for metric in [f"{s}_{v}" for v in variables for s in STATISTICS if f"{s}_{v}" not in harvest.DUPLICATES] + [M5, M6]:
            figure, axes = plt.subplots(figsize=(9.5, 4.8))
            label = (survival_panel if metric in (M5, M6) else panel)(axes, condition, metric)
            _tidy(axes, 8)
            axes.set_title(f"{condition}: {_title(metric)} ({_direction(metric)})", fontsize=10)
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
            for column, statistic in enumerate(STATISTICS):
                axes, metric = grid[row][column], f"{statistic}_{variable}"
                if metric in harvest.DUPLICATES:
                    axes.axis("off")
                    axes.text(0.5, 0.5, "M3 of days alive is the episode's\nlength: see M5, top right", ha="center", va="center", fontsize=9, color="#555555")
                    continue
                panel(axes, condition, metric)
                _tidy(axes, 7.5)
                axes.set_title(STATISTIC_LABELS[statistic] + (" (lower is better)" if metric in msa.LOWER_IS_BETTER else ""), fontsize=9.5)
                if column == 0:
                    axes.set_ylabel(VARIABLE_LABELS[variable], fontsize=10)
                if row == rows - 1 or (row == rows - 2 and f"{statistic}_{variables[-1]}" in harvest.DUPLICATES):
                    axes.set_xlabel("" if boxes else x_label, fontsize=8.5)
                elif boxes:
                    axes.set_xticklabels([])
        for row, metric in enumerate([M5, M6]):
            label = survival_panel(grid[row][4], condition, metric)
            _tidy(grid[row][4], 7.5)
            grid[row][4].set_title(f"{metric[:2]}: {label}", fontsize=9.5)
        for row in range(2, rows):
            grid[row][4].axis("off")
        grid[2][4].legend(handles=legend, loc="upper left", bbox_to_anchor=(0, 0.95), fontsize=9, frameon=False)
        figure.suptitle(f"{condition}: {sheet_title}", fontsize=14)
        figure.text(0.01, 0.01, caption, fontsize=9, color="#555555")
        figure.tight_layout(rect=(0, 0.025 + 0.015 * caption.count("\n"), 1, 0.985))
        sheet = f"{condition}_{folder}" if os.path.basename(out) == STEP_METRIC_FOLDER else condition
        _save(plt, figure, os.path.join(out, "sheets", sheet), ("pdf", "png"))


def _share_panel(axes, means, priene, styles):
    """A bar per society, the mean of its run means (dots), in the box plots' style: for an episode metric that is 1 or 0, which has no box"""
    societies = msa.ordered_societies(means["society"].unique())
    for i, society in enumerate(societies, start=1):
        (colour, line), values = styles[society], means[means["society"] == society]["mean"]
        chosen = society == priene
        axes.bar(i, values.mean(), width=0.5, facecolor=colour + "59", edgecolor=msa.PRIENE_EDGE if chosen else colour, linewidth=2.5 if chosen else 1,
                 hatch="////" if line == "--" else "")
        axes.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, zorder=3, edgecolors="white", s=22, color=msa._darker(colour), linewidths=0.6)
    axes.set_ylim(0, max(1.12 * means["mean"].max(), 0.01))
    axes.set_xlim(0.5, len(societies) + 0.5)
    axes.set_xticks(range(1, len(societies) + 1), [s + ("\n(PriENE)" if s == priene else "") for s in societies], rotation=30, ha="right")
    for society, tick in zip(societies, axes.get_xticklabels()):
        if society == priene:
            tick.set_fontweight("bold")
            tick.set_color(msa.PRIENE_EDGE)


def line_figures(out, table, survival, days, caption, sheet_title, m5_label="agents alive"):
    """The step-level figures (draw_figures) of a table of value and sd per society, metric and day, and of survival's: {M5: the same for M5,
    M6: for M6}"""
    styles = msa.society_styles(msa.ordered_societies(table["society"].unique()))
    panels = {key: group for key, group in table.groupby(["test_condition", "metric"])}

    def panel(axes, condition, metric):
        _line_panel(axes, panels[(condition, metric)], styles, days)
        return VARIABLE_LABELS[panels[(condition, metric)]["variable"].iloc[0]]

    def survival_panel(axes, condition, metric):
        data = survival[metric]
        #every agent is alive, and every episode running, on the first day, so the most there can be is its value
        _line_panel(axes, data[data["test_condition"] == condition], styles, days, highest=data["value"].max())
        axes.set_ylim(bottom=0)
        return m5_label if metric == M5 else "share with all agents alive"
    draw_figures(out, "lines", sorted(table["test_condition"].unique()), STEP_VARIABLES, panel, survival_panel, _line_legend(styles), caption,
                 sheet_title, "step (day of the episode)", boxes=False)


def box_figures(out, long, run_means, priene, best, variables=SHEET_VARIABLES, unit="episode", caption=BOX_CAPTION, sheet_title="each test episode's metrics",
                m5_label="episode length (days)"):
    """The box plots (draw_figures): the first analysis's box panel, in the societies' colours, with the run means as dots. long: a value
    per unit (an episode, or a step) of each society, condition and metric; best: best_societies' table of the run means, for the marks. An
    episode's M6 is 1 or 0, so it has bars (_share_panel)"""
    styles = msa.society_styles(msa.ordered_societies(long["society"].unique()))
    values = {key: group for key, group in long.groupby(["test_condition", "metric"])}
    means = {key: group for key, group in run_means.groupby(["test_condition", "metric"])}
    statuses = {key: group.set_index("society")["status"].to_dict() for key, group in best.groupby(["test_condition", "metric"])}

    def panel(axes, condition, metric):
        if metric == M6 and unit == "episode":
            _share_panel(axes, means[(condition, metric)], priene[condition], styles)
        else:
            msa._box_panel(axes, values[(condition, metric)], means[(condition, metric)], msa.UNMARKED, priene=priene[condition], styles=styles)
        _mark_best(axes, statuses[(condition, metric)])
        axes.tick_params(axis="x", labelsize=7)
        return VARIABLE_LABELS.get(metric.split("_", 2)[-1], "days")

    def survival_panel(axes, condition, metric):
        panel(axes, condition, metric)
        return m5_label if metric == M5 else "share all agents survive" if unit == "episode" else "share with all agents alive"
    draw_figures(out, "boxplots", sorted(long["test_condition"].unique()), variables, panel, survival_panel, _box_legend(styles, unit), f"{caption}\n{MARK_CAPTION}",
                 sheet_title, "", boxes=True)


# ── episode_mean: the first analysis's values, and health ───────

def read_original(analysis):
    """The shared metrics' results (analysis_shared/) and the original calculation's (analysis_agent_totals/), which together are the original
    metrics: their test episodes, run means, step 1's choice and PriENE's contrasts; and the paths read"""
    original = msa.environments.ORIGINAL_CALCULATION
    shared, own = msa.location_folder(analysis, msa.SHARED), msa.location_folder(analysis, original)
    inputs = {"shared episodes": os.path.join(shared, "episodes.csv"), "episodes": os.path.join(own, "episodes.csv"),
              "shared per_seed": os.path.join(shared, "per_seed.csv"), "per_seed": os.path.join(own, "per_seed.csv"),
              "selection": os.path.join(own, "selection.csv"), "priene_contrasts": os.path.join(own, "priene_contrasts.csv"),
              "shared priene_contrasts": os.path.join(shared, f"priene_{original}", "priene_contrasts.csv")}
    episodes = pd.read_csv(inputs["shared episodes"]).merge(pd.read_csv(inputs["episodes"]), on=msa.ID_COLUMNS + ["run"])
    seed_means = pd.concat([pd.read_csv(inputs["shared per_seed"]), pd.read_csv(inputs["per_seed"])], ignore_index=True)
    contrasts = pd.concat([pd.read_csv(inputs["priene_contrasts"]), pd.read_csv(inputs["shared priene_contrasts"])], ignore_index=True)
    return {"episodes": episodes, "per_seed": seed_means[seed_means["metric"].isin(msa.MAIN_METRICS)],
            "selection": pd.read_csv(inputs["selection"]), "priene_contrasts": contrasts}, inputs


def read_first_analysis(analysis):
    """The first analysis's results on the original metrics (read_original), and the aggregations' contrasts with each other; and the paths
    read"""
    current, inputs = read_original(analysis)
    for name in [msa.SHARED, msa.environments.ORIGINAL_CALCULATION]:
        inputs[f"{name} aggregation_contrasts"] = os.path.join(msa.location_folder(analysis, name), "aggregation_contrasts.csv")
    current["aggregation_contrasts"] = pd.concat([pd.read_csv(p) for n, p in inputs.items() if n.endswith("aggregation_contrasts")], ignore_index=True)
    return current, inputs


def recomputed_differences(episodes, analysis):
    """The largest absolute difference, per metric, between the first analysis's test episodes and the same ones recomputed here by the same
    code, every run (its files parsed exactly: pandas' default rounds the last digit)"""
    ids = msa.ID_COLUMNS
    read = lambda name: pd.read_csv(os.path.join(msa.location_folder(analysis, name), "episodes.csv"), float_precision="round_trip")
    first = read(msa.SHARED).merge(read(msa.environments.ORIGINAL_CALCULATION), on=ids).set_index(ids).sort_index()
    mine = episodes.set_index(ids).sort_index()
    if not first.index.equals(mine.index):
        raise ValueError(f"the first analysis's test episodes ({len(first)}) aren't the runs' ({len(mine)})")
    return (first[harvest.METRICS] - mine[harvest.METRICS]).abs().max()


def added_results(episodes, metrics, aggregations, chosen, margin):
    """The run means and tests of metrics the first analysis hasn't (health's, M6), as its own's: the same model, families and Holm
    correction"""
    long = msa.location_long(episodes, metrics)
    run_means = msa.per_seed(long)
    tests = msa.location_tests(run_means, aggregations, None, margin)
    marked = msa.mark_priene(tests["contrasts"], chosen)
    return {"episodes": episodes[msa.ID_COLUMNS + metrics + ["run"]], "per_seed": run_means, "contrasts": marked,
            "priene_contrasts": marked[marked["priene"]].drop(columns="priene"), "aggregation_contrasts": tests["aggregation_contrasts"],
            "across_conditions": tests["across_conditions"]}


def selection_with_health(run_means, aggregations, chosen):
    """Which aggregation step 1's rule would choose with health's metrics added to its own (msa.selection): a report only, used nowhere"""
    metrics = msa.SELECTION_METRICS + HEALTH_METRICS
    table = pd.concat([msa.selection(run_means, aggregations, metrics),
                       msa.selection(msa.averaged_over_conditions(run_means), aggregations, metrics)], ignore_index=True)
    alternative = msa.chosen_priene(table)
    return pd.DataFrame([{"test_condition": c, "priene": "/".join(chosen[c]), "priene_with_health": "/".join(a), "changes": a != chosen[c]}
                         for c, a in alternative.items()]), table


# ── the comparison tables ───────────────────────────────────────

def comparison(long, contrasts, columns, priene):
    """
    One row per condition, metric and society of columns (names of societies; PriENE, the condition's selected aggregation): the mean and
    median of its episodes pooled over seeds; effect, PriENE's run means minus its, over the within-run sd of an episode (d_episode), and
    p_holm, from contrasts (PriENE in either place), both missing for PriENE itself; significant; better (than PriENE, if significant);
    and best, the best mean of the row's societies in the metric's direction. M6 has no median (it is 1 or 0)
    """
    pooled = long.groupby(["test_condition", "metric", "society"])["value"].agg(["mean", "median"])
    pooled.loc[pooled.index.get_level_values("metric") == M6, "median"] = np.nan
    lookup = {(r.test_condition, r.metric, *pair): (sign * r.d_episode, r.p_holm) for r in contrasts.itertuples()
              for pair, sign in [((r.society_a, r.society_b), 1), ((r.society_b, r.society_a), -1)]}
    rows = []
    for condition in sorted(long["test_condition"].unique()):
        selected = priene[condition]
        for metric in TABLE_METRICS:
            row = []
            for column in columns:
                society = selected if column == msa.PRIENE else column
                mean, median = pooled.loc[(condition, metric, society)]
                effect, p = (np.nan, np.nan) if society == selected else lookup[(condition, metric, selected, society)]
                worse_if_positive = effect > 0 if metric not in msa.LOWER_IS_BETTER else effect < 0
                row.append({"test_condition": condition, "metric": metric, "column": column, "society": society, "is_priene": society == selected,
                            "mean": mean, "median": median, "effect": effect, "p_holm": p, "significant": bool(p < ALPHA),
                            "better_than_priene": bool(p < ALPHA and not worse_if_positive)})
            means = [cell["mean"] for cell in row]
            best = min(means) if metric in msa.LOWER_IS_BETTER else max(means)
            rows += [{**cell, "best": cell["mean"] == best} for cell in row]
    return pd.DataFrame(rows)


def wide_table(table):
    """comparison's table with a row per condition and metric, and each society's values in columns <society>_<value>"""
    values = ["society", "mean", "median", "effect", "p_holm", "significant", "best"]
    wide = table.pivot(index=["test_condition", "metric"], columns="column", values=values)
    columns = list(dict.fromkeys(table["column"]))
    wide = wide.reindex(columns=[(v, c) for c in columns for v in values if not (v == "society" and c != msa.PRIENE)])
    wide.columns = [f"{c}_{v}" for v, c in wide.columns]
    order = pd.MultiIndex.from_frame(table[["test_condition", "metric"]].drop_duplicates())
    return wide.reindex(order).reset_index()


def footnote(priene_family):
    return (f"Means and medians are over episodes (all 5 training seeds' test episodes pooled). Effect sizes and significance are over run means "
            f"(one per training run): the selected PriENE's minus the society's, divided by the within-run SD of an episode, so a positive effect "
            f"means PriENE's value is higher (for M1, where lower is better, that is worse). Significant: Holm-corrected p < {ALPHA}, "
            f"{priene_family}. The selected PriENE has no effect size against itself. M6's mean is a share of episodes, so it has no median.")


def _median_label(median):
    return "" if np.isnan(median) else msa._value_label(median)


FAMILY_A = "over the 6 pairs of aggregations"
FAMILY_B = "over all 16 comparisons of an aggregation with a principle"


def table_html(table, title, note):
    """The table as a page: differences from PriENE shaded (worse than PriENE, better than PriENE), the best society's mean in bold"""
    columns = list(dict.fromkeys(table["column"]))
    style = ("body{font:13px sans-serif;color:#222;margin:24px}table{border-collapse:collapse}th,td{padding:3px 8px;text-align:right;"
             "border-bottom:1px solid #e3e3e3;white-space:nowrap}th.l,td.l{text-align:left}.f{border-left:2px solid #bbb}"
             "tr.c td{background:#f0f0f0;font-weight:bold;text-align:left;padding-top:8px}.worse{background:#cfe3fa}.better{background:#fbd9b5}"
             ".best{font-weight:bold;text-decoration:underline}p{max-width:1000px}")
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{style}</style></head><body>",
             f"<h1>{html.escape(title)}</h1><p><span class='worse'>&nbsp;Blue *&nbsp;</span> significantly worse than PriENE. "
             "<span class='better'>&nbsp;Orange *&nbsp;</span> significantly better than PriENE. <span class='best'>Bold, underlined</span>: "
             f"the best mean in the row.</p><p>{html.escape(note)}</p><table><thead><tr><th class='l' rowspan='2'>Metric</th>"]
    parts += [f"<th class='f' colspan='3'>{html.escape(c)}</th>" for c in columns]
    parts += ["</tr><tr>"] + ["<th class='f'>mean</th><th>median</th><th>effect</th>" for _ in columns] + ["</tr></thead><tbody>"]
    for condition, group in table.groupby("test_condition", sort=False):
        selected = group[group["is_priene"]]["society"].iloc[0]
        parts.append(f"<tr class='c'><td colspan='{1 + 3 * len(columns)}'>{html.escape(condition)} (PriENE: {html.escape(selected)})</td></tr>")
        for metric, cells in group.groupby("metric", sort=False):
            parts.append(f"<tr><td class='l'>{html.escape(_title(metric))} ({_direction(metric).split()[0]})</td>")
            for cell in cells.itertuples():
                shade = ("better" if cell.better_than_priene else "worse") if cell.significant else ""
                effect = "" if np.isnan(cell.effect) else f"{cell.effect:+.2f}" + ("*" if cell.significant else "")
                parts.append(f"<td class='f {shade}'><span class='{'best' if cell.best else ''}'>{msa._value_label(cell.mean)}</span></td>"
                             f"<td class='{shade}'>{_median_label(cell.median)}</td><td class='{shade}'>{effect}</td>")
            parts.append("</tr>")
    return "".join(parts) + "</tbody></table></body></html>\n"


def table_latex(table, condition, title, note):
    """One condition's rows in LaTeX (booktabs), as the first analysis's tables: * significant, bold the best mean"""
    group = table[table["test_condition"] == condition]
    columns = list(dict.fromkeys(group["column"]))
    selected = group[group["is_priene"]]["society"].iloc[0]
    rows = {}
    for cell in group.itertuples():
        mean = msa._value_label(cell.mean)
        effect = "" if np.isnan(cell.effect) else f"{cell.effect:+.2f}" + ("*" if cell.significant else "")
        name = f"{cell.column} ({selected})" if cell.column == msa.PRIENE else cell.column
        rows.setdefault(_title(cell.metric), {}).update({(name, "mean"): rf"\textbf{{{mean}}}" if cell.best else mean,
                                                          (name, "median"): _median_label(cell.median), (name, "effect"): effect})
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    escaped = condition.replace("_", r"\_")
    return frame.to_latex(escape=False, column_format="l" + "rrr" * len(columns), multicolumn_format="c",
                          caption=f"{escaped}: {title} PriENE is {selected}. * significantly different from PriENE; bold: the best mean. {note}")


# ── the checks, and the whole analysis ──────────────────────────

def check_table(tables, means, step_table, m5, differences, per_episode_difference, long, num_agents):
    """The sanity checks, one row each (check, passed, detail)"""
    facts = tables["facts"]
    runs_per_cell = facts.groupby(CELL).size()
    fewest = int(means["n"].min())
    rows = [("every run has the episodes its record says", (facts["episodes"] == facts["expected_episodes"]).all(), f"{sorted(facts['episodes'].unique())} episodes in {len(facts)} runs"),
            ("every episode has the agents the run's record says", (facts["agents"].eq(facts["expected_agents"]) & facts["fewest_agents"].eq(facts["expected_agents"])).all(), f"{sorted(facts['agents'].unique())} agents"),
            ("no episode is longer than the run's days", (facts["last_day"] <= facts["max_days"]).all(), f"last day {facts['last_day'].max()}"),
            ("every society has the same number of runs in every condition", runs_per_cell.nunique() == 1, f"{sorted(runs_per_cell.unique())} runs per society and condition"),
            ("no missing value in the agent reports' columns used", (facts["missing_values"] == 0).all(), ""),
            ("every plotted step mean has every agent, each alive in at least one episode", (step_table["agents"] == num_agents).all() and fewest > 0, f"fewest episodes behind an agent's mean: {fewest}"),
            ("no missing step metric (agents' means first)", step_table["value"].notna().all(), ""),
            ("no missing episode metric", long["value"].notna().all(), f"{len(long)} values"),
            ("M5 per step never rises and is at most the number of agents", (m5.sort_values("day").groupby(CELL)["value"].diff().fillna(0) <= 1e-12).all() and m5["value"].max() <= num_agents, ""),
            ("every metric recomputed from the reports is the first analysis's, in every episode", (differences == 0).all(), f"largest difference {differences.max():g} over {len(differences)} metrics")]
    if per_episode_difference is not None:
        rows.append((f"{STEP_METRIC_FOLDER}/'s days left and berries are the first analysis's trajectories", per_episode_difference < 1e-9, f"largest difference {per_episode_difference:g}"))
    return pd.DataFrame(rows, columns=["check", "passed", "detail"]).astype({"passed": bool})


def trajectories_difference(per_episode, analysis):
    """The largest difference between the per-episode step metrics and the first analysis's trajectories.csv; None if it has none"""
    path = os.path.join(msa.location_folder(analysis, "step_mean"), "trajectories.csv")
    if not os.path.exists(path):
        return None
    keys = CELL + ["metric", "day"]
    first = pd.read_csv(path).set_index(keys)["mean"].sort_index()
    mine = per_episode[per_episode["variable"].isin(harvest.STEP_VARIABLES)].set_index(keys)["value"].sort_index()
    return float((first - mine).abs().max()) if first.index.equals(mine.index) else float("inf")


README = """# The second analysis

Mostly descriptive, and planned after the first analysis's results had been seen. The first analysis is in `{analysis}`; nothing there was
changed. Made by `python -m src.data_analysis.descriptive_analysis` (`provenance.json` has the commit, arguments and every input's checksum).

**The data.** {runs} test runs: {conditions} conditions x {societies} societies x {seeds} training seeds, each with {episodes} episodes of up to {days}
steps and {agents} agents.

**The variables.** Well-being: days left to live at the end of a step. Berries: those held plus those eaten so far. Health. An agent counts only
at the steps it is alive, the step it dies in included (its last row in the logs: health 0). Health isn't separate evidence: days left = 10 x health + 6 x
berries held.

**The metrics.** M1 inequality (Gini, lower is better), M2 minimum, M3 maximum and M4 total, across the agents. M5 and M6 are about
survival. M6 is the share of episodes in which all {agents} agents are alive on day {days}; an agent that dies on day {days} counts as alive, as at every
other step. M6 was added after the results had been seen, and has no part in choosing PriENE.

## `{step_folder}/`: what happens at each step (not tested)

1. At each step, each agent's mean of each variable over every episode, of all {seeds} seeds, in which it was alive at that step.
2. M1-M4 across the {agents} agents' means. M5: the mean number of agents alive, counting an episode that has ended as 0.
   M6: the share of all episodes in which every agent is still alive at that step (at step {days}, it is M6).

| File | What it is |
|---|---|
| `lines/<condition>_<metric>.png` | one figure per metric, a line per society |
| `sheets/<condition>.pdf`, `.png` | all of a condition's figures on one A3 page |
| `agent_step_means.csv`, `agent_step_means_by_seed.csv` | step 1, with `n`, the episodes behind each mean; over all seeds, and each seed alone |
| `step_metrics.csv`, `step_metrics_by_seed.csv` | step 2 (`value`), with `sd` across seeds; and each seed alone |
| `m5_by_step.csv`, `m5_by_step_by_seed.csv` | M5 per step |
| `m6_by_step.csv`, `m6_by_step_by_seed.csv` | M6 per step |
| `survivorship.csv` | when agents die: the first step with fewer than 90, 75 and 50% alive |
| `order_comparison.csv` | how far these values differ from `{step_metric_folder}/`'s, which have the other order of averaging (below) |

**The band** is +/- 1 SD across the {seeds} seeds of the metric made from each seed alone, centred on the line. It shows how much training runs differ; it
is not a confidence interval. A seed in which some agent was never alive at a step is left out of the band at that step (`seeds` counts those used).

**Read with care:**
- **The order of averaging matters.** Averaging each agent over episodes first evens out who was lucky in which episode, and agent 0 of one seed
  is a different trained network from agent 0 of another. So M1 is much lower here, M2 higher and M3 lower than within an episode.
  `{step_metric_folder}/` computes the metrics among the living agents of each episode first, then averages over the episodes still running and
  over the seeds.
- **M4 here doesn't fall when agents die:** it adds the {agents} agents' means while alive. In `{step_metric_folder}/` it adds the living agents only, so it does.
- **Late steps describe survivors.** Read every panel next to M5.

## `{episode_folder}/`: each episode's metrics

Each agent's days left, and health, summed over the steps it was alive; its berries at its last step; its days alive. Then M1-M4 across the agents
in each episode. M5: the episode's length (M3 of days alive is the same number, so it isn't repeated).
M6: 1 if every agent's days alive are {days}, else 0, so its mean is a share of episodes. It has bars instead of boxes, and no median.

**Reused from the first analysis, not recomputed:** every episode value, run mean, effect size and test of days left, berries, days alive and M5, and
the selected PriENE ({priene}). **New:** health and M6, by the same code and tests.

| File | What it is |
|---|---|
| `boxplots/<condition>_<metric>.png` | one figure per metric, a box per society. {caption} The selected PriENE is outlined in violet |
| `sheets/<condition>.pdf`, `.png` | all of a condition's box plots on one A3 page, laid out as the step sheets |
| `table_a_aggregations.*` | Table A: the aggregations against each other |
| `table_b_priene_vs_principles.*` | Table B: the selected PriENE against the individual principles |
| `health_*.csv`, `m6_*.csv` | health's and M6's episode values, run means (`per_seed`) and tests |
| `best_societies.csv` | the box plots' marks: each society against the best one (below) |
| `selection_with_health.csv` | whether adding health would change the PriENE chosen (a check only, used nowhere); `_ranks.csv` has the ranks |

**The box plots' marks**, here and in `{step_metric_folder}/`. {marks}
This is the rule of the first analysis's box plots. It isn't the tables' test: the tables compare with PriENE, and correct over fewer pairs. So a `*`
in a table and a `*` on a box plot mean different things, and the same pair can be significant in one and not the other.

**The tables.** `.html` has the highlighting, `.csv` one row per metric, `_long.csv` one row per society too, `latex/` one table per condition.
{note_a}
In Table B, significance is instead {family_b}.

## `{step_metric_folder}/`: each episode's metrics at each step

1. In every episode, M1-M4 across the living agents at each step.
2. Their mean at each step over a run's episodes still running, then over the {seeds} seeds: {days} values per metric, society and condition.
3. M5, from each episode's last day: at each step, the share of a run's episodes whose last day is that step or later, then the mean over seeds.
   An episode has one last day, so this is how it becomes {days} values. They add up to the mean episode length, `{episode_folder}/`'s M5.
4. M6: at each step, the share of all a run's episodes in which every agent is still alive, then the mean over seeds. The last step's value is
   `{episode_folder}/`'s M6. The box plot and its marks are about the mean over all the steps instead, which is how long episodes keep every
   agent, not how many do to the end: for that, use `{episode_folder}/`.

For days left and berries, M1-M4 are the first analysis's trajectories. M1 is over the episodes with at least two living agents. M5 here counts episodes; in `{step_folder}/` it counts living agents.

| File | What it is |
|---|---|
| `lines/<condition>_<metric>.png` | one figure per metric, a line per society, with the band described above |
| `boxplots/<condition>_<metric>.png` | one figure per metric, a box per society of its {days} steps' values; dots: each training run's mean over the steps |
| `sheets/<condition>_lines.*`, `<condition>_boxplots.*` | all of a condition's figures of each kind on one A3 page (PDF and PNG) |
| `step_metrics.csv` | the {days} values (`value`), with `sd` across seeds |
| `step_metrics_by_seed.csv` | the same for each seed, with `episodes`, how many are behind each value |
| `best_societies.csv` | the box plots' marks (explained above): each society against the best one |

**What is tested.** Only the box plots' marks, on each training run's mean over the steps (5 per society), never on the {days} steps, which aren't
independent. They were added after the results had been seen. M1-M4 are among living agents, so a society can be best on M2 here because its
weakest agents died early: check its survival first.

**Read the box plots with care.** A box spans the steps of an episode, so its height is mostly how much a metric grows from the first step to the last.
It isn't the variation between episodes (that is `{episode_folder}/`'s boxes) or between runs (the dots). Each step weighs the same, though late ones
have fewer episodes and only survivors.

## Checks

`checks.csv` lists every check and its result. No metric is missing anywhere.
"""


def analyse(path, analysis=None, out=None, workers=1, margin=msa.EQUIVALENCE_MARGIN, plots=True, log=print):
    folder = msa.experiment_folder(path)
    analysis = analysis or msa.analysis_folder(folder)
    out = out or os.path.join(folder, "analysis", FOLDER)
    if os.path.commonpath([os.path.abspath(out), os.path.abspath(analysis)]) == os.path.abspath(analysis) and os.path.basename(analysis) == msa.FIRST_ANALYSIS:
        raise ValueError("the second analysis is written next to the first one, never into it")
    current, inputs = read_first_analysis(analysis)
    chosen = msa.chosen_priene(current["selection"])
    tied = {c: p for c, p in chosen.items() if len(p) != 1}
    if tied:
        raise ValueError(f"the tables compare with one PriENE per condition, but the choice is tied in {tied}")
    priene = {c: p[0] for c, p in chosen.items()}
    aggregations = [a for a in AGGREGATIONS if a in set(current["selection"]["aggregation"])]
    tables = collect(folder, workers)
    facts = tables["facts"]
    num_agents, days = int(facts["expected_agents"].max()), int(facts["max_days"].max())
    log(f"read {len(facts)} runs")
    tables["episodes"][M6] = (tables["episodes"][LEAST_DAYS_ALIVE] >= days).astype(float)

    # agent_step_mean
    step_out = os.path.join(out, STEP_FOLDER)
    os.makedirs(step_out, exist_ok=True)
    means = agent_step_means(tables["sums"], CELL)
    step_table, by_seed = agent_step_metrics(tables["sums"], num_agents)
    m5, m5_by_seed = living_agents(tables["sums"], facts.set_index(RUN)["episodes"], days)
    per_episode = msa.trajectories(tables["days"]).rename(columns={"mean": "value"})
    for name, table in [("agent_step_means", means), ("agent_step_means_by_seed", agent_step_means(tables["sums"], RUN)), ("step_metrics", step_table),
                        ("step_metrics_by_seed", by_seed), ("m5_by_step", m5), ("m5_by_step_by_seed", m5_by_seed),
                        ("survivorship", survivorship(means, m5, num_agents)), ("order_comparison", compare_orders(step_table, per_episode))]:
        table.to_csv(os.path.join(step_out, f"{name}.csv"), index=False)
    step_means, step_means_by_seed = step_metric_means(tables["days"], per_episode, tables["episodes"], days)
    m6 = step_means[step_means["metric"] == M6]
    m6[CELL + ["day", "value", "sd"]].to_csv(os.path.join(step_out, "m6_by_step.csv"), index=False)
    step_means_by_seed[step_means_by_seed["metric"] == M6][RUN + ["day", "value"]].to_csv(os.path.join(step_out, "m6_by_step_by_seed.csv"), index=False)

    # episode_mean
    episode_out = os.path.join(out, EPISODE_FOLDER)
    os.makedirs(os.path.join(episode_out, "latex"), exist_ok=True)
    added = {name: added_results(tables["episodes"], metrics, aggregations, chosen, margin) for name, metrics in [("health", HEALTH_METRICS), ("m6", [M6])]}
    for prefix, results in added.items():
        for name, table in results.items():
            table.to_csv(os.path.join(episode_out, f"{prefix}_{name}.csv"), index=False)
    run_means = pd.concat([current["per_seed"]] + [results["per_seed"] for results in added.values()], ignore_index=True)
    changes, ranks = selection_with_health(run_means, aggregations, chosen)
    changes.to_csv(os.path.join(episode_out, "selection_with_health.csv"), index=False)
    ranks.to_csv(os.path.join(episode_out, "selection_with_health_ranks.csv"), index=False)
    long = pd.concat([msa.location_long(current["episodes"], harvest.METRICS), msa.location_long(tables["episodes"], HEALTH_METRICS + [M6])], ignore_index=True)
    contrasts = {name: pd.concat([current[name]] + [results[name] for results in added.values()], ignore_index=True) for name in ["aggregation_contrasts", "priene_contrasts"]}
    comparisons = {}
    for name, columns, source, family, title in [
            ("table_a_aggregations", aggregations, "aggregation_contrasts", FAMILY_A, "The aggregations against each other."),
            ("table_b_priene_vs_principles", [msa.PRIENE] + PRINCIPLES, "priene_contrasts", FAMILY_B, "The selected PriENE against the individual principles.")]:
        table = comparisons[name] = comparison(long, contrasts[source], columns, priene)
        note = footnote(family)
        table.to_csv(os.path.join(episode_out, f"{name}_long.csv"), index=False)
        #the note is the csv's last line, in its first column
        wide = wide_table(table)
        pd.concat([wide, pd.DataFrame([{"test_condition": f"Note: {note}"}])], ignore_index=True).to_csv(os.path.join(episode_out, f"{name}.csv"), index=False)
        with open(os.path.join(episode_out, f"{name}.html"), "w") as file:
            file.write(table_html(table, title, note))
        for condition in table["test_condition"].unique():
            with open(os.path.join(episode_out, "latex", f"{name}_{condition}.tex"), "w") as file:
                file.write(table_latex(table, condition, title, note))

    # step_metric_mean
    step_metric_out = os.path.join(out, STEP_METRIC_FOLDER)
    os.makedirs(step_metric_out, exist_ok=True)
    step_means.to_csv(os.path.join(step_metric_out, "step_metrics.csv"), index=False)
    step_means_by_seed.to_csv(os.path.join(step_metric_out, "step_metrics_by_seed.csv"), index=False)
    #the box plots' dots and marks: each run's mean over the steps, and (both folders) each society against the best
    step_run_means = step_means_by_seed.groupby(RUN + ["metric"])["value"].mean().rename("mean").reset_index()
    episode_best, step_best = best_societies(run_means[run_means["metric"].isin(TABLE_METRICS)]), best_societies(step_run_means)
    episode_best.to_csv(os.path.join(episode_out, "best_societies.csv"), index=False)
    step_best.to_csv(os.path.join(step_metric_out, "best_societies.csv"), index=False)

    checks = pd.concat([check_table(tables, means, step_table, m5, recomputed_differences(tables["episodes"], analysis),
                                    trajectories_difference(per_episode, analysis), long, num_agents),
                        step_metric_checks(step_means, step_means_by_seed, tables["episodes"], days)], ignore_index=True)
    checks.to_csv(os.path.join(out, "checks.csv"), index=False)
    failed = checks[~checks["passed"]]
    if len(failed):
        raise AssertionError(f"checks failed: {'; '.join(failed['check'] + ' (' + failed['detail'] + ')')}")
    log("tables written; every check passed")
    if plots:
        log("drawing the figures")
        band = "Band: +/- 1 SD across training seeds, centred on the line (not a confidence interval)."
        survival, m6_note = {M5: m5, M6: m6}, "M6: the share of all episodes with every agent still alive."
        line_figures(step_out, step_table, survival, days, f"Each agent's mean over every episode (all seeds) in which it was alive at the step, then the metric "
                     f"across the agents. Dead agents are left out, so late steps describe survivors; M5 counts ended episodes as 0. {m6_note}\n{band} "
                     "A seed is left out of the band at steps where one of its agents is never alive, so a band can narrow suddenly.",
                     "each agent's mean at every step, then the metrics")
        box_figures(episode_out, long, run_means, priene, episode_best, caption=f"{BOX_CAPTION} {M6_CAPTION}")
        line_figures(step_metric_out, step_means[~step_means["metric"].isin([M5, M6])], {m: step_means[step_means["metric"] == m] for m in [M5, M6]}, days, "The metric among the living agents of each episode at each step, then "
                     "its mean over the episodes still running and over seeds, so late steps describe survivors. M5: the share of episodes whose last day "
                     f"is the step or later. {m6_note}\n{band}", "the metrics in each episode at every step, then their mean", "share of episodes still running")
        box_figures(step_metric_out, step_means.dropna(subset=["value"]), step_run_means, priene, step_best, STEP_VARIABLES, "step",
                    f"Box: the {days} steps' values, each the mean over episodes and seeds, so its height is change over the episode, not variation between "
                    "episodes or runs.\nDots: each training run's mean over the steps, used for the significance tests.",
                    "the metrics' means at each step", "share of episodes still running")
    with open(os.path.join(out, "README.md"), "w") as file:
        file.write(README.format(analysis=os.path.relpath(analysis, out) + "/", runs=len(facts), conditions=facts["test_condition"].nunique(),
                                 societies=facts["society"].nunique(), seeds=facts["training_seed"].nunique(), episodes=int(facts["episodes"].max()),
                                 days=days, agents=num_agents, step_folder=STEP_FOLDER, episode_folder=EPISODE_FOLDER, step_metric_folder=STEP_METRIC_FOLDER,
                                 marks=MARK_CAPTION, caption=BOX_CAPTION, note_a=footnote(FAMILY_A), family_b=FAMILY_B,
                                 priene=", ".join(f"{c}: {p}" for c, p in priene.items() if c != msa.ALL_CONDITIONS)))
    arguments = {"experiment": path, "analysis": analysis, "out": out, "workers": workers, "equivalence_margin": margin, "plots": plots,
                 "aggregations": aggregations, "principles": PRINCIPLES, "priene": priene}
    record = msa.provenance(folder, out, arguments, [STEP_FOLDER, EPISODE_FOLDER, STEP_METRIC_FOLDER])
    #what was reused: the first analysis's outputs (the test reports behind them are record["inputs"])
    trajectories = os.path.join(msa.location_folder(analysis, "step_mean"), "trajectories.csv")
    reused = list(inputs.values()) + ([trajectories] if os.path.exists(trajectories) else [])
    record["analysis_inputs"] = {os.path.relpath(p, folder): msa.file_sha256(p) for p in reused}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(record, file, indent=2)
    if record["uncommitted_changes"]:
        log("WARNING: the analysis code has uncommitted changes (recorded in provenance.json)")
    log(f"analysis written to {out}")
    return {"out": out, "checks": checks, "step_metrics": step_table, "per_episode": per_episode, "step_means": step_means, "m5": m5, "health": added["health"], "m6": added["m6"], "selection": changes,
            "comparisons": comparisons, "run_means": run_means}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder or its experiment file (as multiseed_analysis takes)")
    parser.add_argument("--analysis", help="The first analysis's folder to read (default <experiment folder>/analysis/analysis_1, or analysis/ "
                                           "if it has none)")
    parser.add_argument("--out", help=f"Where to write (default <experiment folder>/analysis/{FOLDER}; never into the first analysis)")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="Processes reading the test runs' reports")
    parser.add_argument("--equivalence-margin", type=float, default=msa.EQUIVALENCE_MARGIN, help="As multiseed_analysis's, for health's tests")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    analyse(args.experiment, args.analysis, args.out, args.workers, args.equivalence_margin, not args.no_plots)


if __name__ == "__main__":
    main()
