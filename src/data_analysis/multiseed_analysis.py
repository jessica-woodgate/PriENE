"""
The analysis of a multi-seed experiment (docs/data_analysis.md): what happens in its societies at each step, what each test episode comes to,
which aggregation is PriENE, and how PriENE compares with the individual principles.

    python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_final.yaml

reads the experiment's test runs' reports and writes into <experiment folder>/analysis/analysis_2/ (its README.md says what every file is):
    analysis_agent_step_mean/ -- at each step, each agent's mean over the episodes it is alive in, then M1-M4 across the agents' means,
        and M5, the mean number of agents alive
    analysis_episode_mean/ -- each test episode's metrics: PriENE's choice (selection.csv), the tests, two comparison tables, box plots
    analysis_step_metric_mean/ -- M1-M4 in each episode at each step, averaged over episodes and seeds (the other order), and M5, the
        share of episodes whose last day is that step or later: line graphs, and box plots of the steps' values
    README.md, checks.csv, provenance.json

PriENE is the aggregation with the most Borda points over the environment's SELECTION_METRICS, in each condition (shared/selection.py). Every
test is on the training runs' means (shared/statistics.py).

The environment (src/data_analysis/environments/) is found from the runs' reports, and must have main metrics: Harvest has; Fruit Market and
Commons Harvest have none yet, so their experiments have only the norm analysis (norm_analysis.py). The paper's tables and figures are
made from this analysis's results by paper_outputs.py.
"""
import argparse
import json
import os

import pandas as pd

from src.data_analysis import environments
from src.data_analysis.shared import loading, plotting, step_metrics as sm
from src.data_analysis.shared.loading import CELL, ID_COLUMNS, RUN
from src.data_analysis.shared.provenance import FILE, checksums, provenance
from src.data_analysis.shared.selection import chosen_priene, mark_priene, selection_everywhere
from src.data_analysis.shared.societies import AGGREGATIONS, PRIENE, PRINCIPLES
from src.data_analysis.shared.statistics import ALL_CONDITIONS, EQUIVALENCE_MARGIN, long_table, per_seed, society_tests
from src.data_analysis.shared.step_metrics import LEAST_DAYS_ALIVE, M5, M6
from src.data_analysis.shared.tables import FAMILY_A, FAMILY_B, comparison, footnote, table_html, table_latex, wide_table
from src.run_record import read_run_record

FOLDER = "analysis_2"
STEP_FOLDER, EPISODE_FOLDER, STEP_METRIC_FOLDER = "analysis_agent_step_mean", "analysis_episode_mean", "analysis_step_metric_mean"
README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "multiseed_analysis_readme.md")
M6_CAPTION = "M6: a bar, the share of all episodes in which every agent is alive on the last day."
BAND = "Band: +/- 1 SD across training seeds, centred on the line (not a confidence interval)."


def analysis_folder(folder):
    """Where an experiment's analysis is"""
    return os.path.join(folder, "analysis", FOLDER)


# ── reading the runs ────────────────────────────────────────────

def experiment_environment(folder):
    """The experiment's environment, refused if it has no main metrics"""
    environment = loading.experiment_environment(folder)
    if not environment.MAIN_METRICS:
        raise ValueError(f"{environment.NAME} has no main metrics yet (src/data_analysis/environments/{environment.NAME}.py), so there is nothing "
                         "to test or to choose PriENE on: norm_analysis analyses its norms")
    return environment


def run_tables(run):
    """
    What loading.collect reads of each run, its agent report read in one process and only these kept: sums (step_metrics.step_sums), days
    (each day's mean over episodes of the per-episode step metrics: the environment's step_days), episodes (its episode_metrics, with
    its extra variables') and facts (for the checks). None without an agent report
    """
    results, _ = loading.test_results(run)
    environment = None if results is None else environments.norm_environment(results)
    paths = [] if environment is None else loading.run_reports(run, environment.AGENT_REPORTS)
    if not paths:
        return None
    extra, config = list(environment.EXTRA_VARIABLES), read_run_record(run)["configuration"]
    steps = environment.step_values(environment.read_agent_report(paths[0], extra), extra)
    episodes = environment.episode_metrics(paths[0], extra)
    facts = {"episodes": steps["episode"].nunique(), "agents": steps["agent_id"].nunique(), "last_day": int(steps["day"].max()),
             "fewest_agents": int(steps.groupby("episode")["agent_id"].nunique().min()), "missing_values": int(steps.isna().sum().sum()),
             "expected_episodes": config.get("max_episodes"), "expected_agents": config.get("num_agents"), "max_days": config.get("max_days")}
    return {"sums": sm.step_sums(steps, environment), "days": environment.step_days(environment.step_metrics(steps, extra), extra),
            "episodes": episodes[["episode"] + environment.MAIN_METRICS + environment.EXTRA_METRICS], "facts": pd.DataFrame([facts])}


# ── each episode's metrics: PriENE and the tests ────────────────

def metric_groups(environment):
    """{the prefix of their files: metrics}: the main metrics, the extra variables' (if there are any) and M6. Which of them choose PriENE is
    the environment's SELECTION_METRICS"""
    groups = {"": environment.MAIN_METRICS, "health_": environment.EXTRA_METRICS, "m6_": [M6]}
    return {prefix: metrics for prefix, metrics in groups.items() if metrics}


def tested(episodes, metrics, aggregations, margin):
    """Metrics' run means and tests: {"episodes", "per_seed", "contrasts", "aggregation_contrasts", "across_conditions"}"""
    run_means = per_seed(long_table(episodes, metrics))
    return {"episodes": episodes[ID_COLUMNS + metrics + ["run"]], "per_seed": run_means, **society_tests(run_means, aggregations, margin)}


def with_priene(results, chosen):
    """tested's tables with PriENE's rows of the contrasts marked (contrasts' column priene), and on their own (priene_contrasts)"""
    marked = mark_priene(results["contrasts"], chosen)
    return {**results, "contrasts": marked, "priene_contrasts": marked[marked["priene"]].drop(columns="priene")}


def single_priene(chosen):
    """{condition: its PriENE}, refused if a choice is tied after every tie-break"""
    tied = {condition: names for condition, names in chosen.items() if len(names) != 1}
    if tied:
        raise ValueError(f"the tables compare with one PriENE per condition, but the choice is tied in {tied}")
    return {condition: names[0] for condition, names in chosen.items()}


def selection_with_health(run_means, aggregations, chosen, environment):
    """Which aggregation the rule would choose with the extra variables' metrics added to its own: a report only, used nowhere"""
    table = selection_everywhere(run_means, aggregations, environment.SELECTION_METRICS + environment.EXTRA_METRICS)
    return pd.DataFrame([{"test_condition": c, "priene": "/".join(chosen[c]), "priene_with_health": "/".join(a), "changes": a != chosen[c]}
                         for c, a in chosen_priene(table).items()]), table


def write_comparisons(out, long, contrasts, priene, aggregations, principles, metrics, seeds):
    """Tables A and B (tables.comparison), each as .csv, _long.csv, .html and latex/; returns them"""
    written = {}
    for name, columns, source, family, title in [
            ("table_a_aggregations", aggregations, "aggregation_contrasts", FAMILY_A.format(pairs=len(aggregations) * (len(aggregations) - 1) // 2),
             "The aggregations against each other."),
            ("table_b_priene_vs_principles", [PRIENE] + principles, "priene_contrasts", FAMILY_B.format(pairs=len(aggregations) * len(principles)),
             "The selected PriENE against the individual principles.")]:
        table = written[name] = comparison(long, contrasts[source], columns, priene, metrics)
        note = footnote(family, seeds)
        table.to_csv(os.path.join(out, f"{name}_long.csv"), index=False)
        #the note is the csv's last line, in its first column
        pd.concat([wide_table(table), pd.DataFrame([{"test_condition": f"Note: {note}"}])], ignore_index=True).to_csv(os.path.join(out, f"{name}.csv"),
                                                                                                                index=False)
        with open(os.path.join(out, f"{name}.html"), "w") as file:
            file.write(table_html(table, title, note))
        for condition in table["test_condition"].unique():
            with open(os.path.join(out, "latex", f"{name}_{condition}.tex"), "w") as file:
                file.write(table_latex(table, condition, title, note))
    return written


# ── the checks ──────────────────────────────────────────────────

def check_table(tables, means, step_table, m5, long, num_agents, environment):
    """The sanity checks of the runs and their metrics, one row each (check, passed, detail)"""
    facts = tables["facts"]
    runs_per_cell = facts.groupby(CELL).size()
    fewest = int(means["n"].min())
    #a variable summed over the steps has the same total whichever way it is made
    by_step, by_episode = tables["sums"].groupby(RUN).sum(numeric_only=True), tables["episodes"].groupby(RUN).sum(numeric_only=True)
    totals = max(float((by_step[v] / by_episode[f"M4_total_{v}"] - 1).abs().max()) for v in environment.SUMMED_VARIABLES)
    return sm.check_rows([
        ("every run has the episodes its record says", (facts["episodes"] == facts["expected_episodes"]).all(), f"{sorted(facts['episodes'].unique())} episodes in {len(facts)} runs"),
        ("every episode has the agents the run's record says", (facts["agents"].eq(facts["expected_agents"]) & facts["fewest_agents"].eq(facts["expected_agents"])).all(), f"{sorted(facts['agents'].unique())} agents"),
        ("no episode is longer than the run's days", (facts["last_day"] <= facts["max_days"]).all(), f"last day {facts['last_day'].max()}"),
        ("every society has the same number of runs in every condition", runs_per_cell.nunique() == 1, f"{sorted(runs_per_cell.unique())} runs per society and condition"),
        ("no missing value in the agent reports' columns used", (facts["missing_values"] == 0).all(), ""),
        ("every plotted step mean has every agent, each alive in at least one episode", (step_table["agents"] == num_agents).all() and fewest > 0, f"fewest episodes behind an agent's mean: {fewest}"),
        ("no missing step metric (agents' means first)", step_table["value"].notna().all(), ""),
        ("no missing episode metric", long["value"].notna().all(), f"{len(long)} values"),
        ("M5 per step never rises and is at most the number of agents", (m5.sort_values("day").groupby(CELL)["value"].diff().fillna(0) <= 1e-12).all() and m5["value"].max() <= num_agents, ""),
        ("the steps' values add up to the episodes' totals, in every run", totals < 1e-9, f"largest relative difference {totals:g}, of {', '.join(environment.SUMMED_VARIABLES)}")])


# ── the whole analysis ──────────────────────────────────────────

def _writer(out):
    os.makedirs(out, exist_ok=True)
    return lambda table, name: table.to_csv(os.path.join(out, f"{name}.csv"), index=False)


def analyse(path, out=None, workers=1, margin=EQUIVALENCE_MARGIN, plots=True, log=print):
    """The whole analysis of the experiment at path (its folder or its file); margin: the equivalence margin, in within-run sds of an episode"""
    folder = loading.experiment_folder(path)
    expected = None if os.path.isdir(path) else loading.expected_test_runs(path, folder)
    out = out or analysis_folder(folder)
    environment = experiment_environment(folder)
    tables = loading.collect(folder, run_tables, workers, expected, log)
    facts, episodes = tables["facts"], tables["episodes"]
    num_agents, days, seeds = int(facts["expected_agents"].max()), int(facts["max_days"].max()), facts["training_seed"].nunique()
    societies = set(facts["society"])
    aggregations, principles = [a for a in AGGREGATIONS if a in societies], [p for p in PRINCIPLES if p in societies]
    if len(aggregations) < 2 or not principles:
        raise ValueError(f"PriENE is chosen among aggregations and compared with principles, but the societies are {', '.join(sorted(societies))}")
    log(f"read {len(facts)} runs of {environment.NAME}")
    episodes[M6] = (episodes[LEAST_DAYS_ALIVE] >= days).astype(float)

    # each episode's metrics: PriENE, the tests and the tables
    episode_out = os.path.join(out, EPISODE_FOLDER)
    write = _writer(episode_out)
    os.makedirs(os.path.join(episode_out, "latex"), exist_ok=True)
    groups = {prefix: tested(episodes, metrics, aggregations, margin) for prefix, metrics in metric_groups(environment).items()}
    run_means = pd.concat([group["per_seed"] for group in groups.values()], ignore_index=True)
    choice = selection_everywhere(run_means, aggregations, environment.SELECTION_METRICS)
    write(choice, "selection")
    chosen = chosen_priene(choice)
    priene = single_priene(chosen)
    groups = {prefix: with_priene(group, chosen) for prefix, group in groups.items()}
    for prefix, group in groups.items():
        for name, table in group.items():
            write(table, f"{prefix}{name}")
    changes, ranks = selection_with_health(run_means, aggregations, chosen, environment)
    write(changes, "selection_with_health")
    write(ranks, "selection_with_health_ranks")
    long = long_table(episodes, [metric for metrics in metric_groups(environment).values() for metric in metrics])
    contrasts = {name: pd.concat([group[name] for group in groups.values()], ignore_index=True) for name in ["aggregation_contrasts", "priene_contrasts"]}
    table_metrics = environment.TABLE_METRICS + [M5, M6]
    comparisons = write_comparisons(episode_out, long, contrasts, priene, aggregations, principles, table_metrics, seeds)

    # each agent's mean at every step, then the metrics
    step_out = os.path.join(out, STEP_FOLDER)
    write = _writer(step_out)
    means = sm.agent_step_means(tables["sums"], CELL, environment)
    step_table, by_seed = sm.agent_step_metrics(tables["sums"], num_agents, environment)
    m5, m5_by_seed = sm.living_agents(tables["sums"], facts.set_index(RUN)["episodes"], days)
    per_episode = sm.trajectories(tables["days"])
    step_means, step_means_by_seed = sm.step_metric_means(tables["days"], per_episode, episodes, days)
    m6 = step_means[step_means["metric"] == M6]
    for name, table in [("agent_step_means", means), ("agent_step_means_by_seed", sm.agent_step_means(tables["sums"], RUN, environment)),
                        ("step_metrics", step_table), ("step_metrics_by_seed", by_seed), ("m5_by_step", m5), ("m5_by_step_by_seed", m5_by_seed),
                        ("m6_by_step", m6[CELL + ["day", "value", "sd"]]),
                        ("m6_by_step_by_seed", step_means_by_seed[step_means_by_seed["metric"] == M6][RUN + ["day", "value"]]),
                        ("survivorship", sm.survivorship(means, m5, num_agents)), ("order_comparison", sm.compare_orders(step_table, per_episode))]:
        write(table, name)

    # the metrics in each episode at every step, then their mean
    step_metric_out = os.path.join(out, STEP_METRIC_FOLDER)
    write = _writer(step_metric_out)
    write(step_means, "step_metrics")
    write(step_means_by_seed, "step_metrics_by_seed")
    #the box plots' dots and marks: each run's mean over the steps, and (both folders) each society against the best
    step_run_means = step_means_by_seed.groupby(RUN + ["metric"])["value"].mean().rename("mean").reset_index()
    episode_best, step_best = plotting.best_societies(run_means[run_means["metric"].isin(table_metrics)]), plotting.best_societies(step_run_means)
    write(step_best, "best_societies")
    _writer(episode_out)(episode_best, "best_societies")

    checks = pd.concat([check_table(tables, means, step_table, m5, long, num_agents, environment),
                        sm.step_metric_checks(STEP_METRIC_FOLDER, step_means, step_means_by_seed, episodes, days, environment)], ignore_index=True)
    _writer(out)(checks, "checks")
    failed = checks[~checks["passed"]]
    if len(failed):
        raise AssertionError(f"checks failed: {'; '.join(failed['check'] + ' (' + failed['detail'] + ')')}")
    log("tables written; every check passed")

    if plots:
        log("drawing the figures")
        m6_note = "M6: the share of all episodes with every agent still alive."
        plotting.line_figures(
            environment, step_out, step_table, {M5: m5, M6: m6}, days,
            "Each agent's mean over every episode (all seeds) in which it was alive at the step, then the metric across the agents. Dead agents are "
            f"left out, so late steps describe survivors; M5 counts ended episodes as 0. {m6_note}\n{BAND} A seed is left out of the band at steps "
            "where one of its agents is never alive, so a band can narrow suddenly.", "each agent's mean at every step, then the metrics")
        plotting.box_figures(environment, episode_out, long, run_means, priene, episode_best, environment.SHEET_VARIABLES, "episode",
                             f"{plotting.BOX_CAPTION} {M6_CAPTION}", "each test episode's metrics", "episode length (days)")
        plotting.line_figures(
            environment, step_metric_out, step_means[~step_means["metric"].isin([M5, M6])], {m: step_means[step_means["metric"] == m] for m in [M5, M6]},
            days, "The metric among the living agents of each episode at each step, then its mean over the episodes still running and over seeds, so "
            f"late steps describe survivors. M5: the share of episodes whose last day is the step or later. {m6_note}\n{BAND}",
            "the metrics in each episode at every step, then their mean", "share of episodes still running", "_lines")
        plotting.box_figures(
            environment, step_metric_out, step_means.dropna(subset=["value"]), step_run_means, priene, step_best, sm.step_variables(environment), "step",
            f"Box: the {days} steps' values, each the mean over episodes and seeds, so its height is change over the episode, not variation between "
            "episodes or runs.\nDots: each training run's mean over the steps, used for the significance tests.",
            "the metrics' means at each step", "share of episodes still running", "_boxplots")

    pairs = len(aggregations) * (len(aggregations) - 1) // 2
    with open(README) as file:
        readme = file.read().format(
            runs=len(facts), conditions=facts["test_condition"].nunique(), societies=len(societies), seeds=seeds, episodes=int(facts["episodes"].max()),
            days=days, agents=num_agents, step_folder=STEP_FOLDER, episode_folder=EPISODE_FOLDER, step_metric_folder=STEP_METRIC_FOLDER,
            marks=plotting.MARK_CAPTION, caption=plotting.BOX_CAPTION, note_a=footnote(FAMILY_A.format(pairs=pairs), seeds),
            family_b=FAMILY_B.format(pairs=len(aggregations) * len(principles)), candidates=", ".join(aggregations), votes=len(environment.SELECTION_METRICS),
            voters=", ".join(environment.SELECTION_METRICS), most=len(aggregations) - 1,
            priene=", ".join(f"{c}: {p}" for c, p in priene.items() if c != ALL_CONDITIONS), overall=priene[ALL_CONDITIONS])
    with open(os.path.join(out, "README.md"), "w") as file:
        file.write(readme)
    arguments = {"experiment": path, "out": out, "workers": workers, "equivalence_margin": margin, "plots": plots, "environment": environment.NAME,
                 "selection_metrics": environment.SELECTION_METRICS, "aggregations": aggregations, "principles": principles, "priene": priene}
    record = provenance(out, arguments, checksums(loading.test_reports(folder), folder), [STEP_FOLDER, EPISODE_FOLDER, STEP_METRIC_FOLDER])
    with open(os.path.join(out, FILE), "w") as file:
        json.dump(record, file, indent=2)
    if record["uncommitted_changes"]:
        log("WARNING: the analysis code has uncommitted changes (recorded in provenance.json): commit them and rerun for the paper")
    log(f"analysis written to {out}")
    return {"out": out, "checks": checks, "selection": choice, "priene": priene, "groups": groups, "comparisons": comparisons, "run_means": run_means}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder (<output_root>/<name>) or its experiment file")
    parser.add_argument("--out", help=f"Where to write (default <experiment folder>/analysis/{FOLDER})")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="Processes reading the test runs' reports")
    parser.add_argument("--equivalence-margin", type=float, default=EQUIVALENCE_MARGIN,
                        help="Two societies are equivalent within +/- this many within-run sds of a single test episode")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    analyse(args.experiment, args.out, args.workers, args.equivalence_margin, not args.no_plots)


if __name__ == "__main__":
    main()
