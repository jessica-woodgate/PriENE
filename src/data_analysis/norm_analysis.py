"""
The norm analysis of an experiment in any environment (docs/norms_analysis.md, Steps 4-7): which norms its societies' test runs develop,
how fast, what they say, and how they go with the outcomes. Described, never tested.

    python -m src.data_analysis.norm_analysis runs/harvest/harvest_norms_final \\
        --antecedent runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v2_plus_distance_to_berry/antecedent.json

writes into <experiment folder>/analysis/analysis_norms/:
    episodes.csv -- every test episode's norm metrics, outcomes and episode report columns
    per_seed.csv -- each run's value of each: the mean over its episodes (cooperative_proportion: a ratio of sums over the run)
    across_seeds.csv -- each society's mean of its run means, with the sd and 95% intervals (t and bootstrap) across training seeds
    norm_consistency.csv -- in how many training seeds one society's run mean of a norm metric was higher than another's
    emergence_curves.csv, emergence_curves_across_seeds.csv, emergence_medians.csv, emergence_summary.csv, emergence/ -- Step 5
    norms.csv, norms_by_run.csv -- each norm's content, by society and by run (Step 6)
    norm_classes.csv, norm_classes_by_seed.csv -- with --antecedent: the cooperative norms conditioned on need (Step 6)
    norm_outcomes.csv, norm_outcomes/ -- how the norm metrics go with the outcomes over runs: association, not cause (Step 7)
    norm_outcome_episodes.csv, norm_outcome_episodes_by_society.csv -- episodes with and without a need-based cooperative norm (Step 7)
    boxplots/, summary.md, provenance.json
The environment (src/data_analysis/environments/) is found from the runs' reports, and says which norms are cooperative, which antecedent
features say someone is in need, and which outcomes are linked with the norms.
"""
import argparse
import json
import os

import pandas as pd

from src.data_analysis import environments
from src.data_analysis.shared import loading, norm_plots, norms
from src.data_analysis.shared.loading import ID_COLUMNS
from src.data_analysis.shared.provenance import FILE, checksums, file_sha256, provenance
from src.data_analysis.shared.statistics import across_seeds, long_table, per_seed
from src.data_analysis.shared.tables import markdown_table

FOLDER = "analysis_norms"


def need_classifier(antecedent):
    """The need-based classifier (norms.NeedClassifier) of an antecedent artefact, with the need features of the environment it names;
    None without one. An artefact for an environment with no analysis module is refused"""
    if antecedent is None:
        return None
    with open(antecedent) as file:
        record = json.load(file)
    environment = environments.by_name(record.get("environment"))
    if environment is None:
        raise ValueError(f"{antecedent} is for environment {record.get('environment')!r}, which has no analysis module "
                         f"({', '.join(e.NAME for e in environments.ENVIRONMENTS)})")
    return norms.NeedClassifier(record, environment.NEED_FEATURES)


def episode_tables(run):
    """What loading.collect reads of each run: its test episodes' metrics; None without an episode report"""
    table = loading.episode_metrics(run)
    return None if table is None else {"episodes": table}


def described_metrics(episodes):
    """The episode table's metrics: main, descriptive and the episode report's, but not those whose run value isn't a mean over episodes
    (environments.RUN_LEVEL_METRICS: each episode's cooperative proportion is in episodes.csv, and the run's is norms'
    run_cooperative_proportion)"""
    known = set(environments.MAIN_METRICS) | set(environments.DESCRIPTIVE_METRICS)
    return [c for c in episodes.columns if (c in known or c.startswith("episode_")) and c not in environments.RUN_LEVEL_METRICS]


def run_values(episodes, long):
    """per_seed.csv: each run's mean of each metric (statistics.per_seed), and its cooperative proportion, a ratio of sums"""
    described = per_seed(long)
    proportion = norms.run_cooperative_proportion(episodes)
    if len(proportion):
        described = (pd.concat([described, proportion], ignore_index=True)
                     .sort_values(["test_condition", "metric", "society", "training_seed"], ignore_index=True))
    return described


def descriptive_summary(levels):
    """Markdown lines: per condition, a table of each society's descriptive metrics other than the norms' (e.g. harvest's throws and
    sanctions): the mean of its run means, with the sd across runs"""
    own = [m for m in environments.DESCRIPTIVE_METRICS if m not in norms.NORM_METRICS]
    described = levels[levels["metric"].isin(own)]
    if described.empty:
        return []
    metrics = [m for m in own if m in set(described["metric"])]
    lines = ["", "## Descriptive results (not tested)", "",
             "Each society's mean of its run means (sd across runs in brackets). These describe how the societies behave; they aren't "
             "tested, so differences here are not findings. throws_per_agent and throws_at_dead_per_agent count per agent per episode; "
             "the rest are shares.", ""]
    cell = lambda row: f"{row['mean']:.3f} ({row['sd']:.3f})" if pd.notna(row["sd"]) else f"{row['mean']:.3f}"
    for condition, group in described.groupby("test_condition"):
        table = (group.assign(cell=group.apply(cell, axis=1)).pivot(index="society", columns="metric", values="cell")
                 .reindex(columns=metrics).fillna("").rename_axis(columns=None))
        lines += [f"### {condition}", "", *markdown_table(table).split("\n"), ""]
    return lines


def emergence(episodes, write, plots, out):
    """Step 5: the emergence curves' tables and figures; returns emergence_summary (None if no run recorded when its norms emerged)"""
    curves = norms.emergence_curves(episodes)
    if not len(curves):
        return None
    across, medians = norms.emergence_across_seeds(curves), norms.emergence_medians(curves)
    summary = norms.emergence_summary(medians)
    write(curves, "emergence_curves")
    write(across, "emergence_curves_across_seeds")
    write(medians, "emergence_medians")
    write(summary, "emergence_summary")
    if plots:
        norm_plots.emergence_plots(across, out)
    return summary


def outcomes(environment, episodes, seed_means, content, classes, write, plots, out):
    """Step 7: how the norm metrics go with the environment's NORM_OUTCOMES, over runs and within them; returns the correlations"""
    wide = norms.run_level_table(seed_means, classes["by_seed"] if classes else None)
    correlations = norms.norm_outcome_correlations(wide, environment.NORM_OUTCOMES)
    write(correlations, "norm_outcomes")
    if plots and len(correlations):
        norm_plots.norm_outcome_plots(wide, correlations, environment.NORM_OUTCOMES, out)
    #the episodes are split by whether a need-based cooperative norm emerged, if the norms were classified, else by whether any did
    group_metric = "any_cooperative"
    if len(content["episodes"]):
        episodes = episodes.merge(content["episodes"], on=ID_COLUMNS, how="left")
        group_metric = "need_based_emerged"
    if group_metric in episodes:
        by_run, by_society = norms.episode_comparison(episodes, group_metric, [environment.NORM_OUTCOMES[k] for k in norms.EPISODE_OUTCOMES],
                                                      environment.EPISODE_LENGTH)
        write(by_run, "norm_outcome_episodes")
        write(by_society, "norm_outcome_episodes_by_society")
    return correlations


def analyse(path, out=None, antecedent=None, workers=1, bootstrap_reps=10000, plots=True, log=print):
    """
    The whole analysis (the module's docstring has the files written), of the experiment at path (its folder or its file)
    antecedent -- the antecedent artefact (antecedent.json) the runs' norms config named, to classify cooperative norms by whether they
        are conditioned on need; without it they aren't classified
    """
    folder = loading.experiment_folder(path)
    expected = None if os.path.isdir(path) else loading.expected_test_runs(path, folder)
    classifier = need_classifier(antecedent)
    environment = loading.experiment_environment(folder)
    out = out or os.path.join(folder, "analysis", FOLDER)
    episodes = loading.collect(folder, episode_tables, workers, expected, log)["episodes"]
    log(f"read {episodes['run'].nunique()} runs of {environment.NAME}")
    os.makedirs(out, exist_ok=True)
    write = lambda table, name: table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    write(episodes, "episodes")
    long = long_table(episodes, described_metrics(episodes))
    seed_means = run_values(episodes, long)
    write(seed_means, "per_seed")
    levels = across_seeds(seed_means, bootstrap_reps)
    write(levels, "across_seeds")
    described = seed_means[seed_means["metric"].isin(norms.NORM_METRICS)]
    consistency = norms.norm_consistency(described)
    write(consistency, "norm_consistency")
    timing = emergence(episodes, write, plots, out)
    # Step 6: the norms' content, and their need-based classes
    content = norms.norm_content(loading.norm_runs(folder), classifier)
    by_society = norms.norms_across_seeds(content)
    write(by_society, "norms")
    write(content["by_run"], "norms_by_run")
    classes = None
    if classifier is not None and classifier.need is not None:
        classes = norms.norm_classes(content)
        write(classes["classes"], "norm_classes")
        write(classes["by_seed"], "norm_classes_by_seed")
    correlations = outcomes(environment, episodes, seed_means, content, classes, write, plots, out)
    if plots:
        norm_plots.norm_box_plots(long, described, out)
    seeds = content["runs"].groupby(["test_condition", "society"]).size().to_dict() if len(content["runs"]) else {}
    lines = norms.summary_lines(levels[levels["metric"].isin(norms.NORM_METRICS)], consistency, by_society, timing,
                                classes["classes"] if classes else None, classifier.need_feature if classifier is not None else None,
                                correlations, seeds)
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write("\n".join([f"# Norms: {os.path.basename(folder)}", ""] + lines + descriptive_summary(levels)) + "\n")
    arguments = {"experiment": path, "out": out, "antecedent": antecedent, "antecedent_sha256": file_sha256(antecedent) if antecedent else None,
                 "bootstrap_reps": bootstrap_reps, "plots": plots, "environment": environment.NAME}
    record = provenance(out, arguments, checksums(loading.test_reports(folder), folder), ["emergence", "norm_outcomes", "boxplots"])
    with open(os.path.join(out, FILE), "w") as file:
        json.dump(record, file, indent=2)
    if record["uncommitted_changes"]:
        log("WARNING: the analysis code has uncommitted changes (recorded in provenance.json): commit them and rerun for the paper")
    log(f"norm analysis written to {out}")
    return {"out": out, "episodes": episodes, "per_seed": seed_means, "across_seeds": levels, "norms": by_society, "classes": classes,
            "correlations": correlations}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder or its experiment file")
    parser.add_argument("--out", help=f"Where to write (default <experiment folder>/analysis/{FOLDER})")
    parser.add_argument("--antecedent", help="The antecedent artefact (antecedent.json) the runs' norms config named: cooperative norms are "
                                             "classified by whether they are conditioned on need; without it they aren't")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Processes reading the test runs' reports")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples of the seeds")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    analyse(args.experiment, args.out, args.antecedent, args.workers, args.bootstrap, not args.no_plots)


if __name__ == "__main__":
    main()
