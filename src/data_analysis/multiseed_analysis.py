"""
Analysis of a multi-seed experiment (src/experiments.py), with the training seed as the unit of replication:

    python -m src.data_analysis.multiseed_analysis runs/harvest/harvest_example        # an experiment's folder
    python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_example.yaml # or its file (which also says which runs are missing)
    python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_final.yaml   # the final experiments' file (src/final_runs.py)
    python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_final.yaml --aggregations veto optimist average majoritarian
        # the paper's analysis: PriENE chosen from these aggregations (docs/data_analysis.md, steps 0-4)

writes into <experiment folder>/analysis/, or its analysis_1/ if it has one (analysis_folder: harvest_final does, with a second analysis
in analysis_2/, descriptive_analysis.py). The steps are docs/data_analysis.md's, run once per way of computing the metrics (the
environment's CALCULATIONS: harvest's original agent_totals, step_mean, step_total, agent_mean, agent_p10, agent_mean_p10; --calculations
names some). Every calculation keeps MAIN_METRICS's names and recomputes only some of them; each result is written in one place:
    analysis_shared/ -- the metrics no calculation changes (harvest's M1, M2, M4 of days alive, M5, the norms), computed and tested once,
        with norms.csv and the learning curves; priene_<calculation>/: each calculation's PriENE's rows of the same tests
        (priene_contrasts.csv), with its tables and box plots, and the metrics that calculation doesn't compute itself
    analysis_<calculation>/ -- the calculation's own metrics (agents.csv in place of episodes.csv for an agent-level calculation, whose
        run value is a statistic of its agent-episodes, e.g. the 10th percentile), and its step 1 (selection.csv, PriENE chosen on its
        own metrics and the ones it takes from its base or the shared ones); trajectories/ and trajectories.csv for the per-step one
    summary.md, comparison.csv, priene_by_calculation.csv -- how PriENE and its verdicts change with the calculation (the comparison's
        two views: PriENE as each chose it, and held at the original's); checks.csv -- the calculations' checks, per run
    provenance.json -- the analysis's commit, package versions, arguments, and checksums of what it read and wrote
    analysis_legacy/ -- written by src/data_analysis/legacy_analysis.py, not this
Each location (analysis_shared/ and every analysis_<calculation>/) has these files, of its own metrics:
    episodes.csv -- step 0: one row per society x training seed x test condition x test episode, with every metric (the long table)
    per_seed.csv, per_seed.tex -- step 0: each society x seed x condition x metric (one trained run), its mean, median and sd over the
        test episodes. These run means are what every test uses: the unit of replication is the trained run
    across_seeds.csv -- each society x condition x metric, the mean, sd, 95% t-interval and bootstrap interval of the per-seed means
    selection.csv -- step 1 (--aggregations): per condition, and over all conditions (all_conditions), each aggregation's rank on each
        selection metric, its mean rank, which is chosen as PriENE, and in how many seeds on their own it would have been chosen; how a
        tie was broken (tie_break: none, rerank_round_<k>, standardized_advantage or unresolved), the aggregations tied at first
        (tied_set), each re-ranking round's mean ranks (mean_rank_round_<k>), the standardised advantages (if used) and in how many seeds
        a tie was unresolved (seed_ties)
    aggregation_contrasts.csv -- step 1: the aggregations against each other (the same test as contrasts.csv)
    aggregation_contrasts.png -- step 1: the same as a figure, a panel per condition: which aggregation is better where they differ
    contrasts.csv -- step 2, THE MAIN TEST. Per condition and metric: mean ~ society + training_seed on the run means (a randomised
        block design, seed as block), each pair's difference with its 95% CI and family-wise interval, t-test (df = the model's residual
        df), Holm-corrected within the condition and metric; equivalence (step 4); and d_episode (the difference over the pooled within-run
        sd of single test episodes, comparable to Cohen's d in single-seed papers) and d_seed_means (over the sd of the run means, far
        larger, with no conventional labels). With --aggregations, the pairs are every aggregation against every other society, in one
        family, and the column priene marks the chosen aggregation's rows. Every run sees the same test episodes, so an episode's own
        effect cancels from the differences.
    priene_contrasts.csv -- step 2: contrasts.csv's PriENE rows (corrected for all the aggregations having been tested)
    across_conditions.csv -- step 3: per metric, all conditions at once (split-plot ANOVA on the run means: society, condition,
        society:condition and aggregation:condition)
    mixed_model.csv -- a sensitivity check of the same contrasts on the episode-level data (--mixed-model): metric ~ society +
        (1 | training_seed) + (1 | society:training_seed) + (1 | episode), with p from t on the run-level residual df. The run term
        (society:training_seed) is needed: without it the 500 episodes of one trained network count as 500 independent replicates and
        the test finds differences that aren't there (in a null simulation, 59% false positives at p < 0.05). Each fit takes minutes.
    paired_tests.csv -- a second sensitivity check: paired t-tests on per-seed means (each pair's own variance, df = seeds - 1), on the
        main test's pairs, Holm-corrected over the same family, and Cohen's d from the per-seed means
    consistency.csv -- for each pair of societies, in how many seeds society A beats society B
    norms.csv -- (analysis_shared/) for each society and condition, each emerged norm, the number of seeds it emerged in and the median
        share of a run's episodes (the other norm files are listed below)
    learning_curves.csv, learning_curves_<condition>.png -- (analysis_shared/) each society's training reward, mean +/- sd across seeds
    boxplots/<condition>_<metric>.png -- episode-level distributions per society, per-seed means overlaid; each society's mean of its
        run means drawn and labelled; the best society (best_and_ties) shaded dark, and those not significantly different from it light;
        societies in SOCIETY_ORDER, and (--aggregations) the condition's PriENE outlined in violet and named
    boxplots_combined/<metric>.png -- the same box plots, one figure per metric: a row per scenario, seasons off (left) and on (right)
    table_<condition>_<variable>.tex -- the paper's Table 4 style, one per variable (its M1-M4) and one of M5 (_robustness; the norms,
        which aren't tested, are no longer in it): each society's mean, median and d_episode against PriENE (* different, = equivalent);
        table_all_conditions_*.tex the same over all conditions
    summary.md -- steps 1-4 in words; where results are and aren't consistent across seeds; any missing, incomplete or mixed-machine runs

Metrics (one value per test episode; src/data_analysis/environments/harvest.py):
    M1_inequality_<variable> ... M4_total_<variable> -- for each of harvest's three variables (days_left, days_alive, berries), from
        its agent reports (M3 of days_alive is left out: it equals M5); M1 lower is better, the rest higher
    M5_robustness -- the episode's length
    and every other numeric column of the episode report (e.g. mean_reward, max_health), prefixed episode_: described in per_seed.csv
    and across_seeds.csv, but not tested (the tests are of the metrics above, MAIN_METRICS)
    throws_per_agent ... sanctioned_positive -- harvest's descriptive metrics (DESCRIPTIVE_METRICS): how much agents throw, to whom,
        and how often they are sanctioned; described in per_seed.csv, across_seeds.csv and summary.md's "Descriptive results", not tested
    the norm metrics (norm_analysis.NORM_METRICS: emerged_norms, cooperative_norms, any_cooperative, cooperative_proportion,
        norms_per_100_steps, mean_reward_per_use, mean_adoption, first_norm_step, first_cooperative_step, norm_window_end) -- described,
        never tested (docs/norms_analysis.md, Steps 4-7): in per_seed.csv and across_seeds.csv, and analysis_shared/'s norm files
        (analyse_norms). cooperative_proportion's run value is a ratio of sums (norm_analysis.run_cooperative_proportion), not a mean of
        its episodes' proportions, which episodes.csv keeps
Fruit Market's test runs report their own episode metrics (its fm_model_episode_reports), which are taken as they are; its norms are
analysed as harvest's are (environments/fruit_market.py).
analysis_shared/'s norm files (analyse_norms; docs/norms_analysis.md, Steps 5-7):
    norm_consistency.csv -- per condition and norm metric, in how many seeds each society's run mean was higher than each other's
    emergence_curves.csv (per run), emergence_curves_across_seeds.csv (mean and range), emergence/<condition>.png -- the share of
        episodes in which a norm (a cooperative norm) had emerged by each step, Kaplan-Meier, censored at norm_window_end;
        emergence_medians.csv (per run: the median step, or not reached and the share by the last step) and emergence_summary.csv
    norms.csv -- per society, condition and norm: the seeds it emerged in, the median share of a run's episodes, its consequent,
        whether it is cooperative and its need class; norms_by_run.csv -- each run's norms, merged over its episodes
    norm_classes.csv, norm_classes_by_seed.csv -- (--antecedent) cooperative norms classified by whether they are conditioned on need
    norm_outcomes.csv, norm_outcomes/<condition>_<norm metric>.png -- run level: Spearman's rho of norm metrics with outcomes, over
        all runs and within each society (association, not cause); norm_outcome_episodes.csv, norm_outcome_episodes_by_society.csv --
        within each run, episodes with and without a need-based (else any) cooperative norm, with both groups' mean episode length
    boxplots/<condition>_<norm metric>.png -- the norm metrics' episodes and run means, with no best society marked
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats

from src.data_analysis import environments
from src.data_analysis.shared import norm_plots, norms as norm_analysis
from src.run_record import RUN_FILE, read_run_record, read_status, results_folders

#each environment's main metrics (environments/: harvest's M1-M4 of each variable and M5; no norm metric), which of them are better lower,
#those PriENE is chosen on (step 1), and the paper's tables
MAIN_METRICS = environments.MAIN_METRICS
LOWER_IS_BETTER = environments.LOWER_IS_BETTER
SELECTION_METRICS = environments.SELECTION_METRICS
TABLES = environments.TABLES
#metrics the environments describe but don't test (harvest's throwing and sanctions, and every norm metric)
DESCRIPTIVE_METRICS = environments.DESCRIPTIVE_METRICS
NORM_METRICS = norm_analysis.NORM_METRICS
#episode report columns that describe the run rather than the society's outcomes
NOT_METRICS = {"episode", "seed", "epsilon", "mean_loss", "num_emerged_norms"}
BASELINE = "baseline"
#step 4: two societies are equivalent if their difference is within +/- this many within-run sds of a single test episode
EQUIVALENCE_MARGIN = 0.2
#the 'condition' of step 3's contrasts: each run's mean over every test condition
ALL_CONDITIONS = "all_conditions"
#the society the tables and summary call PriENE: in each condition, the aggregation chosen in step 1
PRIENE = "PriENE"
#this analysis's folder in an experiment's analysis/, where a second analysis is kept beside it (analysis_folder)
FIRST_ANALYSIS = "analysis_1"


# ── collecting ──────────────────────────────────────────────────

def experiment_folder(path):
    """An experiment's folder, from the folder itself or its experiment file (an experiment's, or the final experiments')"""
    if os.path.isdir(path):
        return os.path.abspath(path)
    from src import final_runs
    if final_runs.is_final_experiment(path):
        return final_runs.load(path)["folder"]
    from src.experiments import load_experiment
    experiment = load_experiment(path)
    return os.path.join(experiment["output_root"], experiment["name"])


def analysis_folder(folder):
    """
    An experiment's folder for this analysis, read and written by default (--out or --analysis name another): <folder>/analysis/, or
    <folder>/analysis/analysis_1/ where that exists (an experiment with a second analysis beside it: descriptive_analysis.py)
    """
    root = os.path.join(folder, "analysis")
    first = os.path.join(root, FIRST_ANALYSIS)
    return first if os.path.isdir(first) else root


def expected_test_runs(path, folder):
    """The test runs an experiment file plans (src/experiments.plan, or src/final_runs.plan for the final experiments), as their folders"""
    from src import final_runs
    if final_runs.is_final_experiment(path):
        return [os.path.join(folder, r["id"]) for r in final_runs.plan(final_runs.load(path)) if r["mode"] == "test"]
    from src.experiments import load_experiment, plan
    return [r.folder for r in plan(load_experiment(path)) if r.mode == "test"]


def run_folders(folder, mode):
    """Every run under <folder>/<mode>/, however deep (an experiment's runs are three folders down, the final experiments' training runs two)"""
    return sorted(os.path.dirname(path) for path in glob.glob(os.path.join(folder, mode, "**", RUN_FILE), recursive=True))


def condition_of(run, folder):
    """
    A test run's condition as its experiment names it: its folder under <folder>/test/ (an experiment's test/<condition>/..., the final
    experiments' e.g. test/allotment_seasons25_2groups/...), shorter than the condition its run.json records
    """
    return os.path.relpath(run, os.path.join(folder, "test")).split(os.sep)[0]


def run_reports(run, pattern):
    """A run's reports matching pattern, from the first of its results folders that has any (reports/ in a run folder's own layout)"""
    for results in results_folders(run):
        paths = sorted(glob.glob(os.path.join(results, pattern)))
        if paths:
            return paths
    return []


def _test_results(run):
    """The first of a test run's results folders (run_record.results_folders) with an episode report that isn't a training run's, and
    that report (None, None if none): its agent reports and norms are read from the same folder"""
    for results in results_folders(run):
        episode_reports = [path for pattern in environments.EPISODE_REPORTS for path in sorted(glob.glob(os.path.join(results, pattern)))
                           if environments.TRAINING_REPORT not in os.path.basename(path)]
        if episode_reports:
            return results, episode_reports[0]
    return None, None


def _episode_report_table(path):
    """An episode report's emerged norms (emerged_norms) and its other numeric columns (episode_<column>, described, not tested)"""
    episodes = pd.read_csv(path)
    numeric = [c for c in episodes.columns if c not in NOT_METRICS and pd.api.types.is_numeric_dtype(episodes[c])]
    table = episodes[["episode"]].copy()
    if "num_emerged_norms" in episodes.columns:
        table["emerged_norms"] = episodes["num_emerged_norms"]
    for column in numeric:
        table["episode_" + column] = episodes[column]
    return table


def _with_norms(table, results):
    """
    The table with each episode's norm metrics (the environment's norm_metrics: norm_analysis.EPISODE_NORM_COLUMNS), from the results
    folder's emerged norms file and per-episode norms file, if it has them, and norms_per_100_steps (emerged norms per 100 steps of the
    episode's length, the environment's EPISODE_LENGTH). emerged_norms is the norms file's count, the same as the episode report's
    num_emerged_norms, which is kept for an episode the file doesn't list. A folder with no environment's test episode report is left
    without norm metrics (its cooperative labels aren't known)
    """
    norm_files = sorted(glob.glob(os.path.join(results, "*_emerged_norms.json")))
    environment = environments.norm_environment(results)
    if not norm_files or environment is None:
        return table
    norms = environment.norm_metrics(norm_files[0])
    if len(norms) and not norms["episode"].isin(table["episode"]).any():
        raise ValueError(f"{norm_files[0]}'s episodes ({norms['episode'].min()}-{norms['episode'].max()}) match none of "
                         f"the agent report's ({table['episode'].min()}-{table['episode'].max()})")
    reported = "_reported_emerged_norms"
    table = table.rename(columns={"emerged_norms": reported}).merge(norms[["episode"] + environment.NORM_METRICS], on="episode", how="left")
    if reported in table:
        table["emerged_norms"] = table["emerged_norms"].fillna(table.pop(reported))
    length = environment.EPISODE_LENGTH
    if length in table:
        table["norms_per_100_steps"] = table["emerged_norms"] / table[length].where(table[length] > 0) * 100
    #an episode in no norm file's list has no norm metrics: they stay missing
    return table


def episode_metrics(run, sweep=False):
    """One row per test episode of a run, with every original metric (with sweep: the sweep's metrics from the agent reports, and no
    norms)"""
    results, report = _test_results(run)
    if results is None:
        return None
    table = _episode_report_table(report)
    #an environment's metrics from its agent reports (harvest's); Fruit Market's are its episode report's
    metrics = environments.agent_report_metrics(results, sweep)
    if metrics is None:
        return table
    table = metrics.merge(table, on="episode", how="left")
    return table if sweep else _with_norms(table, results)


def run_tables(run):
    """
    One test run's metrics in every calculation (environments.CALCULATIONS), its agent report read once: {"shared": one row per episode,
    the metrics no calculation changes, the norms and the episode report's columns; "episodes": {calculation: one row per episode, its
    metrics}; "agents": {calculation: one row per agent-episode, its metrics' values}; "days": the per-day step metrics, or None;
    "checks": the calculations' checks (an AssertionError if one fails)}. With no calculations (Fruit Market's), one calculation
    (DEFAULT_CALCULATION) has the episode report's main metrics. None if the run has no episode report
    """
    results, report = _test_results(run)
    if results is None:
        return None
    table = _episode_report_table(report)
    calculated = environments.agent_report_calculations(results)
    if calculated is None:
        table = _with_norms(table, results)
        own = [m for m in MAIN_METRICS if m in table]
        return {"shared": table.drop(columns=own), "episodes": {environments.DEFAULT_CALCULATION: table[["episode"] + own]}, "agents": {},
                "days": None, "checks": {}}
    shared = _with_norms(calculated["shared"].merge(table, on="episode", how="left"), results)
    return {**calculated, "shared": shared}


def _run_tables(task):
    run, folder = task
    return run_tables(run)


def collect(folder, expected=None, workers=1):
    """
    Every test run's metrics (run_tables), each table with the run's society, training_seed, test_condition and run: {"shared": the
    long table of every test episode's shared metrics, "episodes": {calculation: its table}, "agents": {calculation: its table},
    "days": the runs' per-day step metrics, "checks": one row per run}; and a report of the runs: those not complete, those an experiment
    file expects but that don't exist, and the machines they ran on
    expected -- the planned test runs' folders (expected_test_runs), or None
    workers -- processes reading the runs' reports
    """
    runs, report = [], {"incomplete": [], "missing": [], "machines": {}}
    for run in run_folders(folder, "test"):
        record = read_run_record(run)
        status = read_status(run)
        if status != "complete":
            report["incomplete"].append(f"{os.path.relpath(run, folder)} ({status})")
            continue
        machine = record.get("machine", {})
        report["machines"].setdefault((machine.get("architecture"), tuple(machine.get("gpus") or [])), []).append(os.path.relpath(run, folder))
        runs.append((run, record["configuration"]))
    mapper = map if workers <= 1 else ProcessPoolExecutor(workers).map
    tables = {"shared": [], "episodes": {}, "agents": {}, "days": [], "checks": []}
    for (run, config), result in zip(runs, mapper(_run_tables, [(run, folder) for run, _ in runs])):
        if result is None:
            report["incomplete"].append(f"{os.path.relpath(run, folder)} (no episode report)")
            continue
        ids = {"society": config["society"], "training_seed": config["seed"], "test_condition": condition_of(run, folder)}

        def labelled(table):
            table = table.copy()
            for position, (name, value) in enumerate(ids.items()):
                table.insert(position, name, value)
            table["run"] = os.path.relpath(run, folder)
            return table
        tables["shared"].append(labelled(result["shared"]))
        for level in ["episodes", "agents"]:
            for name, table in result[level].items():
                tables[level].setdefault(name, []).append(labelled(table))
        if result["days"] is not None:
            tables["days"].append(labelled(result["days"]))
        tables["checks"].append(labelled(pd.DataFrame([result["checks"]])))
    if expected is not None:
        report["missing"] = [os.path.relpath(run, folder) for run in expected if not os.path.exists(os.path.join(run, RUN_FILE))]
    concat = lambda parts: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return {"shared": concat(tables["shared"]), "episodes": {n: concat(p) for n, p in tables["episodes"].items()},
            "agents": {n: concat(p) for n, p in tables["agents"].items()}, "days": concat(tables["days"]),
            "checks": concat(tables["checks"])}, report


def metric_columns(episodes):
    """The episode table's metrics: main, descriptive and the episode report's columns, but not those whose run value isn't a mean over
    episodes (environments.RUN_LEVEL_METRICS: each episode's cooperative proportion stays in episodes.csv, and the run's is a ratio of
    sums, norm_analysis.run_cooperative_proportion)"""
    return [c for c in episodes.columns if (c in MAIN_METRICS or c in DESCRIPTIVE_METRICS or c.startswith("episode_"))
            and c not in environments.RUN_LEVEL_METRICS]


def to_long(episodes):
    return episodes.melt(id_vars=["society", "training_seed", "test_condition", "episode"], value_vars=metric_columns(episodes),
                         var_name="metric", value_name="value").dropna(subset=["value"]).astype({"value": float})


# ── levels 1 and 2 ──────────────────────────────────────────────

def per_seed(long):
    """Level 1: each society x seed x condition x metric, the mean and median over the test episodes"""
    return (long.groupby(["test_condition", "metric", "society", "training_seed"])["value"]
            .agg(mean="mean", median="median", sd="std", episodes="count").reset_index())


def bootstrap_interval(values, reps=10000, seed=0):
    """Percentile 95% interval of the mean, resampling the seeds"""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def across_seeds(seed_means, reps=10000):
    """Level 2: each society x condition x metric, over its per-seed means: mean, sd, 95% t-interval and bootstrap interval"""
    rows = []
    for (condition, metric, society), group in seed_means.groupby(["test_condition", "metric", "society"]):
        values = group["mean"].to_numpy(dtype=float)
        n, mean = len(values), values.mean()
        sd = values.std(ddof=1) if n > 1 else np.nan
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        low, high = bootstrap_interval(values, reps)
        rows.append({"test_condition": condition, "metric": metric, "society": society, "seeds": n, "mean": mean,
                     "median_of_seed_means": float(np.median(values)), "sd": sd, "t_ci_low": mean - half, "t_ci_high": mean + half,
                     "bootstrap_ci_low": low, "bootstrap_ci_high": high})
    return pd.DataFrame(rows)


# ── inference ───────────────────────────────────────────────────

def holm(p_values):
    """Holm-adjusted p-values, in the order given"""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def planned_pairs(societies, focal=None):
    """
    The pairs of societies tested (docs/data_analysis.md): with focal societies (e.g. the PriENE aggregations), each focal society
    against each society that isn't focal, written (focal, other); without, every pair. A focal society with no runs here (e.g. no value
    of a metric in one condition) has no pairs; analyse checks that each is in the experiment at all
    """
    societies = sorted(societies)
    if not focal:
        return list(itertools.combinations(societies, 2))
    return [(f, other) for f in focal if f in societies for other in societies if other not in focal]


CONTRAST_COLUMNS = ["test_condition", "metric", "society_a", "society_b", "seeds_a", "seeds_b", "mean_a", "mean_b", "difference", "se",
                    "ci_low", "ci_high", "ci_low_family", "ci_high_family", "df", "t", "p", "p_holm", "better", "d_episode", "d_seed_means",
                    "margin", "p_equivalence", "p_equivalence_holm", "conclusion"]


def run_level_contrasts(seed_means, focal=None, pairs=None, margin=EQUIVALENCE_MARGIN):
    """
    Steps 2 and 4 of docs/data_analysis.md. For each condition and metric, an OLS fit of the runs' means, mean ~ society + training_seed
    (each trained run is one observation; seed is a block shared by every society), and for each pair of societies (pairs(societies) if
    pairs is given, else planned_pairs(societies, focal)):
      difference a - b, its standard error, 95% CI, and a t-test on the residual df, Holm-corrected within the condition and metric
        (the family); ci_low_family/ci_high_family: Bonferroni intervals at 1 - 0.05/(family size), which hold for every pair in the
        family together, so they stay valid for a pair picked out of it afterwards (e.g. PriENE's)
      equivalence (step 4, TOST): whether the difference lies within +/- margin within-run episode sds, Holm-corrected in the family;
        conclusion: "different" (p_holm < 0.05), "equivalent" (p_equivalence_holm < 0.05) or "inconclusive" (neither: too few seeds to say)
      effect sizes: d_episode, the difference over the pooled within-run sd of test episodes; d_seed_means, Cohen's d of the run means
        (for a metric whose run value is a statistic of its agent-episodes, e.g. a 10th percentile, the sd is of single agent-episodes)
    """
    columns = CONTRAST_COLUMNS
    tables = []
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"]):
        group = group.assign(society=group["society"].astype(str), training_seed=group["training_seed"].astype(str))
        societies = sorted(group["society"].unique())
        if len(societies) < 2:
            continue
        society_dummies = pd.get_dummies(group["society"]).reindex(columns=societies).astype(float)
        seed_dummies = pd.get_dummies(group["training_seed"]).astype(float)
        #full-rank coding: one column per society (no intercept) and every seed but the first
        design = pd.concat([society_dummies, seed_dummies.iloc[:, 1:]], axis=1).to_numpy()
        y = group["mean"].to_numpy(dtype=float)
        df_resid = len(y) - np.linalg.matrix_rank(design)
        if df_resid < 1:
            continue
        xtx_inv = np.linalg.pinv(design.T @ design)
        beta = xtx_inv @ design.T @ y
        residual_variance = float(((y - design @ beta) ** 2).sum() / df_resid)
        covariance = residual_variance * xtx_inv
        t_critical = stats.t.ppf(0.975, df_resid)
        family = pairs(societies) if pairs is not None else planned_pairs(societies, focal)
        if not family:
            continue
        t_family = stats.t.ppf(1 - 0.025 / len(family), df_resid)
        rows = []
        for a, b in family:
            c = np.zeros(design.shape[1])
            c[societies.index(a)], c[societies.index(b)] = 1.0, -1.0
            estimate = float(c @ beta)
            se = float(np.sqrt(c @ covariance @ c))
            t = estimate / se if se > 0 else np.nan
            runs_a, runs_b = group[group["society"] == a], group[group["society"] == b]
            #within-run variance of single test episodes, pooled over each society's runs, then over the two societies
            within_sd = np.sqrt((runs_a["sd"].pow(2).mean() + runs_b["sd"].pow(2).mean()) / 2) if "sd" in group else np.nan
            sign = -1 if metric in LOWER_IS_BETTER else 1
            #TOST: the difference is above -margin and below +margin (margin in the metric's units)
            raw_margin = margin * within_sd if within_sd and within_sd > 0 else np.nan
            p_equivalence = (max(stats.t.sf((estimate + raw_margin) / se, df_resid), stats.t.cdf((estimate - raw_margin) / se, df_resid))
                             if se > 0 and not np.isnan(raw_margin) else np.nan)
            rows.append({"test_condition": condition, "metric": metric, "society_a": a, "society_b": b, "seeds_a": len(runs_a),
                         "seeds_b": len(runs_b), "mean_a": runs_a["mean"].mean(), "mean_b": runs_b["mean"].mean(),
                         "difference": estimate, "se": se, "ci_low": estimate - t_critical * se, "ci_high": estimate + t_critical * se,
                         "ci_low_family": estimate - t_family * se, "ci_high_family": estimate + t_family * se,
                         "df": df_resid, "t": t, "p": 2 * stats.t.sf(abs(t), df_resid) if se > 0 else np.nan,
                         "better": a if sign * estimate > 0 else (b if sign * estimate < 0 else "tie"),
                         "d_episode": estimate / within_sd if within_sd and within_sd > 0 else np.nan,
                         "d_seed_means": cohens_d(runs_a["mean"], runs_b["mean"]), "margin": raw_margin, "p_equivalence": p_equivalence})
        table = pd.DataFrame(rows)
        for p, adjusted in [("p", "p_holm"), ("p_equivalence", "p_equivalence_holm")]:
            table[adjusted] = np.nan
            tested = table[p].notna()
            if tested.any():
                table.loc[tested, adjusted] = holm(table.loc[tested, p])
        table["conclusion"] = np.where(table["p_holm"] < 0.05, "different",
                                       np.where(table["p_equivalence_holm"] < 0.05, "equivalent", "inconclusive"))
        tables.append(table)
    return pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)


# ── PriENE: choosing the aggregation, and testing it (steps 1-3) ─

def _metric_ranks(means):
    """Each society's rank on each metric (societies x metrics of means): 1 = best in the metric's direction, ties sharing the mean rank"""
    ranked = means.copy()
    for metric in means.columns:
        ranked[metric] = means[metric].rank(ascending=metric in LOWER_IS_BETTER, method="average")
    return ranked


def _lowest(values):
    """The societies with the lowest value (mean ranks are multiples of 1/(2 x metrics), so rounding only removes float noise)"""
    rounded = values.round(9)
    return sorted(rounded[rounded == rounded.min()].index)


def _highest(values):
    rounded = values.round(9)
    return sorted(rounded[rounded == rounded.max()].index)


def choose_priene(means, sds):
    """
    Step 1's rule on one set of means (societies x metrics; sds: each metric's pooled within-run sd of a test episode, by society x
    metric, or None). The lowest mean rank over the metrics wins. Ties: the tied societies are ranked again among themselves and their
    mean ranks compared, again while that shrinks the tied set (with two left, the one better on more metrics); then the larger total
    standardised advantage over the tied set (the sum over metrics of the society's mean minus the tied set's mean, over the tied set's
    pooled within-run sd, signed so positive is better); else the tie is unresolved and every tied society is PriENE.
    Returns {"chosen": [societies], "tie_break": none, rerank_round_<k>, standardized_advantage or unresolved, "tied_set": the societies
    tied on the first mean ranks, "rounds": [each round's mean ranks], "advantage": the standardised advantages, if used}
    """
    rounds = [_metric_ranks(means).mean(axis=1)]
    tied = _lowest(rounds[0])
    result = {"tied_set": tied, "rounds": rounds, "advantage": None}
    if len(tied) == 1:
        return {**result, "chosen": tied, "tie_break": "none"}
    while True:
        rounds.append(_metric_ranks(means.loc[tied]).mean(axis=1))
        narrower = _lowest(rounds[-1])
        if len(narrower) == 1:
            return {**result, "chosen": narrower, "tie_break": f"rerank_round_{len(rounds) - 1}"}
        if len(narrower) == len(tied):
            break
        tied = narrower
    among = means.loc[tied]
    sign = pd.Series([-1.0 if metric in LOWER_IS_BETTER else 1.0 for metric in means.columns], index=means.columns)
    pooled = np.sqrt((sds.loc[tied] ** 2).mean(axis=0)) if sds is not None else pd.Series(np.nan, index=means.columns)
    scaled = (among - among.mean(axis=0)).div(pooled.where(pooled > 0)).mul(sign, axis=1)
    advantage = scaled.sum(axis=1, min_count=1)
    result["advantage"] = advantage
    if advantage.notna().all():
        top = _highest(advantage)
        if len(top) == 1:
            return {**result, "chosen": top, "tie_break": "standardized_advantage"}
        tied = top
    return {**result, "chosen": tied, "tie_break": "unresolved"}


def selection_inputs(group):
    """
    What choose_priene takes from run means (per_seed's rows; one condition's, or one seed's): each society's mean of its run means
    on each metric, and its within-run sd of a test episode pooled over its runs (as d_episode pools it; None without an sd column)
    """
    wide = lambda frame, column: frame.pivot_table(index="society", columns="metric", values=column, aggfunc="mean")
    sds = np.sqrt(wide(group.assign(variance=group["sd"] ** 2), "variance")) if "sd" in group else None
    return wide(group, "mean"), sds


def selection(seed_means, aggregations, metrics=SELECTION_METRICS):
    """
    Step 1: which aggregation is PriENE in each condition (choose_priene on the aggregations' means over seeds, and their within-run
    sds pooled over seeds). Also, as a check of how stable the choice is: the same rule applied to each training seed on its own, and in
    how many of the seeds each aggregation would have been chosen (an unresolved tie in a seed counts for each tied aggregation, and
    seed_ties says in how many seeds that happened). Columns: selected (every tied aggregation, if the tie is unresolved), tie_break,
    tied_set, mean_rank_round_<k> (each round's mean rank, among the societies still tied), standardized_advantage
    """
    rows = []
    data = seed_means[seed_means["society"].isin(aggregations) & seed_means["metric"].isin(metrics)]
    for condition, group in data.groupby("test_condition"):
        means, sds = selection_inputs(group)
        decision = choose_priene(means, sds)
        overall = _metric_ranks(means)
        mean_rank = decision["rounds"][0]
        firsts = (overall == 1).sum(axis=1)
        chosen_by_seed, seed_ties = [], 0
        for _, seed_group in group.groupby("training_seed"):
            seed_decision = choose_priene(*selection_inputs(seed_group))
            chosen_by_seed += seed_decision["chosen"]
            seed_ties += seed_decision["tie_break"] == "unresolved"
        chosen = decision["chosen"]
        later = {}
        for k, ranks in enumerate(decision["rounds"][1:], start=1):
            later.update({(k, s): r for s, r in ranks.items()})
        order = chosen + sorted((s for s in mean_rank.index if s not in chosen), key=lambda s: (mean_rank[s], s))
        for society in order:
            advantage = decision["advantage"]
            rows.append({"test_condition": condition, "aggregation": society, "selected": society in chosen, "mean_rank": mean_rank[society],
                         "metrics_ranked_first": int(firsts[society]),
                         "tied_with_selected": society not in chosen and society in decision["tied_set"],
                         "seeds_chosen_in": chosen_by_seed.count(society), "seeds": group["training_seed"].nunique(),
                         "tie_break": decision["tie_break"], "tied_set": ";".join(decision["tied_set"]),
                         **{f"mean_rank_round_{k}": later.get((k, society), np.nan) for k in range(1, len(decision["rounds"]))},
                         "standardized_advantage": np.nan if advantage is None else advantage.get(society, np.nan),
                         "seed_ties": seed_ties,
                         **{f"rank_{metric}": overall.loc[society, metric] for metric in overall.columns}})
    return pd.DataFrame(rows)


def as_tuple(value):
    """A condition's PriENE as a tuple of aggregations (None: none; one name: that one)"""
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def chosen_priene(chosen_table):
    """{condition: (the aggregations chosen as PriENE: one, or every one of an unresolved tie)}"""
    selected = chosen_table[chosen_table["selected"]]
    return {condition: tuple(group["aggregation"]) for condition, group in selected.groupby("test_condition", sort=False)}


def priene_contrasts(seed_means, aggregations, chosen, margin=EQUIVALENCE_MARGIN):
    """
    Step 2. Every aggregation against every society that isn't an aggregation, in one family per condition and metric (Holm and the
    family intervals over all of them); the column priene marks the rows of the aggregation chosen as PriENE in each condition (chosen:
    {condition: (aggregations)}, every tied one if a tie is unresolved; the family is the same either way), which keep the aggregation's
    name in society_a. Testing all of them and picking PriENE's out afterwards is what keeps its p-values honest: picking
    the best of four and then testing only it would favour PriENE by chance (each of four has a shot at looking best)
    """
    return mark_priene(run_level_contrasts(seed_means, focal=aggregations, margin=margin), chosen)


def mark_priene(contrasts, chosen):
    """The contrasts of every aggregation (run_level_contrasts with the aggregations as focal) with the column priene: the rows of the
    aggregations chosen as PriENE ({condition: (aggregations)}). The tests don't depend on the choice, only which rows are PriENE's"""
    marked = contrasts.copy()
    marked.insert(2, "priene", [a in as_tuple(chosen.get(c)) for c, a in zip(marked["test_condition"], marked["society_a"])])
    return marked


def across_conditions(seed_means, aggregations=None):
    """
    Step 3: one analysis per metric over all conditions at once. Every run was tested in every condition, so condition is a repeated
    measure of the run: a split-plot design, run_mean ~ seed + society + society:seed (the run) + condition + society:condition, with
    society tested against the run-to-run variation (society:seed) and condition and society:condition against the residual, their df
    corrected for non-sphericity (Greenhouse-Geisser). Tests, per metric:
      society -- do the societies differ, averaged over the conditions?
      condition -- do the conditions differ?
      society:condition -- does the gap between societies depend on the condition?
      aggregation:condition (with aggregations) -- the same among the aggregations only: does which aggregation does best depend on
        the condition? This is what justifies choosing PriENE per condition
    """
    rows = []
    for metric, data in seed_means.groupby("metric"):
        #a run without this metric in a condition (e.g. no cooperative proportion where no norm emerged) unbalances the design: the
        #metric isn't tested here, and the row says why, rather than leaving it out silently
        problem = _unbalanced(data)
        if problem:
            rows.append({"metric": metric, "effect": "not tested", "note": problem})
            continue
        tests = _split_plot(data)
        if aggregations:
            among = _split_plot(data[data["society"].isin(aggregations)])
            tests += [{**t, "effect": "aggregation:condition"} for t in among if t["effect"] == "society:condition"]
        rows += [{"metric": metric, **t} for t in tests]
    return pd.DataFrame(rows, columns=["metric", "effect", "df_effect", "df_error", "F", "epsilon", "p", "error_term", "note"])


def _unbalanced(data):
    """Why one metric's run means can't go into the split-plot ANOVA (missing runs, too few societies or conditions), or None"""
    wide = data.pivot_table(index=["society", "training_seed"], columns="test_condition", values="mean")
    societies, seeds = wide.index.get_level_values(0).nunique(), wide.index.get_level_values(1).nunique()
    if societies < 2 or wide.shape[1] < 2:
        return "fewer than 2 societies or conditions"
    missing = int(wide.isna().sum().sum()) + (societies * seeds - len(wide)) * wide.shape[1]
    if missing:
        return f"{missing} run means missing (a run with no value of the metric in a condition)"
    return None


def _split_plot(data):
    """The split-plot ANOVA of across_conditions on one metric's run means (one row per society x seed x condition); [] if unbalanced"""
    if _unbalanced(data):
        return []
    wide = data.pivot_table(index=["society", "training_seed"], columns="test_condition", values="mean")
    societies = wide.index.get_level_values(0).nunique()
    seeds = wide.index.get_level_values(1).nunique()
    conditions = wide.shape[1]
    y = wide.to_numpy(dtype=float)
    society_of = wide.index.get_level_values(0).to_numpy()
    seed_of = wide.index.get_level_values(1).to_numpy()
    grand = y.mean()
    run_mean = y.mean(axis=1)
    society_mean = pd.Series(run_mean).groupby(society_of).transform("mean").to_numpy()
    seed_mean = pd.Series(run_mean).groupby(seed_of).transform("mean").to_numpy()
    condition_mean = y.mean(axis=0)
    cell = pd.DataFrame(y).groupby(society_of).transform("mean").to_numpy()  # society x condition means
    ss_society = conditions * ((society_mean - grand) ** 2).sum()
    ss_run_error = conditions * ((run_mean - society_mean - seed_mean + grand) ** 2).sum()  # society:seed
    ss_condition = len(y) * ((condition_mean - grand) ** 2).sum()
    ss_interaction = ((cell - society_mean[:, None] - condition_mean[None, :] + grand) ** 2).sum()
    #within-run residual: what's left once each run's mean and each society x condition cell are taken out
    ss_within_error = ((y - cell - run_mean[:, None] + society_mean[:, None]) ** 2).sum()
    df_society, df_run_error = societies - 1, (societies - 1) * (seeds - 1)
    df_condition, df_interaction = conditions - 1, (societies - 1) * (conditions - 1)
    df_within_error = societies * (seeds - 1) * (conditions - 1)
    #Greenhouse-Geisser epsilon, from the conditions' covariance within societies
    residual = y - cell
    covariance = residual.T @ residual / (len(y) - societies)
    basis = np.linalg.qr(np.vstack([np.ones(conditions), np.eye(conditions)[:-1]]).T)[0][:, 1:]
    m = basis.T @ covariance @ basis
    epsilon = float(min(1.0, max(1 / (conditions - 1), np.trace(m) ** 2 / ((conditions - 1) * np.trace(m @ m))))) if np.trace(m) > 0 else 1.0

    def test(effect, ss, df, ss_error, df_error, eps, error_term):
        if df_error < 1 or ss_error <= 0:
            return {"effect": effect, "df_effect": df, "df_error": df_error, "F": np.nan, "epsilon": eps, "p": np.nan, "error_term": error_term}
        f = (ss / df) / (ss_error / df_error)
        return {"effect": effect, "df_effect": df * eps, "df_error": df_error * eps, "F": f, "epsilon": eps,
                "p": float(stats.f.sf(f, df * eps, df_error * eps)), "error_term": error_term}
    #the seed (block) has its own sum of squares, which no test uses: it is taken out of the run-to-run error
    return [test("society", ss_society, df_society, ss_run_error, df_run_error, 1.0, "society:seed (between runs)"),
            test("condition", ss_condition, df_condition, ss_within_error, df_within_error, epsilon, "within runs"),
            test("society:condition", ss_interaction, df_interaction, ss_within_error, df_within_error, epsilon, "within runs")]


def averaged_over_conditions(seed_means):
    """Each run's mean over all conditions, as one more 'condition' (all_conditions) for run_level_contrasts: step 3's contrasts"""
    data = seed_means.assign(variance=seed_means["sd"] ** 2) if "sd" in seed_means else seed_means.assign(variance=np.nan)
    averaged = (data.groupby(["metric", "society", "training_seed"])
                .agg(mean=("mean", "mean"), median=("median", "mean"), variance=("variance", "mean"), episodes=("episodes", "sum"),
                     conditions=("test_condition", "nunique")).reset_index())
    averaged["sd"] = np.sqrt(averaged.pop("variance"))
    #a run tested in fewer conditions than the others would be averaged over different conditions: left out
    averaged = averaged[averaged["conditions"] == averaged["conditions"].max()].drop(columns="conditions")
    return averaged.assign(test_condition=ALL_CONDITIONS)


def mixed_model(data, run_effect=True):
    """
    metric ~ society + (1 | training_seed) + (1 | society:training_seed) + (1 | episode) on one condition and metric's episode-level
    data. Training seeds and test episodes are shared by every society, so both are crossed random effects; society:training_seed is
    the trained run, whose episodes share one network: without it the episodes of a run count as independent replicates. All three are
    fitted as variance components of one group. Returns the fit, the reference society, the societies' effects and the societies
    run_effect -- False leaves out the run term (the analysis before docs/data_analysis.md; the null simulation shows why it's wrong)
    """
    import statsmodels.formula.api as smf
    data = data.assign(group=1, society=data["society"].astype(str), training_seed=data["training_seed"].astype(str),
                       episode=data["episode"].astype(str))
    data = data.assign(run=data["society"] + "|" + data["training_seed"])
    societies = sorted(data["society"].unique())
    reference = BASELINE if BASELINE in societies else societies[0]
    formula = f"value ~ C(society, Treatment(reference='{reference}'))"
    components = {"training_seed": "0 + C(training_seed)", "run": "0 + C(run)", "episode": "0 + C(episode)"}
    if not run_effect:
        del components["run"]
    model = smf.mixedlm(formula, data, groups="group", re_formula="0", vc_formula=components)
    #with the run term, lbfgs can stop far from the best fit and still report convergence (e.g. a spurious episode variance when episodes
    #have none): fitted with Powell too, and the better (higher restricted likelihood) kept
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in (["lbfgs", "powell"], ["powell"]):
            try:
                fits.append(model.fit(reml=True, method=method))
            except (np.linalg.LinAlgError, ValueError):
                if method == ["powell"] and not fits:
                    raise
    fit = max(fits, key=lambda f: f.llf)
    names = fit.fe_params.index
    effects = {reference: 0.0}
    for society in societies:
        if society != reference:
            effects[society] = fit.fe_params[[n for n in names if f"[T.{society}]" in n][0]]
    return fit, reference, effects, societies


def society_contrasts(fit, reference, societies, pairs=None, df=None):
    """
    Each pair of societies' difference in the mixed model's fixed effects (pairs: every pair if None), with its Wald test: p from t on
    df (the run-level residual df: few runs inform a society's effect, so a normal z is too liberal), or from the normal if df is None
    """
    names = list(fit.fe_params.index)
    covariance = fit.cov_params().loc[names, names].to_numpy()
    params = fit.fe_params.to_numpy()

    def vector(society):
        v = np.zeros(len(names))
        if society != reference:
            v[[i for i, n in enumerate(names) if f"[T.{society}]" in n][0]] = 1.0
        return v
    rows = []
    for a, b in (pairs if pairs is not None else itertools.combinations(societies, 2)):
        c = vector(a) - vector(b)
        estimate = float(c @ params)
        se = float(np.sqrt(c @ covariance @ c))
        z = estimate / se if se > 0 else np.nan
        p = 2 * (stats.t.sf(abs(z), df) if df else stats.norm.sf(abs(z)))
        rows.append({"society_a": a, "society_b": b, "difference": estimate, "se": se, "z": z, "df": df, "p": p})
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table["p"])
    return table


def mixed_models(long, max_episodes=None, metrics=MAIN_METRICS, focal=None):
    """
    The mixed model and its planned contrasts (planned_pairs) for every condition and metric in metrics (None: every metric), on the
    first max_episodes test episodes if given. A sensitivity check of run_level_contrasts. A fit has a random effect per test episode,
    so it grows with them: minutes per fit at 500 episodes, hence the main metrics only by default
    """
    tables = []
    for (condition, metric), data in long.groupby(["test_condition", "metric"]):
        if metrics is not None and metric not in metrics:
            continue
        if max_episodes is not None:
            data = data[data["episode"] <= max_episodes]
        if data["society"].nunique() < 2 or data["value"].nunique() < 2:
            continue
        try:
            fit, reference, _, societies = mixed_model(data)
            #the society effects are informed by the runs: residual df of runs ~ society + seed
            runs = data[["society", "training_seed"]].drop_duplicates()
            df = len(runs) - runs["society"].nunique() - (runs["training_seed"].nunique() - 1)
            contrasts = society_contrasts(fit, reference, societies, planned_pairs(societies, focal), df if df > 0 else None)
            contrasts.insert(0, "metric", metric)
            contrasts.insert(0, "test_condition", condition)
            contrasts["converged"] = bool(fit.converged)
            #by name: statsmodels orders the variance components by their names (episode, run, training_seed)
            variances = dict(zip(fit.model.exog_vc.names, fit.vcomp))
            contrasts["seed_variance"] = float(variances.get("training_seed", np.nan))
            contrasts["run_variance"] = float(variances.get("run", np.nan))
            contrasts["episode_variance"] = float(variances.get("episode", np.nan))
            contrasts["residual_variance"] = float(fit.scale)
            tables.append(contrasts)
        except (np.linalg.LinAlgError, ValueError) as error:
            tables.append(pd.DataFrame([{"test_condition": condition, "metric": metric, "error": str(error)}]))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def cohens_d(a, b):
    """Cohen's d of two societies' per-seed means (pooled sd)"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)) if len(a) + len(b) > 2 else np.nan
    return (a.mean() - b.mean()) / pooled if pooled and pooled > 0 else np.nan


def paired_tests(seed_means, focal=None):
    """
    Paired t-tests between societies on per-seed means (matched by seed), Holm-corrected per condition and metric; Cohen's d. The pairs
    are the main test's (planned_pairs(societies, focal): with focal, e.g. the aggregations, each focal society against each other one),
    so the two are corrected over the same family and their disagreements aren't the families'
    """
    tables = []
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"]):
        wide = group.pivot(index="training_seed", columns="society", values="mean")
        rows = []
        for a, b in planned_pairs(wide.columns, focal):
            pair = wide[[a, b]].dropna()
            diff = pair[a] - pair[b]
            if len(pair) >= 2 and diff.std(ddof=1) > 0:
                t, p = stats.ttest_rel(pair[a], pair[b])
            else:
                t, p = np.nan, np.nan
            rows.append({"test_condition": condition, "metric": metric, "society_a": a, "society_b": b, "seeds": len(pair),
                         "mean_difference": diff.mean(), "t": t, "p": p, "cohens_d": cohens_d(pair[a], pair[b])})
        table = pd.DataFrame(rows)
        if len(table):
            table["p_holm"] = np.nan
            tested = table["p"].notna()
            table.loc[tested, "p_holm"] = holm(table.loc[tested, "p"])
        tables.append(table)
    columns = ["test_condition", "metric", "society_a", "society_b", "seeds", "mean_difference", "t", "p", "cohens_d", "p_holm"]
    tables = [t for t in tables if len(t)]
    #with a single society there are no pairs: an empty table with its columns
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=columns)


def consistency(seed_means):
    """For each pair of societies, in how many seeds society A beats society B (the better per-seed mean, by the metric's direction)"""
    rows = []
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"]):
        wide = group.pivot(index="training_seed", columns="society", values="mean")
        sign = -1 if metric in LOWER_IS_BETTER else 1
        for a, b in itertools.permutations(sorted(wide.columns), 2):
            pair = wide[[a, b]].dropna()
            rows.append({"test_condition": condition, "metric": metric, "society_a": a, "society_b": b, "seeds": len(pair),
                         "a_beats_b": int((sign * (pair[a] - pair[b]) > 0).sum()), "ties": int((pair[a] == pair[b]).sum())})
    return pd.DataFrame(rows, columns=["test_condition", "metric", "society_a", "society_b", "seeds", "a_beats_b", "ties"])


# ── norms and learning curves ───────────────────────────────────

def norm_runs(folder):
    """Every complete test run's emerged norms file, for the norm content (norm_analysis.norm_content): its condition, society, training
    seed, path, environment (by its test episode report; None if unknown) and that environment's cooperative labels"""
    runs = []
    for run in run_folders(folder, "test"):
        if read_status(run) != "complete":
            continue
        config = read_run_record(run)["configuration"]
        for path in run_reports(run, "*_emerged_norms.json"):
            environment = environments.norm_environment(os.path.dirname(path))
            runs.append({"test_condition": condition_of(run, folder), "society": config["society"], "training_seed": config["seed"],
                         "path": path, "environment": environment,
                         "cooperative_labels": None if environment is None else environment.COOPERATIVE_NORM_LABELS})
    return runs


def norms_by_seed(folder, classifier=None):
    """For each society and test condition, each norm that emerged (in any test episode), in how many training seeds, the median share
    of a run's episodes it emerged in, its consequent, whether it is cooperative and (with a classifier) its need class
    (norm_analysis.norms_across_seeds); sorted, so the file is the same on every run"""
    return norm_analysis.norms_across_seeds(norm_analysis.norm_content(norm_runs(folder), classifier))


def need_classifier(antecedent):
    """The need-based classifier (norm_analysis.NeedClassifier) of an antecedent artefact, with the need features of the environment
    it names; None without one. An artefact for an environment with no analysis module is refused"""
    if antecedent is None:
        return None
    with open(antecedent) as file:
        record = json.load(file)
    environment = environments.by_name(record.get("environment"))
    if environment is None:
        raise ValueError(f"{antecedent} is for environment {record.get('environment')!r}, which has no analysis module "
                         f"({', '.join(e.NAME for e in environments.ENVIRONMENTS)})")
    return norm_analysis.NeedClassifier(record, environment.NEED_FEATURES)


def analyse_norms(shared, locations, tables, folder, classifier=None, plots=True):
    """
    The norms (docs/norms_analysis.md, Steps 5-7), described and never tested, written into the shared location's folder (see the
    module's docstring for the files): consistency counts of the norm metrics' run means, the emergence curves, the norms' content and
    (with a classifier) their need-based classes, and how the norm metrics go with the outcomes (the environment's NORM_OUTCOMES, from
    the original calculation's run means or the shared ones). Returns every table, and the lines of summary.md's norms section
    """
    out = shared["out"]
    write = lambda table, name: table.to_csv(os.path.join(out, name), index=False)
    described = shared["per_seed"][shared["per_seed"]["metric"].isin(NORM_METRICS)]
    levels = shared["across_seeds"][shared["across_seeds"]["metric"].isin(NORM_METRICS)]
    consistency_table = norm_analysis.norm_consistency(described)
    write(consistency_table, "norm_consistency.csv")
    # Step 5: emergence curves
    curves = norm_analysis.emergence_curves(shared["table"])
    emergence = None
    if len(curves):
        across = norm_analysis.emergence_across_seeds(curves)
        medians = norm_analysis.emergence_medians(curves)
        emergence = norm_analysis.emergence_summary(medians)
        for table, name in [(curves, "emergence_curves.csv"), (across, "emergence_curves_across_seeds.csv"), (medians, "emergence_medians.csv"),
                            (emergence, "emergence_summary.csv")]:
            write(table, name)
        if plots:
            norm_plots.emergence_plots(across, out)
    # Step 6: content and need-based classes
    runs = norm_runs(folder)
    content = norm_analysis.norm_content(runs, classifier)
    norms = norm_analysis.norms_across_seeds(content)
    write(norms, "norms.csv")
    write(content["by_run"], "norms_by_run.csv")
    classes = None
    if classifier is not None and classifier.need is not None:
        classes = norm_analysis.norm_classes(content)
        write(classes["classes"], "norm_classes.csv")
        write(classes["by_seed"], "norm_classes_by_seed.csv")
    # Step 7: norms and outcomes, in the experiment's environment (its runs' first known one)
    environment = next((run["environment"] for run in runs if run["environment"] is not None), None)
    correlations = by_run = by_society = None
    if environment is not None:
        original = locations.get(environments.ORIGINAL_CALCULATION)
        seed_means = pd.concat([shared["per_seed"]] + ([original["per_seed"]] if original is not None else []), ignore_index=True)
        wide = norm_analysis.run_level_table(seed_means, classes["by_seed"] if classes else None)
        correlations = norm_analysis.norm_outcome_correlations(wide, environment.NORM_OUTCOMES)
        write(correlations, "norm_outcomes.csv")
        if plots and len(correlations):
            norm_plots.norm_outcome_plots(wide, correlations, environment.NORM_OUTCOMES, out)
        episodes = shared["table"]
        outcome_table = tables["episodes"].get(environments.ORIGINAL_CALCULATION)
        if outcome_table is not None and len(outcome_table):
            extra = [c for c in outcome_table.columns if c not in episodes.columns]
            episodes = episodes.merge(outcome_table[ID_COLUMNS + extra], on=ID_COLUMNS, how="left")
        flags = content["episodes"]
        group_metric = "any_cooperative"
        if len(flags):
            episodes = episodes.merge(flags, on=ID_COLUMNS, how="left")
            group_metric = "need_based_emerged"
        if group_metric in episodes:
            by_run, by_society = norm_analysis.episode_comparison(
                episodes, group_metric, [environment.NORM_OUTCOMES[k] for k in norm_analysis.EPISODE_OUTCOMES], environment.EPISODE_LENGTH)
            write(by_run, "norm_outcome_episodes.csv")
            write(by_society, "norm_outcome_episodes_by_society.csv")
    if plots:
        norm_box_plots(shared["long"], described, out)
    seeds = content["runs"].groupby(["test_condition", "society"]).size().to_dict() if len(content["runs"]) else {}
    lines = norm_analysis.summary_lines(levels, consistency_table, norms, emergence, classes["classes"] if classes else None,
                                        classifier.need_feature if classifier is not None else None, correlations, seeds)
    return {"norms": norms, "content": content, "consistency": consistency_table, "curves": curves, "emergence": emergence,
            "classes": classes, "correlations": correlations, "episode_comparison": by_run, "episode_comparison_by_society": by_society,
            "lines": lines}


def norm_box_plots(long, seed_means, out):
    """boxplots/<condition>_<norm metric>.png: each society's test episodes and run means of a norm metric, with no best society or
    ties marked, since norms aren't tested (the run-level cooperative proportion has no episodes, so no box)"""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    data = long[long["metric"].isin(NORM_METRICS)]
    if data.empty:
        return
    os.makedirs(os.path.join(out, "boxplots"), exist_ok=True)
    legend = [Patch(facecolor="white", edgecolor="black", label="box: test episodes' quartiles\n(whiskers 1.5 IQR, outliers not shown)"),
              Line2D([], [], color="black", linestyle="--", label="mean of the society's run means\n(the labelled number)"),
              Line2D([], [], color="tab:orange", label="median of the test episodes"),
              Line2D([], [], marker="o", color="tab:blue", linestyle="", markersize=4, label="run (seed) means")]
    for (condition, metric), panel in data.groupby(["test_condition", "metric"]):
        means = seed_means[(seed_means["test_condition"] == condition) & (seed_means["metric"] == metric)]
        figure, axes = plt.subplots(figsize=(max(6, 1.1 * panel["society"].nunique()) + 2.5, 4.5))
        _box_panel(axes, panel, means, (means.groupby("society")["mean"].mean(), None, set(), set()))
        axes.set_title(f"{condition}: {metric} (described, not tested)")
        axes.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
        figure.tight_layout()
        figure.savefig(os.path.join(out, "boxplots", f"{condition}_{metric}.png"), dpi=110)
        plt.close(figure)


def learning_curves(folder):
    """Each society's training reward per episode (mean_reward of its training report): mean and sd across seeds"""
    rows = []
    for run in run_folders(folder, "train"):
        config = read_run_record(run)["configuration"]
        reports = run_reports(run, "*model_episode_reports_train_*.csv")
        if not reports:
            continue
        report = pd.read_csv(reports[0], usecols=lambda c: c in ["episode", "mean_reward"])
        rows.append(report.assign(society=config["society"], training_seed=config["seed"], train_condition=config["condition"]))
    if not rows:
        return pd.DataFrame()
    curves = pd.concat(rows, ignore_index=True)
    return (curves.groupby(["train_condition", "society", "episode"])["mean_reward"]
            .agg(mean="mean", sd="std", seeds="count").reset_index())


# ── tables, plots and summary ───────────────────────────────────

def seed_table_latex(seed_means):
    table = seed_means.pivot_table(index=["test_condition", "metric", "society"], columns="training_seed", values="mean")
    table.columns = [f"seed {s}" for s in table.columns]
    return table.to_latex(float_format="%.3f", multirow=True)


def paper_table(levels, paired, condition, metrics=MAIN_METRICS, reference=None, priene=False):
    """
    The paper's Table 4 style for one condition: each society's mean (median) of per-seed means, and d_episode of the reference society
    against it (as in the paper, where d compares PriENE with each other society). * : the contrast shows a difference (Holm p < 0.05);
    = : it shows equivalence (step 4). paired is the contrasts table (run_level_contrasts); reference defaults to BASELINE; with
    priene, the reference is the aggregation chosen as PriENE in this condition and is labelled so, and paired holds two families: its
    contrasts with the societies that aren't aggregations (step 2's family, every aggregation against them) and with the other
    aggregations (aggregation_contrasts, a family of their own), so the marks against the two kinds of society are corrected separately.
    With priene, reference may be several aggregations (an unresolved tie, step 1): every one is named in its PriENE row, and d is
    against the first of them, as the caption says
    """
    tied = as_tuple(reference) if priene else ()
    if priene and not tied:
        raise ValueError(f"no aggregation was chosen as {PRIENE} in {condition}")
    reference = tied[0] if tied else (reference or BASELINE)
    rows = []
    level = levels[(levels["test_condition"] == condition) & (levels["metric"].isin(metrics))]
    for society, group in level.groupby("society"):
        label = society
        if society in tied:
            label = f"{society} ({PRIENE})" if len(tied) == 1 else f"{society} ({PRIENE}, tied: {', '.join(tied)})"
        row = {"Society": label}
        for metric in metrics:
            m = group[group["metric"] == metric]
            if m.empty:
                continue
            d, mark = np.nan, ""
            if society != reference:
                pair = paired[(paired["test_condition"] == condition) & (paired["metric"] == metric)
                              & (((paired["society_a"] == reference) & (paired["society_b"] == society))
                                 | ((paired["society_a"] == society) & (paired["society_b"] == reference)))]
                if not pair.empty:
                    d = pair["d_episode"].iloc[0] * (1 if pair["society_a"].iloc[0] == reference else -1)
                    conclusion = pair["conclusion"].iloc[0] if "conclusion" in pair else ("different" if pair["p_holm"].iloc[0] < 0.05 else "")
                    mark = {"different": "*", "equivalent": "="}.get(conclusion, "")
            row[metric] = f"{m['mean'].iloc[0]:.2f} ({m['median_of_seed_means'].iloc[0]:.2f})" + ("" if np.isnan(d) else f", d={d:.2f}{mark}")
        rows.append(row)
    name = f"{PRIENE} ({reference})" if priene else reference
    if len(tied) > 1:
        name = f"{PRIENE} (an unresolved tie between {', '.join(tied)}; d against {reference})"
    return pd.DataFrame(rows).to_latex(index=False, escape=True,
                                       caption=f"{condition}: mean (median) of per-seed means across training seeds; d is {name} against "
                                               f"each society, over the within-run sd of test episodes; * Holm-corrected p < 0.05, "
                                               f"= equivalent within the margin (t-tests on run means, seed as block)")


def priene_summary(chosen_table, aggregation_table, contrasts, anova, margin):
    """Markdown for steps 1-4: which aggregation is PriENE where and how stable that is; whether the aggregations differ; what PriENE's
    contrasts show; and the analysis over all conditions"""
    lines = (["# PriENE", ""] + selection_lines(chosen_table) + aggregation_lines(aggregation_table) + step2_lines(contrasts)
             + step3_lines(anova) + step4_lines(margin))
    return "\n".join(lines) + "\n"


def selection_lines(chosen_table):
    """Step 1's markdown: which aggregation is PriENE in each condition, how a tie was broken, and in how many seeds it is chosen"""
    lines = ["## Step 1: choosing PriENE", "",
             "The aggregation with the best mean rank over the selection metrics; *seeds* is in how many of the training seeds, taken one "
             "at a time, the same rule chooses it.", ""]
    breaks = {"standardized_advantage": "the larger standardised advantage"}
    for condition, group in chosen_table.groupby("test_condition", sort=False):
        selected = group[group["selected"]]
        best = selected.iloc[0]
        tie_break = best["tie_break"] if "tie_break" in group else "none"
        ties = group[group["tied_with_selected"]]["aggregation"].tolist()
        if tie_break == "unresolved":
            names = " and ".join(f"**{a}**" for a in selected["aggregation"])
            lines.append(f"- {condition}: an unresolved tie between {names} (mean rank {best['mean_rank']:.2f}; chosen in "
                         + ", ".join(f"{r.aggregation} {r.seeds_chosen_in}" for r in selected.itertuples()) + f" of {best['seeds']} seeds); "
                         f"each is reported as PriENE.")
            continue
        how = breaks.get(tie_break, tie_break.replace("rerank_round_", "ranking the tied aggregations again, round "))
        lines.append(f"- {condition}: **{best['aggregation']}** (mean rank {best['mean_rank']:.2f}; chosen in {best['seeds_chosen_in']} of "
                     f"{best['seeds']} seeds)" + (f"; tied with {', '.join(ties)}, chosen by {how}" if ties else "") + ".")
    return lines


def aggregation_lines(aggregation_table):
    """Step 1's check, in markdown: the pairs of aggregations that differ, or are shown equivalent"""
    lines = ["", "Do the aggregations differ from each other? Pairs that do (Holm p < 0.05), or are shown equivalent:", ""]
    for (condition, metric), family in aggregation_table.groupby(["test_condition", "metric"], sort=False):
        shown = family[family["conclusion"] != "inconclusive"]
        if len(shown):
            lines.append(f"- {condition}, {metric}: " + "; ".join(f"{r.society_a} vs {r.society_b} {r.conclusion}" for r in shown.itertuples()))
    return lines


def step2_lines(contrasts):
    """Step 2's markdown: PriENE's contrasts (its rows of the family) per condition and metric"""
    lines = ["", "## Step 2: PriENE against the other societies", ""]
    #one line per PriENE (several in a condition with an unresolved tie)
    for (condition, metric, _), family in contrasts.groupby(["test_condition", "metric", "society_a"], sort=False):
        counts = family["conclusion"].value_counts()
        detail = "; ".join(f"vs {r.society_b} {r.difference:+.3f} [{r.ci_low_family:+.3f}, {r.ci_high_family:+.3f}], d {r.d_episode:+.2f}, "
                           f"{r.conclusion}" for r in family.itertuples())
        lines.append(f"- {condition}, {metric} ({family['society_a'].iloc[0]}): {counts.get('different', 0)} different, "
                     f"{counts.get('equivalent', 0)} equivalent, {counts.get('inconclusive', 0)} inconclusive. {detail}")
    return lines


def step3_lines(anova):
    """Step 3's markdown: the split-plot ANOVA per metric"""
    lines = ["", "## Step 3: all conditions together", ""]
    for metric, group in anova.groupby("metric", sort=False):
        lines.append(f"- {metric}: " + "; ".join(f"not tested: {r.note}" if r.effect == "not tested" else
                                                 f"{r.effect} F({r.df_effect:.1f}, {r.df_error:.1f}) = {r.F:.2f}, p = {r.p:.3g}"
                                                 for r in group.itertuples()))
    return lines


def step4_lines(margin):
    return ["", f"## Step 4: equivalence margin +/- {margin} within-run sds of a test episode", "",
            "*different*: Holm p < 0.05. *equivalent*: the difference is shown to be within the margin. *inconclusive*: neither; with five "
            "seeds per society, this means the data can't tell, not that the societies are the same.", "", ""]


def best_and_ties(seed_means, alpha=0.05):
    """
    For each condition and metric: each society's mean of its run means, the best society (the highest; the lowest if lower is better),
    and the societies not significantly different from it. Every pair is tested (run_level_contrasts, Holm over all the pairs), so
    picking out the best afterwards needs no further correction; with more pairs in the family than the main test's, it finds fewer
    differences. Returns {(condition, metric): (means, best, ties, worse)}: ties not significantly different from the best, worse
    significantly worse than it (a society in neither has no test against the best)
    """
    contrasts = run_level_contrasts(seed_means)
    result = {}
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"]):
        means = group.groupby("society")["mean"].mean()
        best = means.idxmin() if metric in LOWER_IS_BETTER else means.idxmax()
        family = contrasts[(contrasts["test_condition"] == condition) & (contrasts["metric"] == metric)
                           & ((contrasts["society_a"] == best) | (contrasts["society_b"] == best))]
        #a society with no test against the best (too few runs, or no p: no variation) isn't marked either way
        other = lambda rows: {b if a == best else a for a, b in zip(rows["society_a"], rows["society_b"])}
        result[(condition, metric)] = (means, best, other(family[family["p_holm"] >= alpha]), other(family[family["p_holm"] < alpha]))
    return result


#the box plots' shading of the best society's column, and of those not significantly different from it
BEST_SHADE = "#81c784"
TIE_SHADE = "#e8f5e9"
#the outline and name of the aggregation chosen as PriENE
PRIENE_EDGE = "#6a4ce2"
#a box plot with no best_and_ties marks (no means, best, ties or worse)
UNMARKED = (pd.Series(dtype=float), None, set(), set())
#the box plots' order of societies: the non-aggregations, then the aggregations
SOCIETY_ORDER = ["baseline", "utilitarian", "maximin", "egalitarian", "average", "optimist", "majoritarian", "veto"]


def _pyplot():
    """matplotlib's pyplot, drawing to files only (no display needed); imported when a plot is made, so the tables don't need it"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _value_label(value):
    """A number short enough to print over a box"""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}"


def ordered_societies(societies):
    """The societies in the plots' order (SOCIETY_ORDER), any others after them alphabetically"""
    societies = set(societies)
    return [s for s in SOCIETY_ORDER if s in societies] + sorted(societies - set(SOCIETY_ORDER))


def _darker(colour, by=0.45):
    """A darker shade of a hex colour"""
    return "#" + "".join(f"{round(int(colour[i:i + 2], 16) * (1 - by)):02x}" for i in (1, 3, 5))


def _box_panel(axes, data, means, marked, label_size=8, priene=None, styles=None):
    """
    One condition's box plot of one metric, on axes: each society's test episodes (box), its run means (dots), and the mean of its run
    means (dashed, labelled "mean ..."); marked is best_and_ties' (society means, best, ties, worse): the best's and the ties' columns are
    shaded; priene, the
    aggregation chosen as PriENE in the condition (step 1; each of an unresolved tie), gets a thick outline and "(PriENE)" under its
    name. Returns the best
    styles -- society_styles', for boxes in the societies' colours (the aggregations' hatched) with their outliers drawn (hollow, grey) and
        the run means in a darker shade of the colour; None for white boxes without outliers
    """
    priene = as_tuple(priene)
    societies = ordered_societies(data["society"].unique())
    outliers = {"showfliers": False} if styles is None else {"flierprops": {
        "marker": "o", "markersize": 2, "markerfacecolor": "none", "markeredgecolor": "#b0b0b0", "markeredgewidth": 0.4, "rasterized": True}}
    boxes = axes.boxplot([data[data["society"] == s]["value"] for s in societies], patch_artist=True,
                         medianprops={"color": "tab:orange" if styles is None else "black"}, **outliers)
    society_means, best, ties, _ = marked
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
        #the column behind the box is shaded, not the box: a box can be too thin to see (e.g. a Gini near 0)
        if society == best or society in ties:
            axes.axvspan(i - 0.45, i + 0.45, color=BEST_SHADE if society == best else TIE_SHADE, zorder=0)
        values = means[means["society"] == society]["mean"]
        axes.scatter(np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values)), values, zorder=3, edgecolors="white", **dots)
        if society in society_means:
            mean = society_means[society]
            axes.hlines(mean, i - 0.3, i + 0.3, colors="black", linestyles="--", zorder=4)
            #the label above the box's upper whisker and its seed means
            top = max([boxes["whiskers"][2 * i - 1].get_ydata().max()] + values.tolist())
            axes.annotate(f"mean {_value_label(mean)}", (i, top), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                          fontsize=label_size, fontweight="bold" if society == best else "normal")
    axes.margins(y=0.12)
    names = [s + "".join(f"\n({note})" for note, applies in [("PriENE", s in priene), ("best", s == best)] if applies) for s in societies]
    axes.set_xticks(range(1, len(societies) + 1), names, rotation=30, ha="right")
    for society, tick in zip(societies, axes.get_xticklabels()):
        if society in priene:
            tick.set_fontweight("bold")
            tick.set_color(PRIENE_EDGE)
    return best


def _box_legend(priene=False, unit="test episodes"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    return [Patch(facecolor="white", edgecolor="black", label=f"box: {unit}' quartiles\n(whiskers 1.5 IQR, outliers not shown)")] + (
           [Patch(facecolor="white", edgecolor=PRIENE_EDGE, linewidth=2.5, label="PriENE: the aggregation chosen\nin this condition (step 1)")]
           if priene else []) + [
            Patch(facecolor=BEST_SHADE, label="best (mean of run means)"),
            Patch(facecolor=TIE_SHADE, label="not significantly different from best\n(Holm over all pairs, p ≥ 0.05)"),
            Line2D([], [], color="black", linestyle="--", label="mean of the society's run means\n(the labelled number)"),
            Line2D([], [], color="tab:orange", label="median of the test episodes"),
            Line2D([], [], marker="o", color="tab:blue", linestyle="", markersize=4, label="run (seed) means")]


def box_plots(long, seed_means, out, priene=None, unit="test episodes"):
    """boxplots/<condition>_<metric>.png (_box_panel); priene -- each condition's aggregation chosen as PriENE (step 1), if any"""
    plt = _pyplot()
    os.makedirs(os.path.join(out, "boxplots"), exist_ok=True)
    marked = best_and_ties(seed_means)
    priene = priene or {}
    for (condition, metric), data in long.groupby(["test_condition", "metric"]):
        societies = data["society"].nunique()
        figure, axes = plt.subplots(figsize=(max(6, 1.1 * societies) + 2.5, 4.5))
        means = seed_means[(seed_means["test_condition"] == condition) & (seed_means["metric"] == metric)]
        _box_panel(axes, data, means, marked.get((condition, metric), UNMARKED), priene=priene.get(condition))
        better = "lower" if metric in LOWER_IS_BETTER else "higher"
        axes.set_title(f"{condition}: {metric} ({better} is better)")
        axes.legend(handles=_box_legend(bool(priene), unit), loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
        figure.tight_layout()
        figure.savefig(os.path.join(out, "boxplots", f"{condition}_{metric}.png"), dpi=110)
        plt.close(figure)


def scenario_and_seasons(condition):
    """A test condition's scenario (its name's first word) and whether it has seasons (harvest's names: <scenario>_noseasons... or
    <scenario>_seasons<length>...)"""
    return condition.split("_")[0], "noseasons" not in condition


def combined_box_plots(long, seed_means, out, priene=None, unit="test episodes"):
    """
    boxplots_combined/<metric>.png: one figure per metric, a row per scenario and a column for seasons off and on, each panel the
    condition's box plot as in boxplots/ (each panel's best, ties and PriENE are its own condition's). The panels in a row share their
    y axis, so seasons off and on can be compared
    """
    plt = _pyplot()
    os.makedirs(os.path.join(out, "boxplots_combined"), exist_ok=True)
    marked = best_and_ties(seed_means)
    priene = priene or {}
    conditions = sorted(long["test_condition"].unique())
    scenarios = list(dict.fromkeys(scenario_and_seasons(c)[0] for c in conditions))
    place = {c: (scenarios.index(scenario_and_seasons(c)[0]), int(scenario_and_seasons(c)[1])) for c in conditions}
    for metric, data in long.groupby("metric"):
        societies = data["society"].nunique()
        figure, grid = plt.subplots(len(scenarios), 2, figsize=(2 * (max(5, 0.9 * societies)) + 3, 3.6 * len(scenarios)), squeeze=False,
                                    sharey="row")
        used = set()
        for condition, panel in data.groupby("test_condition"):
            row, column = place[condition]
            axes = grid[row][column]
            used.add((row, column))
            means = seed_means[(seed_means["test_condition"] == condition) & (seed_means["metric"] == metric)]
            _box_panel(axes, panel, means, marked.get((condition, metric), UNMARKED), label_size=6.5,
                       priene=priene.get(condition))
            axes.set_title(condition, fontsize=9)
            axes.tick_params(labelsize=7)
        for row in range(len(scenarios)):
            for column in range(2):
                if (row, column) not in used:
                    grid[row][column].set_visible(False)
        better = "lower" if metric in LOWER_IS_BETTER else "higher"
        figure.suptitle(f"{metric} ({better} is better): seasons off (left) and on (right)", fontsize=11)
        figure.legend(handles=_box_legend(bool(priene), unit), loc="upper left", bbox_to_anchor=(0.86, 0.95), fontsize=7, frameon=False)
        figure.tight_layout(rect=(0, 0, 0.86, 0.97))
        figure.savefig(os.path.join(out, "boxplots_combined", f"{metric}.png"), dpi=110)
        plt.close(figure)


def learning_curve_plots(curves, out):
    plt = _pyplot()
    for condition, data in curves.groupby("train_condition"):
        figure, axes = plt.subplots(figsize=(8, 4))
        for society, group in data.groupby("society"):
            axes.plot(group["episode"], group["mean"], label=society, linewidth=1)
            axes.fill_between(group["episode"], group["mean"] - group["sd"].fillna(0), group["mean"] + group["sd"].fillna(0), alpha=0.2)
        axes.set_xlabel("training episode")
        axes.set_ylabel("mean reward (mean +/- sd across seeds)")
        axes.set_title(condition)
        axes.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        figure.savefig(os.path.join(out, f"learning_curves_{condition}.png"), dpi=110)
        plt.close(figure)


#the aggregation contrasts figure: each aggregation's colour (in sorted order), and the cells that show no difference
SOCIETY_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
EQUIVALENT_SHADE = "#d9d9d9"
INCONCLUSIVE_SHADE = "#f7f7f7"
INCONCLUSIVE_EDGE = "#bbbbbb"


def _text_colour(fill):
    """Dark text on a light fill, white on a dark one"""
    red, green, blue = (int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "#191919" if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.45 else "white"


def aggregation_contrast_plot(aggregation_table, out, metrics=MAIN_METRICS):
    """
    aggregation_contrasts.png: one panel per condition (and all conditions); in each, a row per pair of aggregations and a column per
    metric. A cell the test finds different (Holm p < 0.05) is the better aggregation's colour, labelled with |d_episode|; equivalent
    cells are grey (=); inconclusive cells (neither) are outlined, nearly white, with "?"
    """
    plt = _pyplot()
    from matplotlib.patches import Patch, Rectangle
    if aggregation_table.empty:
        return
    aggregations = sorted(set(aggregation_table["society_a"]) | set(aggregation_table["society_b"]))
    colours = dict(zip(aggregations, SOCIETY_COLOURS))
    pairs = sorted(set(zip(aggregation_table["society_a"], aggregation_table["society_b"])))
    metrics = [m for m in metrics if m in set(aggregation_table["metric"])]
    conditions = list(dict.fromkeys(aggregation_table["test_condition"]))
    columns = 3
    rows = -(-len(conditions) // columns)
    figure, grid = plt.subplots(rows, columns, figsize=(6.2 * columns, 0.42 * len(pairs) * rows + 3.2 * rows), squeeze=False)
    cells = aggregation_table.set_index(["test_condition", "society_a", "society_b", "metric"])
    for index, axes in enumerate(grid.flat):
        if index >= len(conditions):
            axes.set_visible(False)
            continue
        condition = conditions[index]
        for y, (a, b) in enumerate(pairs):
            for x, metric in enumerate(metrics):
                key = (condition, a, b, metric)
                fill, label = "white", ""
                if key in cells.index:
                    row = cells.loc[key]
                    if row["conclusion"] == "different":
                        fill, label = colours[row["better"]], f"{abs(row['d_episode']):.1f}"
                    elif row["conclusion"] == "equivalent":
                        fill, label = EQUIVALENT_SHADE, "="
                    else:
                        fill, label = INCONCLUSIVE_SHADE, "?"
                #a white gap between cells; an inconclusive cell is outlined, so a column of them doesn't look empty
                axes.add_patch(Rectangle((x + 0.04, y + 0.04), 0.92, 0.92, facecolor=fill,
                                         edgecolor=INCONCLUSIVE_EDGE if fill == INCONCLUSIVE_SHADE else "none", linewidth=0.6))
                if label:
                    axes.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=6.5,
                              color="#666666" if fill == INCONCLUSIVE_SHADE else _text_colour(fill))
        axes.set_xlim(0, len(metrics))
        axes.set_ylim(len(pairs), 0)
        axes.set_xticks([x + 0.5 for x in range(len(metrics))], metrics if index >= len(conditions) - columns else [""] * len(metrics),
                        rotation=90, fontsize=7)
        axes.set_yticks([y + 0.5 for y in range(len(pairs))], [f"{a} vs {b}" if index % columns == 0 else "" for a, b in pairs], fontsize=7)
        axes.tick_params(length=0)
        for side in axes.spines.values():
            side.set_visible(False)
        axes.set_title(condition, fontsize=9)
    handles = ([Patch(facecolor=colours[a], label=f"{a} better (label: |d_episode|)") for a in aggregations]
               + [Patch(facecolor=EQUIVALENT_SHADE, label="equivalent (=)"), Patch(facecolor=INCONCLUSIVE_SHADE, edgecolor=INCONCLUSIVE_EDGE, label="inconclusive (?): neither shown")])
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    figure.suptitle("Aggregations against each other (step 1): different at Holm p < 0.05, the better one's colour", fontsize=11)
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    figure.savefig(os.path.join(out, "aggregation_contrasts.png"), dpi=130)
    plt.close(figure)


def summary(levels, paired, consistent, report, norms, contrasts=None, norm_lines=None):
    """Markdown: per condition and metric, the best society across seeds and whether it is best in every seed; pairs whose order
    changes between seeds; the planned contrasts that differ; and any problems with the runs. norm_lines: the norms section
    (norm_analysis.summary_lines), which describes the norms without testing them; without it, the norms that emerged in every seed"""
    lines = ["# Multi-seed results", ""]
    if report["incomplete"] or report["missing"]:
        lines += ["## Runs not included", ""] + [f"- missing: {r}" for r in report["missing"]] + [f"- {r}" for r in report["incomplete"]] + [""]
    if len(report["machines"]) > 1:
        lines += ["## Warning: runs on different machines", "",
                  "Runs of this experiment were produced on different architectures or devices, so they may not be exactly comparable:", ""]
        lines += [f"- {arch}, GPUs {list(gpus) or 'none'}: {len(runs)} runs" for (arch, gpus), runs in report["machines"].items()] + [""]
    for (condition, metric), level in levels.groupby(["test_condition", "metric"]):
        #the descriptive metrics have a section of their own: none of them is better higher or lower
        if level.empty or metric in DESCRIPTIVE_METRICS:
            continue
        lower = metric in LOWER_IS_BETTER
        best = level.sort_values("mean", ascending=lower).iloc[0]
        pairs = consistent[(consistent["test_condition"] == condition) & (consistent["metric"] == metric) & (consistent["society_a"] == best["society"])]
        always = pairs[pairs["a_beats_b"] == pairs["seeds"]]["society_b"].tolist()
        not_always = pairs[pairs["a_beats_b"] < pairs["seeds"]]
        lines.append(f"## {condition}: {metric}")
        lines.append(f"- Best across seeds: **{best['society']}** (mean {best['mean']:.3f}, sd {best['sd']:.3f} over {int(best['seeds'])} seeds; "
                     f"{'lower' if lower else 'higher'} is better).")
        if len(pairs):
            lines.append(f"- It beats {len(always)} of {len(pairs)} other societies in every seed"
                         + ("; not in every seed against: " +", ".join(f"{r.society_b} ({r.a_beats_b}/{r.seeds})" for r in not_always.itertuples())
                            if len(not_always) else "") + ".")
        flips = consistent[(consistent["test_condition"] == condition) & (consistent["metric"] == metric) & (consistent["society_a"] < consistent["society_b"])
                           & (consistent["a_beats_b"] > 0) & (consistent["a_beats_b"] + consistent["ties"] < consistent["seeds"])]
        if len(flips):
            lines.append(f"- Pairs whose order changes between seeds: {len(flips)} (" + ", ".join(f"{r.society_a} vs {r.society_b} {r.a_beats_b}/{r.seeds}"
                                                                                               for r in flips.head(8).itertuples()) + ("…" if len(flips) > 8 else "") + ").")
        if contrasts is not None and len(contrasts):
            family = contrasts[(contrasts["test_condition"] == condition) & (contrasts["metric"] == metric)]
            significant = family[family["p_holm"] < 0.05]
            lines.append(f"- Planned contrasts (run means, seed as block, Holm): {len(significant)} of {len(family)} differ at p < 0.05"
                         + (": " + "; ".join(f"{r.society_a} vs {r.society_b} {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], "
                                             f"d_episode {r.d_episode:+.2f}, {r.better} better" for r in significant.itertuples())
                            if len(significant) else "") + ".")
            #where the sensitivity check (paired t on seed means, each pair's own variance) disagrees with the main test
            #paired_tests tests the main test's pairs, in the same order
            check = family.merge(paired, on=["test_condition", "metric", "society_a", "society_b"], suffixes=("", "_paired"))
            disagree = check[(check["p_holm"] < 0.05) != (check["p_holm_paired"] < 0.05)]
            if len(disagree):
                lines.append("- The paired t-tests (sensitivity check, Holm over the same pairs) disagree on: "
                             + ", ".join(f"{r.society_a} vs {r.society_b}" for r in disagree.itertuples()) + ".")
        else:
            significant = paired[(paired["test_condition"] == condition) & (paired["metric"] == metric) & (paired["p_holm"] < 0.05)]
            lines.append(f"- Paired tests across seeds (Holm): {len(significant)} of {len(paired[(paired['test_condition'] == condition) & (paired['metric'] == metric)])} pairs differ at p < 0.05.")
        lines.append("")
    if norm_lines is not None:
        lines += norm_lines
    elif len(norms):
        lines += ["## Norms", "", "Norms that emerged in every seed, by society and condition:", ""]
        for (condition, society), group in norms.groupby(["test_condition", "society"]):
            seeds = int(levels[(levels["test_condition"] == condition) & (levels["society"] == society)]["seeds"].max()) if len(levels) else 0
            everywhere = group[group["seeds"] >= seeds]
            lines.append(f"- {condition}, {society}: {len(everywhere)} of {len(group)} norms emerged in all {seeds} seeds")
    lines += descriptive_summary(levels)
    return "\n".join(lines) + "\n"


def descriptive_summary(levels):
    """Markdown lines: per condition, a table of each society's descriptive metrics (mean of its run means, with the sd across runs);
    described, not tested. The norm metrics have a section of their own (norm_analysis.summary_lines)"""
    own = [m for m in DESCRIPTIVE_METRICS if m not in NORM_METRICS]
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


def markdown_table(table, index=True):
    """A DataFrame as a markdown table (its index as the first column, if index); floats to 3 significant figures"""
    frame = table.reset_index() if index else table
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "|".join("---" for _ in frame.columns) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance(folder, out, arguments, subfolders=()):
    """What reproduces this analysis: the code's commit (and whether it had uncommitted changes), the package versions, the arguments,
    and the checksum of every test report read and every file written (out's own files, and every file under its subfolders named)"""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def git(*command):
        try:
            return subprocess.run(["git", "-C", repo, *command], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    versions = {"python": platform.python_version()}
    for package in ["numpy", "pandas", "scipy", "statsmodels", "matplotlib"]:
        try:
            versions[package] = __import__(package).__version__
        except ImportError:
            versions[package] = None
    inputs = {}
    for run in run_folders(folder, "test"):
        for path in run_reports(run, "*model_episode_reports_*.csv") + run_reports(run, "agent_reports_*.csv") + run_reports(run, "*_emerged_norms.json"):
            inputs[os.path.relpath(path, folder)] = file_sha256(path)
    outputs = {name: file_sha256(os.path.join(out, name)) for name in sorted(os.listdir(out))
               if os.path.isfile(os.path.join(out, name)) and name != "provenance.json"}
    for subfolder in subfolders:
        for root, _, names in sorted(os.walk(os.path.join(out, subfolder))):
            for name in sorted(names):
                path = os.path.join(root, name)
                outputs[os.path.relpath(path, out)] = file_sha256(path)
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
            "command": [os.path.basename(sys.executable)] + sys.argv, "arguments": arguments, "versions": versions,
            "machine": {"system": platform.system(), "architecture": platform.machine()},
            "inputs": inputs, "outputs": outputs}


# ── the whole analysis, for every way of computing the metrics ──

#the folder of the metrics every calculation shares (computed once): <analysis>/analysis_shared/; each calculation's own metrics are in
#<analysis>/analysis_<calculation>/, and the shared metrics' PriENE views for a calculation in analysis_shared/priene_<calculation>/
SHARED = "shared"
#the trajectories' societies: the four that aren't aggregations solid, the four aggregations dashed, each group in the same four hues
#(blue, yellow, red, aqua: distinct in every pair for colour-blind readers too, by the dataviz palette validator)
TRAJECTORY_HUES = ["#257de0", "#f2a600", "#ec4647", "#00b894"]
#the trajectories: a day is drawn only where every run of the society has at least this many episodes still running
MIN_TRAJECTORY_EPISODES = 50
ID_COLUMNS = ["society", "training_seed", "test_condition", "episode"]


def location_folder(root, name):
    """Where a calculation's results (or the shared metrics', SHARED) are written: <root>/analysis_<name>/"""
    return os.path.join(root, f"analysis_{name}")


def calculation_specs(names=None):
    """The ways of computing the metrics (environments.CALCULATIONS; one, DEFAULT_CALCULATION, with every main metric, for an
    environment that has none), in their order (each after its base); those named, with their bases, if names are given"""
    specs = environments.CALCULATIONS or {environments.DEFAULT_CALCULATION: {
        "metrics": MAIN_METRICS, "base": None, "level": "episode", "description": "the metrics the runs report"}}
    if names is None:
        return dict(specs)
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise ValueError(f"unknown metric calculations {unknown} (there are {', '.join(specs)})")
    wanted = set()
    for name in list(names) + [environments.ORIGINAL_CALCULATION]:
        while name is not None and name in specs:
            wanted.add(name)
            name = specs[name]["base"]
    return {name: spec for name, spec in specs.items() if name in wanted}


def metric_sources(specs, name):
    """For one calculation, where each main metric comes from: the calculation itself (its metrics), its base's (recursively), the
    original calculation's, or the shared metrics (SHARED)"""
    original = specs.get(environments.ORIGINAL_CALCULATION, {"metrics": []})["metrics"]
    sources, current = {}, name
    while current is not None:
        for metric in specs[current]["metrics"]:
            sources.setdefault(metric, current)
        current = specs[current]["base"]
    return {metric: sources.get(metric, environments.ORIGINAL_CALCULATION if metric in original else SHARED) for metric in MAIN_METRICS}


def location_long(table, metrics):
    """A location's long table (one row per value): its test episodes' (or agent-episodes') values of the metrics it has"""
    ids = [c for c in ID_COLUMNS + ["agent_id"] if c in table]
    return (table.melt(id_vars=ids, value_vars=[m for m in metrics if m in table], var_name="metric", value_name="value")
            .dropna(subset=["value"]).astype({"value": float}))


def agent_seed_means(long, statistic):
    """Each run's value of an agent-level calculation's metrics: statistic (e.g. the 10th percentile) of its agent-episodes' values,
    in the mean column every test uses, with their median, sd (single agent-episodes', for d and the equivalence margin) and counts"""
    return (long.groupby(["test_condition", "metric", "society", "training_seed"])
            .agg(mean=("value", statistic), median=("value", "median"), sd=("value", "std"), episodes=("episode", "nunique"),
                 agent_episodes=("value", "count")).reset_index())


def location_tests(seed_means, aggregations, focal, margin):
    """
    Steps 2-4 and the sensitivity checks of one location's metrics (seed_means, the run values of the metrics it tests). The tests don't
    depend on which aggregation is PriENE: with aggregations, every aggregation is tested against every other society (contrasts, one
    family of them per condition and metric, Holm over all of them), so a PriENE's rows can be picked out afterwards (mark_priene)
    """
    if aggregations:
        averaged = averaged_over_conditions(seed_means)
        among = lambda societies: list(itertools.combinations(sorted(a for a in aggregations if a in societies), 2))
        both = lambda function, **kw: pd.concat([function(seed_means, margin=margin, **kw), function(averaged, margin=margin, **kw)],
                                                ignore_index=True)
        tests = {"averaged": averaged, "aggregation_contrasts": both(run_level_contrasts, pairs=among),
                 "contrasts": both(run_level_contrasts, focal=aggregations), "across_conditions": across_conditions(seed_means, aggregations),
                 "tested": pd.concat([seed_means, averaged], ignore_index=True)}
    else:
        tests = {"averaged": None, "aggregation_contrasts": None, "contrasts": run_level_contrasts(seed_means, focal, margin=margin),
                 "across_conditions": None, "tested": seed_means}
    #the sensitivity checks of every contrast tested, all_conditions' included
    tests["paired"] = paired_tests(tests["tested"], aggregations or focal)
    tests["consistency"] = consistency(tests["tested"])
    return tests


def write_tables_and_plots(out, long, seed_means, levels_for_tables, table_contrasts, metrics, reference, priene, plots, unit):
    """A location's (or a PriENE view's) paper tables, one per TABLES entry with any of metrics (each condition's reference: its PriENE
    with priene), and its box plots"""
    os.makedirs(out, exist_ok=True)
    for condition in levels_for_tables["test_condition"].unique():
        condition_reference = reference.get(condition) if isinstance(reference, dict) else reference
        #the environment's tables (harvest's: one per variable, its M1-M4, and one of M5 and the norms, as the paper's Tables 4 and 5)
        for suffix, table_metrics in TABLES:
            present = [m for m in table_metrics if m in metrics]
            if present:
                with open(os.path.join(out, f"table_{condition}_{suffix}.tex"), "w") as file:
                    file.write(paper_table(levels_for_tables, table_contrasts, condition, present, reference=condition_reference, priene=priene))
    if plots:
        shown = long[long["metric"].isin(metrics)]
        box_plots(shown, seed_means, out, reference if priene else None, unit)
        combined_box_plots(shown, seed_means, out, reference if priene else None, unit)


def analyse_location(out, name, table, metrics, level, statistic, report, options):
    """
    One location's data, tests and outputs that don't depend on PriENE: its test episodes (or agent-episodes), each run's value of every
    metric (per_seed.csv; with the run-level cooperative proportion, a ratio of sums, beside the means), their summary across seeds, and
    steps 2-4's tests (location_tests). Returns them ("has_tests" true), or None with no metrics. A location with metrics but none to
    test (Fruit Market's shared metrics: its norms and episode report columns) is described only ("has_tests" false: no tests, tables or
    plots)
    """
    long = location_long(table, metrics)
    if long.empty:
        return None
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "agents.csv" if level == "agent" else "episodes.csv"), index=False)
    described = agent_seed_means(long, statistic) if level == "agent" else per_seed(long)
    if level == "episode":
        run_level = norm_analysis.run_cooperative_proportion(table)
        if len(run_level):
            described = (pd.concat([described, run_level], ignore_index=True)
                         .sort_values(["test_condition", "metric", "society", "training_seed"], ignore_index=True))
    described.to_csv(os.path.join(out, "per_seed.csv"), index=False)
    with open(os.path.join(out, "per_seed.tex"), "w") as file:
        file.write(seed_table_latex(described))
    levels = across_seeds(described, options["bootstrap_reps"])
    levels.to_csv(os.path.join(out, "across_seeds.csv"), index=False)
    #the tests are of the main metrics only; the episode report's other columns (episode_*), the descriptive metrics and every norm
    #metric are described, not tested
    seed_means = described[described["metric"].isin(MAIN_METRICS)]
    if seed_means.empty:
        return {"out": out, "name": name, "table": table, "long": long, "per_seed": described, "seed_means": seed_means,
                "across_seeds": levels, "has_tests": False}
    tests = location_tests(seed_means, options["aggregations"], options["focal"], options["margin"])
    for file_name, key in [("aggregation_contrasts.csv", "aggregation_contrasts"), ("across_conditions.csv", "across_conditions"),
                           ("paired_tests.csv", "paired"), ("consistency.csv", "consistency")]:
        if tests[key] is not None:
            tests[key].to_csv(os.path.join(out, file_name), index=False)
    if options["mixed"] and level == "episode":
        mixed_models(long, options["max_model_episodes"], None if options["mixed_all_metrics"] else MAIN_METRICS,
                     options["aggregations"] or options["focal"]).to_csv(os.path.join(out, "mixed_model.csv"), index=False)
    if options["plots"] and tests["aggregation_contrasts"] is not None:
        aggregation_contrast_plot(tests["aggregation_contrasts"], out)
    levels_for_tables = levels if tests["averaged"] is None else pd.concat([levels, across_seeds(tests["averaged"], options["bootstrap_reps"])],
                                                                          ignore_index=True)
    return {"out": out, "name": name, "table": table, "long": long, "per_seed": described, "seed_means": seed_means, "across_seeds": levels,
            "levels_for_tables": levels_for_tables, "metrics": sorted(set(seed_means["metric"]), key=MAIN_METRICS.index),
            "unit": "agent-episodes" if level == "agent" else "test episodes", "has_tests": True, **tests}


def composed_seed_means(locations, sources, metrics):
    """One calculation's run values of metrics, each from the location it comes from (metric_sources): what step 1 ranks it on"""
    return pd.concat([locations[sources[m]]["seed_means"][locations[sources[m]]["seed_means"]["metric"] == m]
                      for m in metrics if sources[m] in locations], ignore_index=True)


def priene_view(location, chosen, out, plots):
    """A location's results for one choice of PriENE ({condition: aggregations}): its PriENE's contrasts (priene_contrasts.csv), the
    paper tables and the box plots, in out, of its view_metrics. The tests are the location's, picked out, never repeated"""
    marked = mark_priene(location["contrasts"], chosen)
    contrasts = marked[marked["priene"] & marked["metric"].isin(location["view_metrics"])].drop(columns="priene")
    os.makedirs(out, exist_ok=True)
    contrasts.to_csv(os.path.join(out, "priene_contrasts.csv"), index=False)
    write_tables_and_plots(out, location["long"], location["seed_means"], location["levels_for_tables"],
                           pd.concat([contrasts, location["aggregation_contrasts"]], ignore_index=True), location["view_metrics"], chosen,
                           True, plots, location["unit"])
    return marked, contrasts


def describe_sources(specs, name):
    """Markdown: which of a calculation's metrics are its own, and where the rest come from"""
    sources = metric_sources(specs, name)
    lines = [f"- its own metrics, computed this way: {', '.join(m for m in MAIN_METRICS if sources[m] == name)}"]
    for source in dict.fromkeys(sources.values()):
        if source != name:
            lines.append(f"- from analysis_{source}/: {', '.join(m for m in MAIN_METRICS if sources[m] == source)}")
    return lines


def analyse(path, out=None, max_model_episodes=None, bootstrap_reps=10000, plots=True, mixed=False, log=print, mixed_all_metrics=False,
            focal=None, reference=None, aggregations=None, margin=EQUIVALENCE_MARGIN, selection_metrics=SELECTION_METRICS,
            calculations=None, workers=1, antecedent=None):
    """
    The whole analysis, steps 0-4 of docs/data_analysis.md, for every way of computing the metrics (calculations: their names, default
    every one of the environment's; see "Ways of computing the metrics"), written into out (default analysis_folder's):
        analysis_shared/ -- the metrics every calculation shares (e.g. harvest's days alive, M5 and norms), computed and tested once,
            with norms.csv and the learning curves; and priene_<calculation>/, their PriENE views for each calculation's PriENE
        analysis_<calculation>/ -- each calculation's own metrics, and its step 1 (selection.csv: PriENE chosen on its own metrics and
            the ones it takes from its base or the shared ones)
        summary.md, comparison.csv, priene_by_calculation.csv -- how PriENE and its verdicts change with the calculation; checks.csv,
            the calculations' checks; provenance.json
    aggregations -- the aggregation societies PriENE is chosen from (step 1). With them, PriENE is chosen per condition (and once over
        all conditions), every aggregation is tested against every other society (step 2), the conditions are analysed together
        (step 3), and every contrast says whether it shows a difference, an equivalence or neither (step 4). Without them: focal's
        contrasts (each focal society against every other; every pair if None), as before
    reference -- without aggregations, the society the paper tables' d compares with every other (default: the first focal, else baseline)
    margin -- the equivalence margin, in within-run sds of a single test episode (of a single agent-episode, for an agent-level metric)
    mixed -- also fit the episode-level mixed models (a slow sensitivity check)
    workers -- processes reading the test runs' reports
    antecedent -- the antecedent artefact (antecedent.json) the runs' norms config named, to classify cooperative norms by whether they
        are conditioned on need (docs/norms_analysis.md, Step 6); without it they aren't classified. The runs don't record it yet
    The norms are described, not tested, in analysis_shared/ (analyse_norms)
    """
    specs = calculation_specs(calculations)
    classifier = need_classifier(antecedent)
    arguments = {"experiment": path, "max_model_episodes": max_model_episodes, "bootstrap_reps": bootstrap_reps, "mixed": mixed,
                 "mixed_all_metrics": mixed_all_metrics, "focal": focal, "reference": reference, "aggregations": aggregations,
                 "equivalence_margin": margin, "selection_metrics": selection_metrics, "calculations": list(specs),
                 "antecedent": antecedent, "antecedent_sha256": file_sha256(antecedent) if antecedent else None}
    folder = experiment_folder(path)
    expected = None if os.path.isdir(path) else expected_test_runs(path, folder)
    out = out or analysis_folder(folder)
    os.makedirs(out, exist_ok=True)
    # step 0: every test episode's metrics in every calculation (from the agent reports, read once each), then each run's values
    tables, report = collect(folder, expected, workers)
    for problem in report["missing"]:
        log(f"missing run: {problem}")
    for problem in report["incomplete"]:
        log(f"not included (not complete): {problem}")
    if len(report["machines"]) > 1:
        log("WARNING: runs of this experiment were produced on different architectures or devices: "
            + "; ".join(f"{arch} GPUs {list(gpus) or 'none'} ({len(runs)} runs)" for (arch, gpus), runs in report["machines"].items()))
    if tables["shared"].empty:
        log("no complete test runs to analyse")
        return None
    societies = set(tables["shared"]["society"])
    for name, given in [("aggregations", aggregations), ("focal societies", focal)]:
        missing = [s for s in given or [] if s not in societies]
        if missing:
            raise ValueError(f"{name} {missing} aren't among the societies analysed ({', '.join(sorted(societies))})")
    options = {"aggregations": aggregations, "focal": focal, "margin": margin, "bootstrap_reps": bootstrap_reps, "plots": plots,
               "mixed": mixed, "mixed_all_metrics": mixed_all_metrics, "max_model_episodes": max_model_episodes}
    # the shared metrics: computed and tested once
    shared_table = tables["shared"]
    locations = {}
    shared = analyse_location(location_folder(out, SHARED), SHARED, shared_table, metric_columns(shared_table), "episode", None, report, options)
    if shared is not None:
        if shared["has_tests"]:
            locations[SHARED] = shared
            shared["contrasts"].to_csv(os.path.join(shared["out"], "contrasts.csv"), index=False)
        curves = learning_curves(folder)
        curves.to_csv(os.path.join(shared["out"], "learning_curves.csv"), index=False)
        if plots and len(curves):
            learning_curve_plots(curves, shared["out"])
    else:
        curves = pd.DataFrame()
    norms, norm_results = pd.DataFrame(), None
    # each calculation: its own metrics, and its step 1 on them and those it takes from elsewhere
    chosen_by, selections = {}, {}
    for name, spec in specs.items():
        level = spec.get("level", "episode")
        table = tables["agents" if level == "agent" else "episodes"].get(name)
        if table is None or table.empty:
            log(f"metric calculation {name}: no values (not in these runs' reports); left out")
            continue
        location = analyse_location(location_folder(out, name), name, table, spec["metrics"], level, spec.get("statistic"), report, options)
        if location is None or not location["has_tests"]:
            continue
        locations[name] = location
        location["view_metrics"] = location["metrics"]
        sources = metric_sources(specs, name)
        lines = [f"# Metric calculation: {name}", "", spec["description"] + ".", ""] + describe_sources(specs, name) + [""]
        if spec.get("level") == "agent":
            lines += [f"Each run's value is the {spec.get('statistic_name', 'statistic')} of its agent-episodes (per_seed.csv's mean column), "
                      "not a mean over test episodes; d_episode and the equivalence margin are over the sd of single agent-episodes.", ""]
        if aggregations:
            composed = composed_seed_means(locations, sources, [m for m in selection_metrics if m in sources])
            chosen_table = pd.concat([selection(composed, aggregations, selection_metrics),
                                      selection(averaged_over_conditions(composed), aggregations, selection_metrics)], ignore_index=True)
            chosen_table.to_csv(os.path.join(location["out"], "selection.csv"), index=False)
            chosen = chosen_priene(chosen_table)
            chosen_by[name], selections[name] = chosen, chosen_table
            marked, contrasts = priene_view(location, chosen, location["out"], plots)
            marked.to_csv(os.path.join(location["out"], "contrasts.csv"), index=False)
            location.update({"selection": chosen_table, "all_contrasts": marked, "priene": contrasts, "chosen": chosen})
            lines += [priene_summary(chosen_table, location["aggregation_contrasts"], contrasts, location["across_conditions"], margin)]
        else:
            contrasts = location["contrasts"]
            contrasts.to_csv(os.path.join(location["out"], "contrasts.csv"), index=False)
            write_tables_and_plots(location["out"], location["long"], location["seed_means"], location["levels_for_tables"], contrasts,
                                   location["metrics"], reference or (focal[0] if focal else None), False, plots, location["unit"])
        if spec.get("trajectories") and len(tables["days"]):
            paths = trajectories(tables["days"])
            paths.to_csv(os.path.join(location["out"], "trajectories.csv"), index=False)
            if plots:
                trajectory_plots(paths, location["out"])
            location["trajectories"] = paths
        with open(os.path.join(location["out"], "summary.md"), "w") as file:
            file.write("\n".join(lines) + "\n" + summary(location["across_seeds"], location["paired"], location["consistency"], report,
                                                        pd.DataFrame(), location.get("priene", location["contrasts"])))
    # the norms (described, not tested), after the calculations: Step 7 links them with the original calculation's outcomes
    if shared is not None:
        norm_results = analyse_norms(shared, locations, tables, folder, classifier, plots)
        norms = norm_results["norms"]
    if shared is not None and not shared["has_tests"]:
        with open(os.path.join(shared["out"], "summary.md"), "w") as file:
            file.write("\n".join(["# Shared metrics", "", "Described only: no metric here is tested.", ""] + norm_results["lines"]
                                 + descriptive_summary(shared["across_seeds"])) + "\n")
    # the shared metrics' summary, and their PriENE view for each calculation's PriENE
    if shared is not None and shared["has_tests"]:
        lines = ["# Shared metrics", "",
                 "Computed and tested once: they are the same in every way of computing the metrics. Every aggregation is tested against "
                 "every other society (contrasts.csv), so each calculation's PriENE's results are its rows, in priene_<calculation>/.", ""]
        if aggregations:
            lines += aggregation_lines(shared["aggregation_contrasts"]) + step3_lines(shared["across_conditions"]) + step4_lines(margin)
            for name, chosen in chosen_by.items():
                view_out = os.path.join(shared["out"], f"priene_{name}")
                own = set(specs[name]["metrics"])
                shared["view_metrics"] = [m for m in shared["metrics"] if m not in own]
                _, contrasts = priene_view(shared, chosen, view_out, plots)
                shared.setdefault("priene_views", {})[name] = contrasts
                with open(os.path.join(view_out, "summary.md"), "w") as file:
                    file.write("\n".join([f"# Shared metrics with {name}'s PriENE", "",
                                          f"PriENE as analysis_{name}/selection.csv chose it: "
                                          + ", ".join(f"{c} {'/'.join(a)}" for c, a in chosen.items()) + ".", ""]
                                         + step2_lines(contrasts)) + "\n")
        else:
            write_tables_and_plots(shared["out"], shared["long"], shared["seed_means"], shared["levels_for_tables"], shared["contrasts"],
                                   shared["metrics"], reference or (focal[0] if focal else None), False, plots, shared["unit"])
        with open(os.path.join(shared["out"], "summary.md"), "w") as file:
            file.write("\n".join(lines) + "\n" + summary(shared["across_seeds"], shared["paired"], shared["consistency"], report, norms,
                                                        shared["contrasts"], norm_results["lines"]))
    # how the results change with the calculation
    tables["checks"].to_csv(os.path.join(out, "checks.csv"), index=False)
    comparison, priene_table = None, None
    if aggregations and chosen_by:
        priene_table = priene_by_calculation(selections)
        priene_table.to_csv(os.path.join(out, "priene_by_calculation.csv"), index=False)
        comparison = compare_calculations(locations, specs, chosen_by)
        comparison.to_csv(os.path.join(out, "comparison.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write(calculations_summary(specs, locations, comparison, priene_table, tables["checks"], report))
    written = [location["out"] for location in locations.values()] + ([shared["out"]] if shared is not None else [])
    record = provenance(folder, out, arguments, sorted({os.path.basename(folder_out) for folder_out in written}))
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(record, file, indent=2)
    if record["uncommitted_changes"]:
        log("WARNING: the analysis code has uncommitted changes (recorded in provenance.json): commit them and rerun for the paper")
    log(f"analysis written to {out}")
    return {"out": out, "report": report, "locations": locations, "norms": norms, "norm_results": norm_results, "learning_curves": curves,
            "checks": tables["checks"], "comparison": comparison, "priene_by_calculation": priene_table, "tables": tables}


# ── how the results change with the way the metrics are computed ─

def priene_by_calculation(selections):
    """Each calculation's PriENE in each condition (from its selection.csv): the aggregation(s), the tie-break and the seeds it is chosen in"""
    rows = []
    for name, table in selections.items():
        for condition, group in table[table["selected"]].groupby("test_condition", sort=False):
            rows.append({"calculation": name, "test_condition": condition, "priene": "/".join(group["aggregation"]),
                         "tie_break": group["tie_break"].iloc[0], "seeds_chosen_in": int(group["seeds_chosen_in"].iloc[0]),
                         "seeds": int(group["seeds"].iloc[0]), "mean_rank": float(group["mean_rank"].iloc[0])})
    return pd.DataFrame(rows)


VERDICTS = [f"{PRIENE} better", "equivalent", "inconclusive", f"{PRIENE} worse"]
COMPARED = ["difference", "ci_low_family", "ci_high_family", "p_holm", "p_equivalence_holm", "d_episode", "margin", "better", "conclusion"]


def _verdict(conclusion, better, priene):
    """A contrast's verdict for PriENE (society_a): better or worse (different), equivalent or inconclusive"""
    if conclusion != "different":
        return conclusion
    return f"{PRIENE} better" if better == priene else f"{PRIENE} worse"


def compare_calculations(locations, specs, chosen_by):
    """
    comparison.csv: for every calculation but the original, each main metric's PriENE verdicts against each other society next to the
    original's (agent_totals'), in every condition. Two views: chosen (PriENE as the calculation chose it) and original_priene (PriENE
    held at the original's choice, so only the metrics' definitions differ). metric_changed: the calculation computes the metric
    differently from the original; priene_changed: it chose a different PriENE. The tests are each location's (contrasts, every
    aggregation tested), so nothing is tested again
    """
    original = environments.ORIGINAL_CALCULATION if environments.ORIGINAL_CALCULATION in chosen_by else next(iter(chosen_by))

    def rows_for(name, metric, chosen):
        source = metric_sources(specs, name)[metric]
        if source not in locations:
            return source, pd.DataFrame()
        contrasts = locations[source]["contrasts"]
        marked = mark_priene(contrasts[contrasts["metric"] == metric], chosen)
        return source, marked[marked["priene"]].drop(columns="priene")
    tables = []
    for name in chosen_by:
        if name == original:
            continue
        for metric in MAIN_METRICS:
            original_source, theirs = rows_for(original, metric, chosen_by[original])
            if theirs.empty:
                continue
            theirs = theirs[["test_condition", "metric", "society_a", "society_b"] + COMPARED].rename(
                columns={"society_a": "original_priene", **{c: f"original_{c}" for c in COMPARED}})
            for view, chosen in [("chosen", chosen_by[name]), ("original_priene", chosen_by[original])]:
                source, ours = rows_for(name, metric, chosen)
                if ours.empty:
                    continue
                merged = ours[["test_condition", "metric", "society_a", "society_b"] + COMPARED].rename(columns={"society_a": "priene"}).merge(
                    theirs, on=["test_condition", "metric", "society_b"])
                merged.insert(0, "view", view)
                merged.insert(0, "calculation", name)
                merged["source"], merged["original_source"] = source, original_source
                tables.append(merged)
    if not tables:
        return pd.DataFrame()
    table = pd.concat(tables, ignore_index=True)
    table["metric_changed"] = table["source"] != table["original_source"]
    table["priene_changed"] = table["priene"] != table["original_priene"]
    table["verdict"] = [_verdict(c, b, p) for c, b, p in zip(table["conclusion"], table["better"], table["priene"])]
    table["original_verdict"] = [_verdict(c, b, p) for c, b, p in zip(table["original_conclusion"], table["original_better"],
                                                                        table["original_priene"])]
    sign = np.where(table["metric"].isin(LOWER_IS_BETTER), -1, 1)
    table["direction"] = np.sign(table["difference"] * sign)
    table["original_direction"] = np.sign(table["original_difference"] * sign)
    table["same_verdict"] = table["verdict"] == table["original_verdict"]
    table["same_direction"] = table["direction"] == table["original_direction"]
    table["same_significance"] = (table["p_holm"] < 0.05) == (table["original_p_holm"] < 0.05)
    return table


def _crosstab(table):
    """Verdicts (rows) against the original's (columns), with totals"""
    tab = pd.crosstab(pd.Categorical(table["verdict"], VERDICTS), pd.Categorical(table["original_verdict"], VERDICTS), dropna=False)
    tab.index.name, tab.columns.name = "this \\ original", None
    tab["total"] = tab.sum(axis=1)
    tab.loc["total"] = tab.sum(axis=0)
    return tab


def calculations_summary(specs, locations, comparison, priene_table, checks, report):
    """The analysis folder's summary.md: where each calculation's results are, the checks, PriENE in each calculation, and how its
    verdicts change from the original's: cross-tabs, a plain-language summary and every disagreement"""
    original = environments.ORIGINAL_CALCULATION
    lines = ["# Ways of computing the metrics: how the results change", ""]
    if len(specs) > 1:
        lines += [f"> **Warning.** {original} is the analysis planned before the results were seen. The other calculations were added "
                  "after them (docs/data_analysis.md, *Deviations*): they are a sensitivity analysis. Claims come from "
                  f"{original}; the others show whether they hold when the metrics are computed another way. They add "
                  f"{sum(len(s['metrics']) for n, s in specs.items() if n != original)} metrics, so more results will be significant by "
                  "chance: base a claim on a pattern that holds across the calculations, not on one of them.", ""]
    lines += ["## Where everything is", ""]
    if SHARED in locations:
        lines.append(f"- `analysis_shared/`: {', '.join(locations[SHARED]['metrics'])}, the same in every calculation: computed and "
                     "tested once (every aggregation against every other society), with each calculation's PriENE's rows, tables and "
                     "box plots in `priene_<calculation>/`; the norms and learning curves.")
    for name, spec in specs.items():
        if name in locations:
            lines.append(f"- `analysis_{name}/`: {spec['description']}. Its own metrics: {', '.join(spec['metrics'])}; PriENE chosen in "
                         "its `selection.csv`" + (" (the per-day curves, `trajectories/`)" if spec.get("trajectories") else "") + ".")
    lines += ["- `analysis_legacy/`: the earlier paper's procedure, on the original metrics (`python -m src.data_analysis.legacy_analysis`).",
              "- Here: `priene_by_calculation.csv`, `comparison.csv` (every calculation's PriENE verdicts next to the original's), "
              "`checks.csv`.", ""]
    if report["incomplete"] or report["missing"]:
        lines += ["## Runs not included", ""] + [f"- missing: {r}" for r in report["missing"]] + [f"- {r}" for r in report["incomplete"]] + [""]
    if len(checks) and len(checks.columns) > 5:
        worst = checks.drop(columns=["society", "training_seed", "test_condition", "run"]).max().rename_axis("check")
        lines += ["## Checks (assertions: the analysis stops if one fails)", "",
                  f"In all {len(checks)} runs, every episode and agent, the calculations reproduce the original metrics where they should "
                  "(environment's check_calculations). Largest absolute differences over all runs:", "",
                  markdown_table(worst.rename("largest difference").to_frame()), ""]
    if priene_table is None or comparison is None or comparison.empty:
        return "\n".join(lines) + "\n"
    wide = priene_table.assign(cell=[f"{p} ({s}/{n})" for p, s, n in zip(priene_table["priene"], priene_table["seeds_chosen_in"],
                                                                         priene_table["seeds"])])
    wide = wide.pivot(index="test_condition", columns="calculation", values="cell").reindex(columns=[n for n in specs if n in set(wide["calculation"])])
    lines += ["## PriENE in each calculation", "",
              "Step 1's choice from each calculation's selection metrics (its own and the ones it takes from elsewhere); in brackets, in how "
              "many seeds taken alone the same rule chooses it.", "", markdown_table(wide.rename_axis(columns=None)), ""]
    chosen = comparison[comparison["view"] == "chosen"]
    fixed = comparison[comparison["view"] == "original_priene"]
    per_condition = lambda t: t[t["test_condition"] != ALL_CONDITIONS]
    agree = lambda t: f"{int(t['same_verdict'].sum())} of {len(t)} ({100 * t['same_verdict'].mean():.0f}%)" if len(t) else "none"
    lines += ["## In plain language", ""]
    for name in [n for n in specs if n != original and n in set(comparison["calculation"])]:
        mine, held = chosen[chosen["calculation"] == name], fixed[fixed["calculation"] == name]
        changed, held_changed = mine[mine["metric_changed"]], held[held["metric_changed"]]
        priene_moves = priene_table[(priene_table["calculation"] == name)].merge(
            priene_table[priene_table["calculation"] == original], on="test_condition", suffixes=("", "_original"))
        moved = priene_moves[priene_moves["priene"] != priene_moves["priene_original"]]
        main_different = held_changed[held_changed["original_conclusion"] == "different"]
        kept = main_different[main_different["same_verdict"]]
        new = held_changed[(held_changed["conclusion"] == "different") & (held_changed["original_conclusion"] != "different")]
        opposite = held_changed[(held_changed["p_holm"] < 0.05) & (held_changed["original_p_holm"] < 0.05) & ~held_changed["same_direction"]]
        lines.append(f"- **{name}**: PriENE differs from {original}'s in {len(moved)} of {len(priene_moves)} condition sets"
                     + (" (" + ", ".join(f"{r.test_condition}: {r.priene} not {r.priene_original}" for r in moved.itertuples()) + ")"
                        if len(moved) else "") + ". "
                     f"On the metrics it computes differently, with PriENE as each chose it, {agree(changed)} verdicts are the same as "
                     f"{original}'s; with PriENE held at {original}'s, {agree(held_changed)}. Of the {len(main_different)} "
                     f"comparisons {original} finds different, {len(kept)} are different in the same direction here; {len(new)} are "
                     f"different here but not there; {len(opposite)} are significant in opposite directions"
                     + (": " + "; ".join(f"{r.test_condition} {r.metric} ({r.priene} vs {r.society_b}: d {r.d_episode:+.2f}, {original} "
                                         f"d {r.original_d_episode:+.2f})" for r in opposite.itertuples()) if len(opposite) else "") + ".")
    lines += ["- A disagreement is expected where a calculation measures something the original doesn't (e.g. step_mean leaves out how "
              "long agents live, which the original totals include). Look for patterns across the calculations, not single cells.", ""]
    for title, view in [("PriENE as each calculation chose it", chosen), (f"PriENE held at {original}'s choice", fixed)]:
        lines += [f"## Verdicts against {original}'s: {title}", "",
                  f"Rows: the calculation's verdict for PriENE; columns: {original}'s, on the same metric, condition and comparator. "
                  "Only the metrics the calculation computes differently.", ""]
        changed = view[view["metric_changed"]]
        for part_title, part in [("over the 8 conditions", per_condition(changed)), ("all conditions together", changed[changed["test_condition"] == ALL_CONDITIONS])]:
            lines += [f"### Every calculation, {part_title}", "", markdown_table(_crosstab(part)), ""]
        for name, group in per_condition(changed).groupby("calculation", sort=False):
            lines += [f"### {name}, over the 8 conditions", "", markdown_table(_crosstab(group)), ""]
        if view is chosen:
            for society, group in per_condition(changed).groupby("society_b"):
                lines += [f"### Every calculation against {society}, over the 8 conditions", "", markdown_table(_crosstab(group)), ""]
            moved = view[~view["metric_changed"] & view["priene_changed"]]
            if len(moved):
                lines += ["### Metrics computed as in the original, where the calculation chose a different PriENE", "",
                          markdown_table(_crosstab(moved)), ""]
    disagree = chosen[(chosen["metric_changed"] | chosen["priene_changed"]) & (~chosen["same_direction"] | ~chosen["same_significance"])]
    lines += _disagreement_lines(disagree, f"Every disagreement with {original}, PriENE as each calculation chose it",
                                 "in direction or significance, on a metric the calculation computes differently or where it chose a "
                                 "different PriENE")
    held = fixed[fixed["metric_changed"] & (~fixed["same_direction"] | ~fixed["same_significance"])
                 & ((fixed["p_holm"] < 0.05) | (fixed["original_p_holm"] < 0.05))]
    lines += _disagreement_lines(held, f"Disagreements with {original}, PriENE held at {original}'s choice",
                                 "in direction or significance where either is significant (the rest are in comparison.csv)")
    return "\n".join(lines) + "\n"


def _disagreement_lines(disagree, title, what):
    """Markdown: a table of the comparisons that disagree, those where either is significant first"""
    lines = [f"## {title}", ""]
    if disagree.empty:
        return lines + ["None.", ""]
    disagree = disagree.assign(either=(disagree["p_holm"] < 0.05) | (disagree["original_p_holm"] < 0.05))
    disagree = disagree.assign(kind=np.where(~disagree["same_significance"] & ~disagree["same_direction"], "significance and direction",
                                             np.where(~disagree["same_significance"], "significance",
                                                      np.where(disagree["either"], "direction, both significant", "direction, neither significant"))))
    counts = disagree["kind"].value_counts()
    disagree = disagree.sort_values(["either", "calculation", "test_condition", "metric", "society_b"], ascending=[False, True, True, True, True])
    cell = lambda prefix: [f"{p}: {d:+.3g} (d {e:+.2f}, p_holm {q:.3g}) {v}" for p, d, e, q, v in
                           zip(disagree[f"{prefix}priene"], disagree[f"{prefix}difference"], disagree[f"{prefix}d_episode"],
                               disagree[f"{prefix}p_holm"], disagree["original_verdict" if prefix else "verdict"])]
    shown = disagree.assign(vs=disagree["society_b"], this=cell(""), original=cell("original_"))
    lines += [f"{len(disagree)} comparisons, {what}: " + ", ".join(f"{n} {k}" for k, n in counts.items()) + ". PriENE minus the other "
              "society, in the metric's units.", "",
              markdown_table(shown[["calculation", "test_condition", "metric", "vs", "kind", "this", "original"]], index=False), ""]
    return lines


# ── the trajectories (D) ────────────────────────────────────────

def trajectories(days):
    """
    The per-day step metrics across runs: per society, condition, variable, metric and day, the mean and sd across runs of each run's
    value (its mean over the episodes still running that day), with how many runs have the day, the fewest and the total episodes behind
    it, and the living agents behind it. drawn: every run of the society has at least MIN_TRAJECTORY_EPISODES episodes that day
    """
    keys = ["test_condition", "society", "variable", "metric", "day"]
    table = days.groupby(keys).agg(mean=("value", "mean"), sd=("value", "std"), runs=("value", "size"), episodes_min=("episodes", "min"),
                                   episodes_total=("episodes", "sum"), living_agents_total=("living_agents", "sum")).reset_index()
    table["living_agents_per_episode"] = table["living_agents_total"] / table["episodes_total"]
    runs_of = days.groupby(["test_condition", "society"])["run"].nunique().rename("society_runs").reset_index()
    table = table.merge(runs_of, on=["test_condition", "society"])
    table["drawn"] = (table["runs"] == table["society_runs"]) & (table["episodes_min"] >= MIN_TRAJECTORY_EPISODES)
    return table


def society_styles(societies):
    """{society: (hue, line style)}: four hues, solid for the societies that aren't aggregations, dashed for the aggregations"""
    principles = [s for s in societies if s in SOCIETY_ORDER[:4]]
    others = [s for s in societies if s not in principles]
    return {**{s: (TRAJECTORY_HUES[i % 4], "-") for i, s in enumerate(principles)},
            **{s: (TRAJECTORY_HUES[i % 4], "--") for i, s in enumerate(others)}}


def trajectory_plots(table, out):
    """trajectories/<condition>_<variable>.png: a panel per metric of the variable, a line per society (mean across runs, on the days
    drawn) and a band of +/- 1 sd across runs"""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    os.makedirs(os.path.join(out, "trajectories"), exist_ok=True)
    societies = ordered_societies(table["society"].unique())
    style = society_styles(societies)
    labels = environments.TRAJECTORY_LABELS
    for (condition, variable), data in table.groupby(["test_condition", "variable"]):
        metrics = list(dict.fromkeys(data["metric"]))
        figure, grid = plt.subplots(2, -(-len(metrics) // 2), figsize=(12, 7.5), sharex=True, squeeze=False)
        for axes, metric in zip(grid.flat, metrics):
            panel = data[data["metric"] == metric]
            for society in societies:
                rows = panel[panel["society"] == society].sort_values("day")
                #days not drawn are gaps in the line, not joined across
                mean = rows["mean"].where(rows["drawn"])
                sd = rows["sd"].fillna(0).where(rows["drawn"])
                colour, line = style[society]
                axes.plot(rows["day"], mean, color=colour, linestyle=line, linewidth=1.6)
                axes.fill_between(rows["day"], mean - sd, mean + sd, color=colour, alpha=0.10, linewidth=0)
            title = metric[:-len(variable) - 1].replace("_", " ")
            axes.set_title(title + (" (lower is better)" if metric in LOWER_IS_BETTER else ""), fontsize=10)
            axes.grid(color="#e6e6e6", linewidth=0.6)
            axes.set_axisbelow(True)
            for side in ["top", "right"]:
                axes.spines[side].set_visible(False)
            axes.tick_params(labelsize=8)
        for axes in grid[-1]:
            axes.set_xlabel("day of the episode", fontsize=9)
        for axes in grid[:, 0]:
            axes.set_ylabel(labels.get(variable, variable), fontsize=9)
        handles = [Line2D([], [], color=style[s][0], linestyle=style[s][1], linewidth=1.8, label=s) for s in societies]
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.86, 0.92), fontsize=8, frameon=False,
                      title="solid: not aggregations\ndashed: aggregations", title_fontsize=8, alignment="left")
        figure.suptitle(f"{condition}: {labels.get(variable, variable)} per step over the living agents (description, not tested)", fontsize=11)
        figure.text(0.01, 0.012, "Mean across runs of each run's mean over the episodes still running; band +/- 1 sd across runs. Only "
                                 "living agents count, so late days describe the survivors.\nDays with fewer than "
                                 f"{MIN_TRAJECTORY_EPISODES} episodes in any run are not drawn; the episodes and living agents behind each "
                                 "value are in trajectories.csv.", fontsize=7.5, color="#555555")
        figure.tight_layout(rect=(0, 0.045, 0.86, 0.96))
        figure.savefig(os.path.join(out, "trajectories", f"{condition}_{variable}.png"), dpi=110)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder (<output_root>/<name>) or its experiment file")
    parser.add_argument("--out", help="Where to write the analysis (default <experiment folder>/analysis, or its analysis_1/ if it has one)")
    parser.add_argument("--max-model-episodes", type=int, default=None,
                        help="Fit the mixed models on the first this many test episodes (they grow with the number of episodes)")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples of the seeds")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--aggregations", nargs="+", default=None,
                        help="The aggregation societies PriENE is chosen from (steps 1-4 of docs/data_analysis.md), e.g. --aggregations veto "
                             "optimist average majoritarian")
    parser.add_argument("--selection-metrics", nargs="+", default=SELECTION_METRICS, help="The metrics PriENE is chosen on (default: M1-M5)")
    parser.add_argument("--equivalence-margin", type=float, default=EQUIVALENCE_MARGIN,
                        help="Step 4: two societies are equivalent within +/- this many within-run sds of a single test episode")
    parser.add_argument("--focal", nargs="+", default=None,
                        help="Without --aggregations: the societies whose contrasts are planned, each against every other society; "
                             "default: every pair")
    parser.add_argument("--reference", default=None, help="Without --aggregations: the society the paper tables' d compares with")
    parser.add_argument("--mixed-model", action="store_true",
                        help="Also fit the episode-level mixed models (a sensitivity check of the contrasts; minutes per fit)")
    parser.add_argument("--no-mixed-model", action="store_true", help="(The default now; kept so earlier commands still run)")
    parser.add_argument("--mixed-model-all", action="store_true",
                        help="With --mixed-model, fit every metric, not only the main ones (M1-M5 and emerged norms)")
    parser.add_argument("--calculations", nargs="+", default=None,
                        help=f"The ways of computing the metrics to analyse (default every one: {', '.join(calculation_specs())}); "
                             "the original, and each one's base, are always included")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Processes reading the test runs' reports")
    parser.add_argument("--antecedent", default=None,
                        help="The antecedent artefact (antecedent.json) the runs' norms config named: cooperative norms are classified by "
                             "whether they are conditioned on need (norm_classes.csv); without it they aren't")
    args = parser.parse_args()
    analyse(args.experiment, args.out, args.max_model_episodes, args.bootstrap, not args.no_plots, args.mixed_model and not args.no_mixed_model,
            mixed_all_metrics=args.mixed_model_all, focal=args.focal, reference=args.reference, aggregations=args.aggregations,
            margin=args.equivalence_margin, selection_metrics=args.selection_metrics, calculations=args.calculations, workers=args.workers,
            antecedent=args.antecedent)

if __name__ == "__main__":
    main()