"""Finding an experiment and its runs, and reading their reports: the only code that knows how runs are laid out (docs/data_layout.md)."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.data_analysis import environments
from src.run_record import RUN_FILE, read_run_record, read_status, results_folders

#a run's keys in every table, and a society's
RUN = ["test_condition", "society", "training_seed"]
CELL = ["test_condition", "society"]
ID_COLUMNS = ["society", "training_seed", "test_condition", "episode"]
#episode report columns that describe the run rather than the society's outcomes
NOT_METRICS = {"episode", "seed", "epsilon", "mean_loss", "num_emerged_norms"}


# ── the experiment and its runs ─────────────────────────────────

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


def complete_runs(folder, conditions=None):
    """Every complete test run, in the conditions given (all if None): {(condition, society, training seed): its folder}"""
    runs = {}
    for run in run_folders(folder, "test"):
        condition = condition_of(run, folder)
        if read_status(run) != "complete" or (conditions is not None and condition not in conditions):
            continue
        config = read_run_record(run)["configuration"]
        runs[(condition, config["society"], config["seed"])] = run
    return runs


def condition_of(run, folder):
    """
    A test run's condition as its experiment names it: its folder under <folder>/test/ (an experiment's test/<condition>/..., the final
    experiments' e.g. test/allotment_seasons25_2groups/...), shorter than the condition its run.json records
    """
    return os.path.relpath(run, os.path.join(folder, "test")).split(os.sep)[0]


def experiment_environment(folder):
    """The environment module (src/data_analysis/environments/) of an experiment, by its complete test runs' episode reports; an error if
    none is known"""
    for run in complete_runs(folder).values():
        results, _ = test_results(run)
        environment = None if results is None else environments.norm_environment(results)
        if environment is not None:
            return environment
    raise ValueError(f"no complete test runs of a known environment in {folder}")


# ── a run's reports ─────────────────────────────────────────────

def run_reports(run, pattern):
    """A run's reports matching pattern, from the first of its results folders that has any (reports/ in a run folder's own layout)"""
    for results in results_folders(run):
        paths = sorted(glob.glob(os.path.join(results, pattern)))
        if paths:
            return paths
    return []


def test_results(run):
    """The first of a test run's results folders (run_record.results_folders) with an episode report that isn't a training run's, and
    that report (None, None if none): its agent reports and norms are read from the same folder"""
    for results in results_folders(run):
        episode_reports = [path for pattern in environments.EPISODE_REPORTS for path in sorted(glob.glob(os.path.join(results, pattern)))
                           if environments.TRAINING_REPORT not in os.path.basename(path)]
        if episode_reports:
            return results, episode_reports[0]
    return None, None


#pytest would take it for a test where it is imported
test_results.__test__ = False


def test_reports(folder):
    """Every report the analyses read of an experiment's test runs (for their checksums)"""
    return [path for run in run_folders(folder, "test")
            for pattern in ["*model_episode_reports_*.csv", "agent_reports_*.csv", "*_emerged_norms.json"] for path in run_reports(run, pattern)]


test_reports.__test__ = False


def norm_runs(folder):
    """Every complete test run's emerged norms file, for the norm content (norms.norm_content): its condition, society, training
    seed, path, environment (by its test episode report; None if unknown) and that environment's cooperative labels"""
    runs = []
    for key, run in complete_runs(folder).items():
        for path in run_reports(run, "*_emerged_norms.json"):
            environment = environments.norm_environment(os.path.dirname(path))
            runs.append({**dict(zip(RUN, key)), "path": path, "environment": environment,
                         "cooperative_labels": None if environment is None else environment.COOPERATIVE_NORM_LABELS})
    return runs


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
    The table with each episode's norm metrics (the environment's norm_metrics: norms.EPISODE_NORM_COLUMNS), from the results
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
    """One row per test episode of a run: the environment's metrics from its agent report (harvest's; Fruit Market's are its episode
    report's), the episode report's columns and the norm metrics (with sweep: the sweep's metrics, and no norms). None without an
    episode report"""
    results, report = test_results(run)
    if results is None:
        return None
    table = _episode_report_table(report)
    metrics = environments.agent_report_metrics(results, sweep)
    if metrics is None:
        return table if sweep else _with_norms(table, results)
    table = metrics.merge(table, on="episode", how="left")
    return table if sweep else _with_norms(table, results)


# ── every run ───────────────────────────────────────────────────

def collect(folder, read, workers=1, expected=None, log=print):
    """
    Every complete test run's tables, {name: the runs' tables one after another, each with the run's society, training_seed,
    test_condition and run}. Runs planned but missing, not complete or without reports, and runs from different machines, are logged.
    read -- read(run), one run's {name: table}, or None if it has no reports; a module's function, as the runs are read in workers processes
    expected -- the planned test runs' folders (expected_test_runs), or None
    """
    for run in expected or []:
        if not os.path.exists(os.path.join(run, RUN_FILE)):
            log(f"missing run: {os.path.relpath(run, folder)}")
    machines, runs = {}, []
    for run in run_folders(folder, "test"):
        status = read_status(run)
        if status != "complete":
            log(f"not included (not complete): {os.path.relpath(run, folder)} ({status})")
            continue
        machine = read_run_record(run).get("machine", {})
        machines.setdefault((machine.get("architecture"), tuple(machine.get("gpus") or [])), []).append(run)
        runs.append(run)
    if len(machines) > 1:
        log("WARNING: runs of this experiment were produced on different architectures or devices: "
            + "; ".join(f"{architecture} GPUs {list(gpus) or 'none'} ({len(its)} runs)" for (architecture, gpus), its in machines.items()))
    tables = {}
    with ProcessPoolExecutor(max(1, workers)) as pool:
        for run, result in zip(runs, pool.map(read, runs) if workers > 1 else map(read, runs)):
            if result is None:
                log(f"not included (no episode report): {os.path.relpath(run, folder)}")
                continue
            config = read_run_record(run)["configuration"]
            for name, table in result.items():
                tables.setdefault(name, []).append(table.assign(test_condition=condition_of(run, folder), society=config["society"],
                                                                training_seed=config["seed"], run=os.path.relpath(run, folder)))
    if not tables:
        raise ValueError(f"no complete test runs in {folder}")
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
