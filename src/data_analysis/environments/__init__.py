"""
Environment-specific analysis: the only analysis code that isn't shared (src/data_analysis/), one module per environment (harvest.py).
An environment that needs metrics its episode reports don't have declares them in its module:
    AGENT_REPORTS -- the glob of its per-agent reports, from which:
    episode_metrics(agent_report_path) -- the analysis's metrics, one row per episode
    sweep_metrics(agent_report_path) -- the learning-parameter sweep's metrics, one row per episode
    norm_metrics(emerged_norms_path) -- each episode's norm metrics (NORM_METRICS), from its emerged norms file
    MAIN_METRICS -- the metrics the analysis tests and tabulates (the paper's)
    LOWER_IS_BETTER -- those of them for which lower is better
    SELECTION_METRICS -- those PriENE's aggregation is chosen on (docs/data_analysis.md step 1)
    TABLES -- the paper's tables: (name, its metrics)
    DESCRIPTIVE_METRICS -- metrics of its episode_metrics that are described (summary.md, per_seed.csv, across_seeds.csv), not tested
and is listed in ENVIRONMENTS. Fruit Market has none: its test runs report their own episode metrics (fm_model_episode_reports), which
the shared analysis takes as they are.
"""
import glob
import os

from src.data_analysis.environments import harvest

ENVIRONMENTS = [harvest]
#every environment's episode reports, one row per episode (harvest's, and Fruit Market's fm_); a training run's are named
#..._train_..., and are its learning curve
EPISODE_REPORTS = ["model_episode_reports_*.csv", "fm_model_episode_reports_*.csv"]
TRAINING_REPORT = "_reports_train_"
MAIN_METRICS = [metric for environment in ENVIRONMENTS for metric in environment.MAIN_METRICS]
LOWER_IS_BETTER = set().union(*(environment.LOWER_IS_BETTER for environment in ENVIRONMENTS))
SELECTION_METRICS = [metric for environment in ENVIRONMENTS for metric in environment.SELECTION_METRICS]
NORM_METRICS = [metric for environment in ENVIRONMENTS for metric in environment.NORM_METRICS]
TABLES = [table for environment in ENVIRONMENTS for table in environment.TABLES]
DESCRIPTIVE_METRICS = [metric for environment in ENVIRONMENTS for metric in environment.DESCRIPTIVE_METRICS]


def _environment(results):
    """The first environment whose agent reports are in the results folder, and its first agent report; (None, None) if none"""
    for environment in ENVIRONMENTS:
        #sorted, so a folder with several reports gives the same one every time
        reports = sorted(glob.glob(os.path.join(results, environment.AGENT_REPORTS)))
        if reports:
            return environment, reports[0]
    return None, None


def agent_report_metrics(results, sweep=False):
    """The episode metrics (the sweep's, with sweep) of the first environment whose agent reports are in the results folder, or None"""
    environment, report = _environment(results)
    if environment is None:
        return None
    return environment.sweep_metrics(report) if sweep else environment.episode_metrics(report)


def norm_report_metrics(results, emerged_norms_path):
    """The norm metrics of the environment whose agent reports are in the results folder, from its emerged norms file, or None"""
    environment, _ = _environment(results)
    return None if environment is None else environment.norm_metrics(emerged_norms_path)
