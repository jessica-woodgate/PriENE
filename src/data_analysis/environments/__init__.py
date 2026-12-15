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
    CALCULATIONS, ORIGINAL_CALCULATION, calculation_tables(agent_report_path) -- (optional) the ways of computing its metrics
        (docs/data_analysis.md, "Ways of computing the metrics"): {name: {"metrics": the main metrics it computes its own way, "base":
        the calculation whose metrics it uses for the rest (None: the shared ones), "level": "episode" or "agent", "statistic": for
        an agent-level one, its run's value from the agent-episode values, "description"}}; the original's name; and every
        calculation's metrics from one agent report ({"shared", "episodes", "agents", "days", "checks"}, harvest.calculation_tables)
and is listed in ENVIRONMENTS. Fruit Market has no agent-report metrics: its test runs report their own episode metrics
(fm_model_episode_reports), which the shared analysis takes as they are, as one calculation (DEFAULT_CALCULATION) that has all of them.
Every environment gives its norms (docs/norms_analysis.md, Steps 4-7; the shared code is src/data_analysis/norm_analysis.py):
    NAME, EPISODE_REPORTS -- its name (as an antecedent artefact records it) and its test runs' episode reports, by which a results
        folder's environment is known (norm_environment)
    norm_metrics(emerged_norms_path), NORM_METRICS -- each episode's norm metrics, and their columns
    COOPERATIVE_NORM_LABELS, NEED_FEATURES, EPISODE_LENGTH, NORM_OUTCOMES -- see norm_analysis.py
Every norm metric is descriptive (DESCRIPTIVE_METRICS), never a main or selection metric.
"""
import glob
import os

from src.data_analysis import norm_analysis
from src.data_analysis.environments import commons_harvest, fruit_market, harvest

ENVIRONMENTS = [harvest, fruit_market, commons_harvest]
#every environment's episode reports, one row per episode (harvest's, and Fruit Market's fm_); a training run's are named
#..._train_..., and are its learning curve
EPISODE_REPORTS = [environment.EPISODE_REPORTS for environment in ENVIRONMENTS]
TRAINING_REPORT = "_reports_train_"


def _every(name):
    """Every environment's list called name, in ENVIRONMENTS' order, each metric once"""
    return list(dict.fromkeys(metric for environment in ENVIRONMENTS for metric in getattr(environment, name)))


MAIN_METRICS = _every("MAIN_METRICS")
LOWER_IS_BETTER = set().union(*(environment.LOWER_IS_BETTER for environment in ENVIRONMENTS))
SELECTION_METRICS = _every("SELECTION_METRICS")
NORM_METRICS = _every("NORM_METRICS")
TABLES = [table for environment in ENVIRONMENTS for table in environment.TABLES]
DESCRIPTIVE_METRICS = _every("DESCRIPTIVE_METRICS")
#metrics whose run value isn't a mean over its episodes (the cooperative proportion, a ratio of sums: norm_analysis), left out of the
#episodes' long table and computed per run instead
RUN_LEVEL_METRICS = norm_analysis.RUN_LEVEL_METRICS
#the ways of computing the metrics: every environment's (harvest's); an experiment whose reports no environment computes (Fruit
#Market's) has one, DEFAULT_CALCULATION, with every metric its episode reports give
DEFAULT_CALCULATION = "reported"
CALCULATIONS = {name: spec for environment in ENVIRONMENTS for name, spec in getattr(environment, "CALCULATIONS", {}).items()}
#the per-step variables' labels, for the trajectories' axes
TRAJECTORY_LABELS = {variable: label for environment in ENVIRONMENTS
                     for variable, label in getattr(environment, "STEP_VARIABLE_LABELS", {}).items()}
ORIGINAL_CALCULATION = next((environment.ORIGINAL_CALCULATION for environment in ENVIRONMENTS if hasattr(environment, "ORIGINAL_CALCULATION")),
                            DEFAULT_CALCULATION)


def _environment(results):
    """The first environment whose agent reports are in the results folder, and its first agent report; (None, None) if none (Fruit
    Market's metrics aren't from its agent reports, so it is never found here)"""
    for environment in [e for e in ENVIRONMENTS if hasattr(e, "AGENT_REPORTS")]:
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


def agent_report_calculations(results):
    """Every metric calculation's tables (calculation_tables) of the first environment whose agent reports are in the results folder,
    or None (no such reports, or an environment with no calculations)"""
    environment, report = _environment(results)
    if environment is None or not hasattr(environment, "calculation_tables"):
        return None
    return environment.calculation_tables(report)


def norm_environment(results):
    """The environment whose test episode reports are in the results folder (EPISODE_REPORTS; a training run's aren't counted), or None"""
    for environment in ENVIRONMENTS:
        reports = glob.glob(os.path.join(results, environment.EPISODE_REPORTS))
        if any(TRAINING_REPORT not in os.path.basename(path) for path in reports):
            return environment
    return None


def by_name(name):
    """The environment an antecedent artefact names (its NAME), or None"""
    return next((environment for environment in ENVIRONMENTS if environment.NAME == name), None)


def norm_report_metrics(results, emerged_norms_path):
    """The norm metrics of the environment whose test episode reports are in the results folder, from its emerged norms file, or None
    (no such reports: its cooperative labels aren't known)"""
    environment = norm_environment(results)
    return None if environment is None else environment.norm_metrics(emerged_norms_path)
