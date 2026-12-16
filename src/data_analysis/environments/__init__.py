"""
Environment-specific analysis: the only analysis code that isn't shared (src/data_analysis/shared/), one module per environment, listed in
ENVIRONMENTS. An environment with main metrics (harvest.py, the example to follow) can be analysed by multiseed_analysis, and declares:
    AGENT_REPORTS -- the glob of its per-agent reports, from which:
    episode_metrics(agent_report_path, extra) -- the analysis's metrics, one row per episode, and the extra variables'
    read_agent_report(agent_report_path, extra), step_values(agents, extra), step_metrics(steps, extra), step_days(step_table, extra) --
        its agents' variables at every step, and M1-M4 of them (shared/step_metrics.py)
    sweep_metrics(agent_report_path) -- the learning-parameter sweep's metrics, one row per episode
    MAIN_METRICS -- the metrics the analysis tests
    LOWER_IS_BETTER -- those of them for which lower is better
    SELECTION_METRICS -- those PriENE's aggregation is chosen on, one Borda vote each (docs/data_analysis.md step 1)
    DESCRIPTIVE_METRICS -- metrics of its episode_metrics that are described by norm_analysis, not tested
    STATISTICS, STEP_VARIABLES, EXTRA_VARIABLES, EXTRA_METRICS, DUPLICATES, VARIABLE_LABELS, TABLE_METRICS, SHEET_VARIABLES, SUMMED_VARIABLES
        -- its metrics' names and their places in the tables and figures (explained in harvest.py)
Fruit Market and Commons Harvest have no main metrics yet (empty lists), so multiseed_analysis refuses them; norm_analysis takes their
episode reports' own columns as they are.
Every environment gives its norms (docs/norms_analysis.md, Steps 4-7; the shared code is src/data_analysis/shared/norms.py):
    NAME, EPISODE_REPORTS -- its name (as an antecedent artefact records it) and its test runs' episode reports, by which a results
        folder's environment is known (norm_environment)
    norm_metrics(emerged_norms_path), NORM_METRICS -- each episode's norm metrics, and their columns
    COOPERATIVE_NORM_LABELS, NEED_FEATURES, EPISODE_LENGTH, NORM_OUTCOMES -- see shared/norms.py
Every norm metric is descriptive (DESCRIPTIVE_METRICS), never a main or selection metric.
"""
import glob
import os

from src.data_analysis.environments import commons_harvest, fruit_market, harvest
from src.data_analysis.shared import norms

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
DESCRIPTIVE_METRICS = _every("DESCRIPTIVE_METRICS")
#metrics whose run value isn't a mean over its episodes (the cooperative proportion, a ratio of sums: shared/norms.py), left out of the
#episodes' long table and computed per run instead
RUN_LEVEL_METRICS = norms.RUN_LEVEL_METRICS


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
