"""
Environment-specific analysis: the only analysis code that isn't shared (src/data_analysis/), one module per environment (harvest.py).
An environment that needs metrics its episode reports don't have declares them in its module:
    AGENT_REPORTS -- the glob of its per-agent reports, from which:
    episode_metrics(agent_report_path) -- one row per episode, with its metrics
    MAIN_METRICS -- the metrics the analysis models and tabulates (the paper's)
    LOWER_IS_BETTER -- those of them for which lower is better
and is listed in ENVIRONMENTS. Fruit Market has none: its test runs report their own episode metrics (fm_model_episode_reports), which
the shared analysis takes as they are.
"""
import glob
import os

from src.data_analysis.environments import harvest

ENVIRONMENTS = [harvest]
MAIN_METRICS = [metric for environment in ENVIRONMENTS for metric in environment.MAIN_METRICS]
LOWER_IS_BETTER = set().union(*(environment.LOWER_IS_BETTER for environment in ENVIRONMENTS))


def agent_report_metrics(results):
    """The episode metrics of the first environment whose agent reports are in the results folder (from its first one), or None"""
    for environment in ENVIRONMENTS:
        reports = glob.glob(os.path.join(results, environment.AGENT_REPORTS))
        if reports:
            return environment.episode_metrics(reports[0])
    return None
