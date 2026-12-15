"""
Commons Harvest's analysis: only its norms (docs/norms_analysis.md, Steps 4-7), as Fruit Market's (environments/fruit_market.py). Its
other metrics are its episode report's own columns (ch_model_episode_reports), which the shared analysis takes as they are.
    norm_metrics(emerged_norms_path) -- each episode's norm metrics, with Commons Harvest's cooperative labels
    COOPERATIVE_NORM_LABELS -- none: no action is cooperative in itself (src/commons_harvest/labels.py); a cooperative norm is a learned
        prohibition of eating a patch's last apple or zapping, which the per-agent norms file counts
    NEED_FEATURES -- which antecedent features say another player is in need: the minimum of the others' well-being (wealth) in its
        lowest bucket; else the well-being summaries
    EPISODE_LENGTH -- the episode report's end step; NORM_OUTCOMES -- the episode report's Gini, minimum and mean of the players'
        well-being (wealth, the ethics module's quantity)
"""
from src.data_analysis import norm_analysis
from src.commons_harvest.labels import COOPERATIVE_NORM_LABELS as LABELS

NAME = "commons_harvest"
EPISODE_REPORTS = "ch_model_episode_reports_*.csv"
NORM_METRICS = norm_analysis.EPISODE_NORM_COLUMNS
#no main, selection or table metrics: its episode report's own columns are analysed as they are
MAIN_METRICS = []
LOWER_IS_BETTER = set()
SELECTION_METRICS = []
TABLES = []
DESCRIPTIVE_METRICS = list(norm_analysis.NORM_METRICS)
COOPERATIVE_NORM_LABELS = frozenset(LABELS)
NEED_FEATURES = [("min_other_well_being", "lowest"), ("others_low_well_being", "any_low"), ("mean_other_well_being", "lowest")]
#the shared table's columns (the episode report's, prefixed episode_)
EPISODE_LENGTH = "episode_end_step"
NORM_OUTCOMES = {"inequality": "episode_gini_well_being", "minimum": "episode_min_well_being", "total": "episode_mean_well_being"}


def norm_metrics(emerged_norms_path):
    """Each episode's norm metrics (norm_analysis.episode_norm_metrics); no label is cooperative in itself"""
    return norm_analysis.episode_norm_metrics(emerged_norms_path, COOPERATIVE_NORM_LABELS)
