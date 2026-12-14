"""
Fruit Market's analysis: only its norms (docs/norms_analysis.md, Steps 4-7). Its other metrics are its episode report's own columns
(fm_model_episode_reports), which the shared analysis takes as they are (environments/__init__.py), so this module has no agent-report
metrics (no AGENT_REPORTS or episode_metrics) and no main metrics: it gives the norm analysis (norm_analysis.py) what is Fruit Market's.
    norm_metrics(emerged_norms_path) -- each episode's norm metrics, with Fruit Market's cooperative labels
    COOPERATIVE_NORM_LABELS -- offer generous and offer fair (src/fruit_market/labels.py, which the model uses too)
    NEED_FEATURES -- which antecedent features say another player is in need: the minimum of the others' well-being in its lowest
        bucket; else hungry_players_nearby above its lowest (players within the trading radius whose hunger has reached 1); else the
        well-being summaries, as Harvest's (Step 6, Cooperative norms in Fruit Market). Offers are untargeted, so need-based means "offered
        while someone is in need", not "offered to the one in need"
    EPISODE_LENGTH -- the episode report's end step; NORM_OUTCOMES -- the episode report's Gini, minimum and mean of the players'
        well-being (the ethics module's quantity; the mean is the total over a fixed number of players)
"""
from src.data_analysis import norm_analysis
from src.fruit_market.labels import COOPERATIVE_NORM_LABELS as LABELS

NAME = "fruit_market"
EPISODE_REPORTS = "fm_model_episode_reports_*.csv"
NORM_METRICS = norm_analysis.EPISODE_NORM_COLUMNS
#no main, selection or table metrics: its episode report's own columns are analysed as they are
MAIN_METRICS = []
LOWER_IS_BETTER = set()
SELECTION_METRICS = []
TABLES = []
DESCRIPTIVE_METRICS = list(norm_analysis.NORM_METRICS)
COOPERATIVE_NORM_LABELS = frozenset(LABELS)
NEED_FEATURES = [("min_other_well_being", "lowest"), ("hungry_players_nearby", "above_lowest"), ("others_low_well_being", "any_low"),
                 ("mean_other_well_being", "lowest")]
#the shared table's columns (the episode report's, prefixed episode_)
EPISODE_LENGTH = "episode_end_step"
NORM_OUTCOMES = {"inequality": "episode_gini_well_being", "minimum": "episode_min_well_being", "total": "episode_mean_well_being"}


def norm_metrics(emerged_norms_path):
    """Each episode's norm metrics (norm_analysis.episode_norm_metrics), offer generous and offer fair cooperative"""
    return norm_analysis.episode_norm_metrics(emerged_norms_path, COOPERATIVE_NORM_LABELS)
