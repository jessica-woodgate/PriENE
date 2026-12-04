"""
The metrics interface (docs/learning_sweep.md §3.3): what the engine reads from a run, whatever its environment.

An environment plug-in turns a validation run's reports into one row per validation episode (episode_table: the column episode, then
its primary and reported metrics, named by the plug-in), and its validation's behaviour into run-level measures with standard names
(below). The engine scores, ranks, summarises and plots from these alone.

Standard run-level measures:
    max_action_share    the largest share of any one action over the validation's agent-steps (0-1)
    loss_nonfinite      whether training's loss was ever NaN or infinite
    final_loss          training's mean loss over its last final_episodes episodes
    training_episodes   the episodes training ran
    converged           whether training stopped because its learning converged (not at its cap or budget)
"""
import math
import pandas as pd
from ...run_record import find_report
from . import SweepError

STANDARD_MEASURES = ["max_action_share", "loss_nonfinite", "final_loss", "training_episodes", "converged"]


def training_report(folder):
    """A training run's episode report so far (None before it has one)"""
    path = find_report(folder, "model_episode_reports_") or find_report(folder, "fm_model_episode_reports_")
    if path is None:
        return None
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    return frame if len(frame) else None


def training_measures(train_folder, final_episodes, converged):
    """The standard measures of a training run (its episode report's mean_loss); converged as the stopping rule recorded it"""
    report = training_report(train_folder)
    if report is None:
        return {"loss_nonfinite": False, "final_loss": math.nan, "training_episodes": 0, "converged": bool(converged)}
    loss = report["mean_loss"].astype(float)
    return {"loss_nonfinite": bool((~loss.apply(math.isfinite)).any()), "final_loss": float(loss.tail(final_episodes).mean()),
            "training_episodes": int(report["episode"].iloc[-1]), "converged": bool(converged)}


def check_episode_table(table, primary_metrics):
    """An environment's episode table must give episode and every primary metric"""
    missing = [column for column in ["episode", *primary_metrics] if column not in table.columns]
    if missing:
        raise SweepError(f"the episode table doesn't give {missing}")
    return table
