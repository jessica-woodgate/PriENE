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
import json
import math
import os
import pandas as pd
from ...run_record import find_report, results_folders
from . import SweepError

#a training run's learning, from its convergence record (src/convergence.py; run.py --until-converged)
CONVERGED = "converged"
CAPPED = "stopped at its cap"
NOT_YET = "not converged yet"
NOT_ASSESSED = "not assessed"


def learning(train_folder):
    """
    A training run's learning, from its convergence record (convergence_<name>.json beside its episode report): CONVERGED, CAPPED (it
    reached the cap without converging), NOT_YET, or NOT_ASSESSED (no record: not trained with --until-converged, or not started)
    """
    for results in results_folders(train_folder):
        if os.path.isdir(results):
            records = sorted(name for name in os.listdir(results) if name.startswith("convergence_") and name.endswith(".json"))
            if records:
                with open(os.path.join(results, records[0])) as file:
                    record = json.load(file)
                return CONVERGED if record.get("converged") else CAPPED if "stopped" in record else NOT_YET
    return NOT_ASSESSED


def training_report(folder, prefix=""):
    """A training run's episode report so far (None before it has one); prefix: its environment's report prefix (Environment.report_prefix)"""
    path = find_report(folder, prefix + "model_episode_reports_")
    if path is None:
        return None
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    return frame if len(frame) else None


def training_measures(train_folder, final_episodes, converged, prefix=""):
    """The standard measures of a training run (its episode report's mean_loss); converged as the stopping rule recorded it"""
    report = training_report(train_folder, prefix)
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
