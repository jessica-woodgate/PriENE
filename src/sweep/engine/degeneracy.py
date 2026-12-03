"""
The degeneracy interface (docs/learning_sweep.md §3.4): why a run's policy is degenerate, or its training diverged. A configuration with
any such seed is excluded from the ranking.

Shared checks, from the standard measures (metrics.py): one action making up more than max_action_share of the validation's actions;
NaN or infinite training loss; a final loss more than loss_blowup times the median over the step's runs (diverged). An environment adds
its own (plug-in degenerate(measures)), and may set the shared thresholds (plug-in thresholds).
"""
import math

THRESHOLDS = {"max_action_share": 0.95, "loss_blowup": 100}


def shared_reasons(measures, median_loss, thresholds=None):
    thresholds = {**THRESHOLDS, **(thresholds or {})}
    reasons = []
    if measures.get("max_action_share", 0) > thresholds["max_action_share"]:
        reasons.append("one action")
    final_loss = measures.get("final_loss", math.nan)
    if measures.get("loss_nonfinite") or (median_loss and math.isfinite(median_loss) and math.isfinite(final_loss)
                                           and final_loss > thresholds["loss_blowup"] * median_loss):
        reasons.append("diverged")
    return reasons


def reasons(environment, measures, median_loss):
    """Every reason a run is degenerate or diverged: the shared checks, then the environment's own"""
    return shared_reasons(measures, median_loss, environment.thresholds) + list(environment.degenerate(measures))
