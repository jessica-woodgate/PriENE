"""
Selection (docs/learning_sweep.md §1, docs/harvest_sweep.md §3.2): each run's score, and the configurations ranked by a rule set.

score(run) = mean over the primary metrics of (the run's validation mean / the reference configuration's mean over its seeds); for a
metric where lower is better, the reference's over the run's. A configuration's score is the mean over its validated seeds.

A configuration is excluded if any seed stopped early (ranked last), isn't validated yet (not ranked), or is degenerate or diverged
(src/sweep/engine/degeneracy.py). The best eligible configuration and those within one pooled standard error of it
(sqrt(sd_best^2/n_best + sd^2/n)) are tied; the tie goes by the rule set's tie-breaks, in order.

Rule sets:
    learning_sweep           the method for every environment (docs/learning_sweep.md §1): ties by lower sd, all seeds converged, fewer
                             training episodes, fewer parameters changed from c00, then the smaller network, batch and buffer; a run is
                             diverged by itself (degeneracy.py)
    harvest_step_a_2026_11   harvest's approved step A (docs/harvest_sweep.md §3.2), to re-rank its results: the same, with the higher
                             final training reward as a tie-break after training episodes, and a configuration diverged if its mean
                             final loss is over LOSS_BLOWUP times the median of the configurations'
    fruit_market_step_a_2026_11   Fruit Market's approved step A (docs/fruit_market_sweep.md §3.2), to re-rank its pilots' results
                             (rank_fruit_market_step_a_2026_11)
"""
import math
import numpy as np
import pandas as pd

LOSS_BLOWUP = 100
STOPPED_EARLY = "stopped early"
NOT_VALIDATED = "not every seed validated"
SIZE = [("hidden_units", True), ("batch_size", True), ("max_experiences", True)]
RULES = {
    "learning_sweep": {"ties": [("sd", True), ("all_converged", False), ("episodes", True), ("changes", True), *SIZE],
                       "divergence": "per_run"},
    "harvest_step_a_2026_11": {"ties": [("sd", True), ("all_converged", False), ("episodes", True), ("final_reward", False),
                                        ("changes", True), *SIZE],
                               "divergence": "configuration_mean"},
}


def rank_fruit_market_step_a_2026_11(table):
    """
    Fruit Market's approved step A (docs/fruit_market_sweep.md §3.2), to re-rank its results: table has one row per configuration (its
    score, the raw last-episodes substrate reward, sd, seeds_done, excluded, never_trades, convergence_episode, changes, hidden_units,
    batch_size). Tied within one standard error sqrt(sd_best^2/n + sd^2/n), n the best's seeds; ties by lower sd, trading, earlier
    convergence, fewer changes, then size; every configuration numbered, excluded ones after the eligible
    """
    eligible = table[(table["excluded"] == "") & table["score"].notna()]
    if eligible.empty:
        return table.assign(rank=np.nan, tied_with_best=False)
    best = eligible.loc[eligible["score"].idxmax()]
    n = max(int(best["seeds_done"]), 1)

    def standard_error(row):
        return math.sqrt((best["sd"] if not np.isnan(best["sd"]) else 0) ** 2 / n + (row["sd"] if not np.isnan(row["sd"]) else 0) ** 2 / n)
    table = table.assign(tied_with_best=[bool(row["excluded"] == "" and not np.isnan(row["score"]) and best["score"] - row["score"]
                                              <= standard_error(row)) for _, row in table.iterrows()])
    tied = table[table["tied_with_best"]].sort_values(["sd", "never_trades", "convergence_episode", "changes", "hidden_units", "batch_size"],
                                                      na_position="last")
    rest = (table[~table["tied_with_best"]].assign(is_excluded=lambda frame: frame["excluded"] != "")
            .sort_values(["is_excluded", "score"], ascending=[True, False]).drop(columns="is_excluded"))
    ranked = pd.concat([tied, rest], ignore_index=True)
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked


def scores(results, primary, reference, lower_is_better=()):
    """Each run's score (a column added to results, one row per run with label, validated and the primary metrics)"""
    base = results[(results["label"] == reference) & results["validated"]]
    if base.empty or any(metric not in results for metric in primary):
        return results.assign(score=np.nan)
    ratios = [base[m].mean() / results[m] if m in lower_is_better else results[m] / base[m].mean() for m in primary]
    return results.assign(score=sum(ratios) / len(ratios))


def rank(results, rule="learning_sweep", carried=(), means=()):
    """
    The configurations ranked (one row each). results: one row per run with label, seed, stopped (bool), validated (bool), degenerate
    (reasons joined by "; ", or ""), score, episodes, converged (bool), changes, and the parameters; final_loss and final_reward if the rule
    uses them. carried: columns copied from each configuration's first run (e.g. its parameters); means: columns averaged over its validated
    seeds (e.g. the primary metrics)
    """
    rule = RULES[rule]
    median_loss = results.groupby("label")["final_loss"].mean().median() if "final_loss" in results else np.nan
    rows = []
    for label, group in results.groupby("label", sort=True):
        validated = group[group["validated"]]
        n = len(validated)
        first = group.iloc[0]
        row = {"label": label, **{name: first[name] for name in carried}, "seeds": len(group), "validated": n,
               "score": validated["score"].mean() if n else np.nan, "sd": validated["score"].std(ddof=1) if n > 1 else np.nan,
               **{name: validated[name].mean() if n else np.nan for name in means},
               "all_converged": bool(group["converged"].all()), "episodes": group["episodes"].mean() if "episodes" in group else np.nan,
               "final_reward": group["final_reward"].mean() if "final_reward" in group else np.nan, "changes": int(first["changes"])}
        excluded = []
        if group["stopped"].any():
            excluded.append(STOPPED_EARLY)
        elif n < len(group):
            excluded.append(NOT_VALIDATED)
        if (group["degenerate"] != "").any():
            excluded.append("degenerate: " + ", ".join(sorted({r for d in group["degenerate"] if d for r in d.split("; ")})))
        if rule["divergence"] == "configuration_mean" and not np.isnan(median_loss) and group["final_loss"].mean() > LOSS_BLOWUP * abs(median_loss):
            excluded.append("loss blew up")
        row["excluded"] = "; ".join(excluded)
        rows.append(row)
    table = pd.DataFrame(rows)
    eligible = table[(table["excluded"] == "") & table["score"].notna()]
    table["tied_with_best"] = False
    if not eligible.empty:
        best = eligible.loc[eligible["score"].idxmax()]

        def error(row):
            return math.sqrt(np.nan_to_num(best["sd"]) ** 2 / best["validated"] + np.nan_to_num(row["sd"]) ** 2 / max(row["validated"], 1))
        table["tied_with_best"] = [bool(row["excluded"] == "" and not np.isnan(row["score"]) and best["score"] - row["score"] <= error(row))
                                   for _, row in table.iterrows()]
    keys = [(name, ascending) for name, ascending in rule["ties"] if name in table]
    tied = table[table["tied_with_best"]].sort_values([k for k, _ in keys], ascending=[a for _, a in keys], na_position="last")
    rest = table[~table["tied_with_best"]].copy()
    #then: eligible by score; excluded; not yet validated; stopped early last
    rest["order"] = [0 if e == "" else 3 if STOPPED_EARLY in e else 2 if NOT_VALIDATED in e else 1 for e in rest["excluded"]]
    rest = rest.sort_values(["order", "score"], ascending=[True, False], na_position="last").drop(columns="order")
    ranked = pd.concat([tied, rest], ignore_index=True)
    ranked["rank"] = [i + 1 if row["excluded"] == "" and not np.isnan(row["score"]) else np.nan for i, (_, row) in enumerate(ranked.iterrows())]
    return ranked
