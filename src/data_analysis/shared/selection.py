"""
Which aggregation is PriENE (docs/data_analysis.md, step 1): a Borda count. Each of the environment's SELECTION_METRICS has one vote, which
ranks the aggregations by their mean over the training seeds of their run means; an aggregation gets a point for each one it is ranked
above, and the most points wins. That is the lowest mean rank over the metrics (points = metrics x (aggregations - mean rank)), which is
how the code compares them.
"""
import numpy as np
import pandas as pd

from src.data_analysis.environments import LOWER_IS_BETTER, SELECTION_METRICS
from src.data_analysis.shared.statistics import averaged_over_conditions


def metric_ranks(means):
    """Each society's rank on each metric (societies x metrics of means): 1 = best in the metric's direction, ties sharing the mean rank"""
    ranked = means.copy()
    for metric in means.columns:
        ranked[metric] = means[metric].rank(ascending=metric in LOWER_IS_BETTER, method="average")
    return ranked


def _lowest(values):
    """The societies with the lowest value (mean ranks are multiples of 1/(2 x metrics), so rounding only removes float noise)"""
    rounded = values.round(9)
    return sorted(rounded[rounded == rounded.min()].index)


def _highest(values):
    rounded = values.round(9)
    return sorted(rounded[rounded == rounded.max()].index)


def choose_priene(means, sds):
    """
    The rule on one set of means (societies x metrics; sds: each metric's pooled within-run sd of a test episode, by society x
    metric, or None). The lowest mean rank over the metrics (the most Borda points) wins. Ties: the tied societies are ranked again among
    themselves and their mean ranks compared, again while that shrinks the tied set (with two left, the one better on more metrics); then
    the larger total standardised advantage over the tied set (the sum over metrics of the society's mean minus the tied set's mean, over
    the tied set's pooled within-run sd, signed so positive is better); else the tie is unresolved and every tied society is PriENE.
    Returns {"chosen": [societies], "tie_break": none, rerank_round_<k>, standardized_advantage or unresolved, "tied_set": the societies
    tied on the first mean ranks, "rounds": [each round's mean ranks], "advantage": the standardised advantages, if used}
    """
    rounds = [metric_ranks(means).mean(axis=1)]
    tied = _lowest(rounds[0])
    result = {"tied_set": tied, "rounds": rounds, "advantage": None}
    if len(tied) == 1:
        return {**result, "chosen": tied, "tie_break": "none"}
    while True:
        rounds.append(metric_ranks(means.loc[tied]).mean(axis=1))
        narrower = _lowest(rounds[-1])
        if len(narrower) == 1:
            return {**result, "chosen": narrower, "tie_break": f"rerank_round_{len(rounds) - 1}"}
        if len(narrower) == len(tied):
            break
        tied = narrower
    among = means.loc[tied]
    sign = pd.Series([-1.0 if metric in LOWER_IS_BETTER else 1.0 for metric in means.columns], index=means.columns)
    pooled = np.sqrt((sds.loc[tied] ** 2).mean(axis=0)) if sds is not None else pd.Series(np.nan, index=means.columns)
    scaled = (among - among.mean(axis=0)).div(pooled.where(pooled > 0)).mul(sign, axis=1)
    advantage = scaled.sum(axis=1, min_count=1)
    result["advantage"] = advantage
    if advantage.notna().all():
        top = _highest(advantage)
        if len(top) == 1:
            return {**result, "chosen": top, "tie_break": "standardized_advantage"}
        tied = top
    return {**result, "chosen": tied, "tie_break": "unresolved"}


def selection_inputs(group):
    """
    What choose_priene takes from run means (per_seed's rows; one condition's, or one seed's): each society's mean of its run means
    on each metric, and its within-run sd of a test episode pooled over its runs (as d_episode pools it; None without an sd column)
    """
    wide = lambda frame, column: frame.pivot_table(index="society", columns="metric", values=column, aggfunc="mean")
    sds = np.sqrt(wide(group.assign(variance=group["sd"] ** 2), "variance")) if "sd" in group else None
    return wide(group, "mean"), sds


def selection(seed_means, aggregations, metrics=SELECTION_METRICS):
    """
    Which aggregation is PriENE in each condition (choose_priene on the aggregations' means over seeds, and their within-run
    sds pooled over seeds). Also, as a check of how stable the choice is: the same rule applied to each training seed on its own, and in
    how many of the seeds each aggregation would have been chosen (an unresolved tie in a seed counts for each tied aggregation, and
    seed_ties says in how many seeds that happened). Columns: selected (every tied aggregation, if the tie is unresolved), borda_points,
    mean_rank, tie_break, tied_set, mean_rank_round_<k> (each round's mean rank, among the societies still tied), standardized_advantage
    """
    rows = []
    data = seed_means[seed_means["society"].isin(aggregations) & seed_means["metric"].isin(metrics)]
    for condition, group in data.groupby("test_condition"):
        means, sds = selection_inputs(group)
        decision = choose_priene(means, sds)
        overall = metric_ranks(means)
        mean_rank = decision["rounds"][0]
        points = (len(overall) - overall).sum(axis=1)
        firsts = (overall == 1).sum(axis=1)
        chosen_by_seed, seed_ties = [], 0
        for _, seed_group in group.groupby("training_seed"):
            seed_decision = choose_priene(*selection_inputs(seed_group))
            chosen_by_seed += seed_decision["chosen"]
            seed_ties += seed_decision["tie_break"] == "unresolved"
        chosen = decision["chosen"]
        later = {}
        for k, ranks in enumerate(decision["rounds"][1:], start=1):
            later.update({(k, s): r for s, r in ranks.items()})
        order = chosen + sorted((s for s in mean_rank.index if s not in chosen), key=lambda s: (mean_rank[s], s))
        for society in order:
            advantage = decision["advantage"]
            rows.append({"test_condition": condition, "aggregation": society, "selected": society in chosen, "borda_points": points[society],
                         "mean_rank": mean_rank[society], "metrics_ranked_first": int(firsts[society]),
                         "tied_with_selected": society not in chosen and society in decision["tied_set"],
                         "seeds_chosen_in": chosen_by_seed.count(society), "seeds": group["training_seed"].nunique(),
                         "tie_break": decision["tie_break"], "tied_set": ";".join(decision["tied_set"]),
                         **{f"mean_rank_round_{k}": later.get((k, society), np.nan) for k in range(1, len(decision["rounds"]))},
                         "standardized_advantage": np.nan if advantage is None else advantage.get(society, np.nan),
                         "seed_ties": seed_ties,
                         **{f"rank_{metric}": overall.loc[society, metric] for metric in overall.columns}})
    return pd.DataFrame(rows)


def selection_everywhere(seed_means, aggregations, metrics=SELECTION_METRICS):
    """selection in each condition, and over all of them (each run's mean over the conditions, then the same vote)"""
    return pd.concat([selection(seed_means, aggregations, metrics), selection(averaged_over_conditions(seed_means), aggregations, metrics)],
                     ignore_index=True)


def as_tuple(value):
    """A condition's PriENE as a tuple of aggregations (None: none; one name: that one)"""
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def chosen_priene(chosen_table):
    """{condition: (the aggregations chosen as PriENE)} from selection's table (several if a tie is unresolved)"""
    selected = chosen_table[chosen_table["selected"]]
    return {condition: tuple(group["aggregation"]) for condition, group in selected.groupby("test_condition", sort=False)}


def mark_priene(contrasts, chosen):
    """The contrasts of every aggregation (statistics.society_tests) with the column priene: the rows of the
    aggregations chosen as PriENE ({condition: (aggregations)}). The tests don't depend on the choice, only which rows are PriENE's"""
    marked = contrasts.copy()
    marked.insert(2, "priene", [a in as_tuple(chosen.get(c)) for c, a in zip(marked["test_condition"], marked["society_a"])])
    return marked
