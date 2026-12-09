"""
Step 1's choice of PriENE (src/data_analysis/multiseed_analysis.py: choose_priene, selection; docs/data_analysis.md): the lowest mean
rank over the selection metrics; a tie broken by ranking the tied aggregations again among themselves (repeatedly, while the tied set
shrinks), then by the larger standardised advantage over the tied set, and otherwise left unresolved, every tied aggregation being
PriENE. The same rule per condition, over all conditions and in each seed of the stability check.
"""
import numpy as np
import pandas as pd
import pytest

from src.data_analysis import multiseed_analysis as msa

#higher is better on these; M1 (inequality) is lower-is-better
HIGHER = ["M4_total_berries", "M2_minimum_berries", "M3_maximum_berries", "M4_total_days_left", "M2_minimum_days_left",
          "M3_maximum_days_left"]
LOWER = "M1_inequality_berries"


def seed_means(values, sd=1.0, seeds=(1, 2, 3), condition="basic_noseasons"):
    """per_seed's table from {society: {metric: mean}} (every seed the same, unless a mean is a list, one per seed); sd: every run's
    within-run sd, or {metric: sd}"""
    rows = []
    for society, by_metric in values.items():
        for metric, mean in by_metric.items():
            for i, seed in enumerate(seeds):
                value = mean[i] if isinstance(mean, list) else mean
                rows.append({"test_condition": condition, "metric": metric, "society": society, "training_seed": seed, "mean": float(value),
                             "median": float(value), "sd": sd.get(metric, 1.0) if isinstance(sd, dict) else sd, "episodes": 10})
    return pd.DataFrame(rows)


def table(values, metrics):
    return pd.DataFrame({m: [values[s][i] for s in values] for i, m in enumerate(metrics)}, index=list(values)).astype(float)


def chosen(selected):
    return msa.chosen_priene(selected)["basic_noseasons"]


def row(selected, aggregation):
    return selected[selected["aggregation"] == aggregation].iloc[0]


def test_no_tie():
    values = {"a": {HIGHER[0]: 9, HIGHER[1]: 9, LOWER: 0.1}, "b": {HIGHER[0]: 5, HIGHER[1]: 5, LOWER: 0.5},
              "c": {HIGHER[0]: 3, HIGHER[1]: 3, LOWER: 0.6}, "d": {HIGHER[0]: 1, HIGHER[1]: 1, LOWER: 0.9}}
    selected = msa.selection(seed_means(values), list(values), [HIGHER[0], HIGHER[1], LOWER])
    assert chosen(selected) == ("a",)
    assert row(selected, "a")["tie_break"] == "none" and row(selected, "a")["tied_set"] == "a"
    assert row(selected, "a")["mean_rank"] == 1.0 and row(selected, "a")["seeds_chosen_in"] == 3
    assert not selected["tied_with_selected"].any()


def test_a_two_way_tie_is_resolved_head_to_head():
    #a and b both average rank 5/3 over all four; between them, a is better on two metrics of three
    metrics = HIGHER[:3]
    values = {"a": [4, 4, 2], "b": [3, 3, 4], "c": [2, 2, 3], "d": [1, 1, 1]}
    decision = msa.choose_priene(table(values, metrics), None)
    assert decision["tied_set"] == ["a", "b"] and decision["chosen"] == ["a"] and decision["tie_break"] == "rerank_round_1"
    assert decision["rounds"][1].to_dict() == pytest.approx({"a": 4 / 3, "b": 5 / 3})
    selected = msa.selection(seed_means({s: dict(zip(metrics, v)) for s, v in values.items()}), list(values), metrics)
    assert chosen(selected) == ("a",) and row(selected, "a")["tie_break"] == "rerank_round_1"
    assert row(selected, "b")["tied_with_selected"] and row(selected, "a")["tied_set"] == "a;b"
    assert row(selected, "b")["mean_rank_round_1"] == pytest.approx(5 / 3)


def test_a_three_way_tie_is_resolved_in_two_rounds():
    #a, c and d all average rank 29/12; among the three, a and c tie (23/12) ahead of d; between a and c, c is better
    metrics = HIGHER
    values = {"a": [1, 3, 4, 1, 4, 3], "b": [3, 2, 1, 2, 1, 4], "c": [3, 1, 4, 1, 4, 4], "d": [4, 2, 3, 4, 2, 1]}
    decision = msa.choose_priene(table(values, metrics), None)
    assert decision["tied_set"] == ["a", "c", "d"]
    assert decision["rounds"][1].to_dict() == pytest.approx({"a": 23 / 12, "c": 23 / 12, "d": 26 / 12})
    assert decision["chosen"] == ["c"] and decision["tie_break"] == "rerank_round_2"
    selected = msa.selection(seed_means({s: dict(zip(metrics, v)) for s, v in values.items()}), list(values), metrics)
    assert chosen(selected) == ("c",)
    assert np.isnan(row(selected, "d")["mean_rank_round_2"]) and row(selected, "a")["mean_rank_round_2"] > row(selected, "c")["mean_rank_round_2"]


def test_a_tie_head_to_head_too_is_resolved_by_standardised_advantage():
    #a and b split the two metrics, among all four and between themselves; a is far ahead on the first, b just ahead on the second
    metrics = HIGHER[:2]
    values = {"a": [10, 1], "b": [1, 2], "c": [0, 0], "d": [-1, -1]}
    decision = msa.choose_priene(table(values, metrics), pd.DataFrame(1.0, index=list(values), columns=metrics))
    assert decision["tie_break"] == "standardized_advantage" and decision["chosen"] == ["a"]
    assert decision["advantage"].to_dict() == pytest.approx({"a": 4.0, "b": -4.0})
    #in units of each metric's within-run sd: with the first metric 100 times as noisy, b's small lead counts for more
    noisy = msa.choose_priene(table(values, metrics), pd.DataFrame({metrics[0]: 100.0, metrics[1]: 1.0}, index=list(values)))
    assert noisy["chosen"] == ["b"] and noisy["tie_break"] == "standardized_advantage"
    selected = msa.selection(seed_means({s: dict(zip(metrics, v)) for s, v in values.items()}), list(values), metrics)
    assert chosen(selected) == ("a",) and row(selected, "a")["standardized_advantage"] == pytest.approx(4.0)
    #lower is better: the advantage is signed so positive is better (b's lower inequality outweighs a's slightly larger total)
    lower_values = {"a": [0.9, 2.0], "b": [0.1, 1.8], "c": [1.0, 0.0], "d": [1.5, -1.0]}
    lower = msa.choose_priene(table(lower_values, [LOWER, metrics[0]]), pd.DataFrame(1.0, index=list(lower_values), columns=[LOWER, metrics[0]]))
    assert lower["tied_set"] == ["a", "b"] and lower["chosen"] == ["b"] and lower["tie_break"] == "standardized_advantage"
    assert lower["advantage"].to_dict() == pytest.approx({"a": -0.3, "b": 0.3})
    #without sds there is no advantage to compare: unresolved
    assert msa.choose_priene(table(lower_values, [LOWER, metrics[0]]), None)["tie_break"] == "unresolved"


def test_identical_aggregations_are_an_unresolved_tie_and_both_are_priene():
    metrics = HIGHER[:3]
    values = {s: dict(zip(metrics, v)) for s, v in {"veto": [5, 5, 5], "optimist": [5, 5, 5], "average": [1, 2, 3], "majoritarian": [0, 0, 0]}.items()}
    selected = msa.selection(seed_means(values), list(values), metrics)
    assert chosen(selected) == ("optimist", "veto")
    assert set(selected[selected["selected"]]["tie_break"]) == {"unresolved"}
    #each seed on its own ties too: counted for both, and as a tie
    assert row(selected, "veto")["seeds_chosen_in"] == 3 and row(selected, "optimist")["seeds_chosen_in"] == 3
    assert row(selected, "veto")["seed_ties"] == 3
    #no alphabetical choice anywhere: PriENE's contrasts are both aggregations'
    contrasts = msa.priene_contrasts(seed_means({**values, "baseline": dict(zip(metrics, [2, 2, 2]))}), list(values),
                                     msa.chosen_priene(selected))
    assert set(contrasts[contrasts["priene"]]["society_a"]) == {"optimist", "veto"}


def test_the_rule_is_the_same_in_each_seed_and_over_all_conditions():
    metrics = HIGHER[:3]
    #seeds 1 and 2: a wins outright; seed 3: a and b tie at first, and b is better head to head
    values = {"a": {metrics[0]: [4, 4, 3], metrics[1]: [4, 4, 3], metrics[2]: [4, 4, 4]},
              "b": {metrics[0]: [3, 3, 4], metrics[1]: [3, 3, 4], metrics[2]: [3, 3, 2]},
              "c": {metrics[0]: [2, 2, 2], metrics[1]: [2, 2, 2], metrics[2]: [2, 2, 3]},
              "d": {metrics[0]: [1, 1, 1], metrics[1]: [1, 1, 1], metrics[2]: [1, 1, 1]}}
    per_condition = seed_means(values)
    assert msa.choose_priene(table({s: [v[m][2] for m in metrics] for s, v in values.items()}, metrics), None)["tie_break"] == "rerank_round_1"
    selected = msa.selection(per_condition, list(values), metrics)
    assert row(selected, "a")["seeds_chosen_in"] == 2 and row(selected, "b")["seeds_chosen_in"] == 1
    two = pd.concat([per_condition, seed_means(values, condition="colours_noseasons")], ignore_index=True)
    overall = msa.selection(msa.averaged_over_conditions(two), list(values), metrics)
    assert msa.chosen_priene(overall) == {msa.ALL_CONDITIONS: ("a",)}
    assert row(overall, "b")["seeds_chosen_in"] == 1


def test_a_tied_priene_is_named_in_its_tables_row():
    metrics = HIGHER[:1]
    levels = pd.DataFrame([{"test_condition": "c", "metric": metrics[0], "society": s, "mean": v, "median_of_seed_means": v}
                           for s, v in [("veto", 2.0), ("optimist", 2.0), ("baseline", 1.0)]])
    paired = pd.DataFrame(columns=["test_condition", "metric", "society_a", "society_b", "d_episode", "conclusion"])
    latex = msa.paper_table(levels, paired, "c", metrics, reference=("optimist", "veto"), priene=True)
    assert "veto (PriENE, tied: optimist, veto)" in latex and "optimist (PriENE, tied: optimist, veto)" in latex
    assert "unresolved tie between optimist, veto" in latex
    single = msa.paper_table(levels, paired, "c", metrics, reference=("veto",), priene=True)
    assert "veto (PriENE)" in single and "optimist (PriENE" not in single
