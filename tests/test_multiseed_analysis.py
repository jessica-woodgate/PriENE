"""
The analysis (src/data_analysis/multiseed_analysis.py): its comparison tables and box plot marks on known values, then the whole of it on
a small synthetic experiment whose societies differ by a known amount, and the paper's tables (paper_outputs.py) made from its results.
"""
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from src.data_analysis import multiseed_analysis as msa
from src.data_analysis import paper_outputs
from src.data_analysis.environments import harvest
from src.data_analysis.shared.plotting import BEST, DIFFERENT, NOT_DIFFERENT, best_societies
from src.data_analysis.shared.provenance import file_sha256
from src.data_analysis.shared.societies import AGGREGATIONS, PRIENE, PRINCIPLES
from src.data_analysis.shared.statistics import ALL_CONDITIONS, across_conditions, run_level_contrasts
from src.data_analysis.shared.tables import comparison, table_html
from tests.test_loading import write_run

quiet = lambda message: None


# ── the comparison tables and the marks ─────────────────────────

def test_the_comparison_table_is_signed_marked_and_leaves_prienes_own_cell_blank():
    metrics = ["M1_inequality_berries", "M2_minimum_berries"]
    values = {"average": (0.1, 5), "veto": (0.3, 4)}
    long = pd.DataFrame([{"test_condition": "c", "metric": m, "society": s, "value": v + d} for s, pair in values.items()
                         for m, v in zip(metrics, pair) for d in (0, 0, 0.03)])
    #average minus veto; PriENE is veto, the second of the pair, so the effects are turned round
    contrasts = pd.DataFrame([{"test_condition": "c", "metric": m, "society_a": "average", "society_b": "veto", "d_episode": d, "p_holm": p}
                              for m, d, p in [("M1_inequality_berries", -0.5, 0.01), ("M2_minimum_berries", 0.4, 0.2)]])
    table = comparison(long, contrasts, ["average", "veto"], {"c": "veto"}, metrics).set_index(["metric", "column"])
    m1, m2 = table.loc[("M1_inequality_berries", "average")], table.loc[("M2_minimum_berries", "average")]
    assert (m1["effect"], m1["significant"], m1["better_than_priene"], m1["best"]) == (0.5, True, True, True)
    assert (m2["effect"], m2["significant"], m2["better_than_priene"], m2["best"]) == (-0.4, False, False, True)
    assert m1["mean"] == pytest.approx(0.11) and m1["median"] == pytest.approx(0.1)
    assert np.isnan(table.loc[("M1_inequality_berries", "veto"), "effect"]) and not table.loc[("M1_inequality_berries", "veto"), "significant"]
    page = table_html(table.reset_index(), "A", "note")
    assert "class='f better'" in page and "+0.50*" in page and "-0.40*" not in page


def test_each_society_is_marked_against_the_best_in_the_metrics_direction():
    #b is clearly different from the others; a and c aren't from each other
    values = {"a": [1.0, 1.2, 1.1], "b": [5.0, 5.1, 5.2], "c": [1.1, 1.1, 1.2]}
    means = pd.DataFrame([{"test_condition": "c", "metric": m, "society": s, "training_seed": i, "mean": v} for m in ["M1_inequality_berries", "M2_minimum_berries"]
                          for s, runs in values.items() for i, v in enumerate(runs)])
    table = best_societies(means).set_index(["metric", "society"])
    assert table.loc["M1_inequality_berries", "status"].to_dict() == {"a": BEST, "b": DIFFERENT, "c": NOT_DIFFERENT}
    assert table.loc["M2_minimum_berries", "status"].to_dict() == {"a": DIFFERENT, "b": BEST, "c": DIFFERENT}
    assert table.loc[("M2_minimum_berries", "a"), "difference_from_best"] == pytest.approx(-4) and np.isnan(table.loc[("M2_minimum_berries", "b"), "p_holm"])


# ── the whole analysis ──────────────────────────────────────────

#each society's agents have this many more berries, and better health: the order of the list, but with veto the best
EFFECTS = {s: i for i, s in enumerate(PRINCIPLES + [a for a in AGGREGATIONS if a != "veto"] + ["veto"])}
SEEDS = (1, 2, 3)


def write_experiment(root, conditions=("basic_noseasons",), effects=EFFECTS):
    """len(effects) societies x 3 seeds per condition, 6 episodes of 4 agents and 5 days (agent 3 dies on day 3 of the odd episodes)"""
    rng = np.random.default_rng(0)
    for condition in conditions:
        for society, effect in effects.items():
            for seed in SEEDS:
                rows = [{"agent_id": a, "episode": e, "day": d, "berries": int(rng.integers(0, 3)), "berries_consumed": d + effect, "health": h,
                         "days_left_to_live": round(10 * h)}
                        for e in range(1, 7) for a in range(4) for d in range(1, 6) if not (a == 3 and e % 2 and d > 3)
                        for h in [0.0 if a == 3 and e % 2 and d == 3 else round(0.1 * rng.integers(1, 9) + 0.1 * effect, 1)]]
                write_run(str(root / "test" / condition / society / f"train_seed_{seed}"), "test", society, seed, condition, rows,
                          [{"episode": e, "mean_reward": 0.0} for e in range(1, 7)], num_agents=4, max_episodes=6, max_days=5)
    return root


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    root = write_experiment(tmp_path_factory.mktemp("analysis") / "exp")
    return root, msa.analyse(str(root), workers=2, log=quiet)


def table(results, name, folder=msa.EPISODE_FOLDER):
    return pd.read_csv(os.path.join(results["out"], folder, f"{name}.csv"))


def test_the_checks_pass_and_every_output_is_written(whole):
    root, results = whole
    assert results["out"] == str(root / "analysis" / "analysis_2") and os.listdir(root / "analysis") == ["analysis_2"]
    assert results["checks"]["passed"].all() and len(results["checks"]) == 13
    step, episode = os.path.join(results["out"], msa.STEP_FOLDER), os.path.join(results["out"], msa.EPISODE_FOLDER)
    #one figure per metric: 3 variables x 4, M5 and M6 at every step; those, days alive's 3 more, for the episodes
    assert len(os.listdir(os.path.join(step, "lines"))) == 14
    assert len(os.listdir(os.path.join(episode, "boxplots"))) == 17 == len(harvest.TABLE_METRICS) + 2
    for folder in [step, episode]:
        assert sorted(os.listdir(os.path.join(folder, "sheets"))) == ["basic_noseasons.pdf", "basic_noseasons.png"]
    #the third folder has both kinds of figure, of the same metrics, and 5 steps' values of each
    metrics = os.path.join(results["out"], msa.STEP_METRIC_FOLDER)
    assert len(os.listdir(os.path.join(metrics, "lines"))) == len(os.listdir(os.path.join(metrics, "boxplots"))) == 14
    assert sorted(os.listdir(os.path.join(metrics, "sheets"))) == [f"basic_noseasons_{kind}.{e}" for kind in ("boxplots", "lines") for e in ("pdf", "png")]
    assert len(table(results, "step_metrics", msa.STEP_METRIC_FOLDER)) == 8 * 14 * 5
    with open(os.path.join(results["out"], "provenance.json")) as file:
        record = json.load(file)
    assert len(record["inputs"]) == 48 and record["arguments"]["priene"]["basic_noseasons"] == "veto"
    with open(os.path.join(results["out"], "README.md")) as file:
        text = file.read()
    assert "24 test runs" in text and "basic_noseasons: veto" in text and not re.search(r"\{\w+\}", text)


def test_each_episodes_metrics_and_run_means_are_the_reports(whole):
    root, results = whole
    episodes, run_means = table(results, "episodes"), table(results, "per_seed")
    assert len(episodes) == 8 * 3 * 6 and set(run_means["metric"]) == set(harvest.MAIN_METRICS)
    report = root / "test" / "basic_noseasons" / "veto" / "train_seed_2" / "data" / "results" / "current_run" / "agent_reports_colours_veto.csv"
    expected = harvest.episode_metrics(str(report))["M4_total_berries"]
    runs = lambda frame: frame[(frame["society"] == "veto") & (frame["training_seed"] == 2)]
    assert runs(episodes)["M4_total_berries"].tolist() == expected.tolist()
    row = runs(run_means).set_index("metric").loc["M4_total_berries"]
    assert (row["mean"], row["episodes"]) == (pytest.approx(expected.mean()), 6)
    #agent 3 dies in the odd episodes, so every agent survives in half of them, in every run
    assert (table(results, "m6_per_seed")["mean"] == 0.5).all()


def test_priene_is_the_aggregation_with_the_most_borda_points_on_the_papers_metrics(whole):
    _, results = whole
    selection = table(results, "selection")
    assert set(selection["test_condition"]) == {"basic_noseasons", ALL_CONDITIONS}
    assert [c for c in selection if c.startswith("rank_")] == [f"rank_{m}" for m in sorted(harvest.SELECTION_METRICS)]
    rows = selection[selection["test_condition"] == "basic_noseasons"].set_index("aggregation")
    assert rows.index[rows["selected"]].tolist() == ["veto"] and rows["borda_points"].idxmax() == "veto"
    #9 metrics x (3 + 2 + 1 + 0) points
    assert rows["borda_points"].sum() == 54
    contrasts, priene = table(results, "contrasts"), table(results, "priene_contrasts")
    family = contrasts[(contrasts["test_condition"] == "basic_noseasons") & (contrasts["metric"] == "M4_total_berries")]
    assert len(family) == 4 * 4 and set(family[family["priene"]]["society_a"]) == {"veto"} == set(priene["society_a"])


def test_the_tables_effects_are_the_contrasts_and_healths_are_by_the_same_test(whole):
    _, results = whole
    table_b = results["comparisons"]["table_b_priene_vs_principles"].set_index(["metric", "society"])
    for metric, prefix in [("M4_total_berries", ""), ("M4_total_health", "health_")]:
        expected = run_level_contrasts(table(results, f"{prefix}per_seed"), focal=AGGREGATIONS)
        row = expected[(expected["metric"] == metric) & (expected["society_a"] == "veto") & (expected["society_b"] == "maximin")].iloc[0]
        cell = table_b.loc[(metric, "maximin")]
        assert (cell["effect"], cell["p_holm"]) == pytest.approx((row["d_episode"], row["p_holm"]))


def test_an_experiment_it_cannot_analyse_is_refused(tmp_path):
    fruit = tmp_path / "fruit" / "test" / "c" / "baseline" / "train_seed_1"
    write_run(str(fruit), "test", "baseline", 1, "c")
    pd.DataFrame({"episode": [1]}).to_csv(fruit / "data" / "results" / "current_run" / "fm_model_episode_reports_x.csv", index=False)
    with pytest.raises(ValueError, match="fruit_market has no main metrics yet"):
        msa.analyse(str(tmp_path / "fruit"), log=quiet)
    few = write_experiment(tmp_path / "few", effects={"baseline": 0, "veto": 1})
    with pytest.raises(ValueError, match="chosen among aggregations"):
        msa.analyse(str(few), log=quiet)
    with pytest.raises(ValueError, match="tied in {'c'"):
        msa.single_priene({"c": ("optimist", "veto"), "d": ("veto",)})


# ── the paper's tables and figures ──────────────────────────────

@pytest.fixture(scope="module")
def paper(tmp_path_factory):
    root = write_experiment(tmp_path_factory.mktemp("paper") / "exp", [condition for condition, _ in paper_outputs.SCENARIOS])
    results = msa.analyse(str(root), plots=False, log=quiet)
    before = {path: file_sha256(path) for path in files(results["out"])}
    votes = paper_outputs.write(str(root), log=quiet)
    return results, before, votes, os.path.join(results["out"], msa.EPISODE_FOLDER, paper_outputs.FOLDER)


def files(folder):
    return [os.path.join(root, name) for root, _, names in os.walk(folder) for name in names]


def test_the_papers_files_are_written_and_the_analysis_left_as_it_was(paper):
    results, before, _, out = paper
    assert {path: file_sha256(path) for path in before} == before
    written = {path for path in files(results["out"]) if path not in before}
    assert {os.path.dirname(path) for path in written} == {out}
    stems = [f"table_{t}{s}.tex" for t in ["aggregations", "priene_vs_principles"] for s in ["", "_no_seasons", "_seasons", "_significance"]]
    for name in stems + [f"fig_boxplot_m{i}.tex" for i in range(1, 6)] + ["fig_boxplot_figures.tex", "table_borda.tex", "table_condorcet.tex",
                                                                          "table_anova.tex", "table_anova.csv", "voting_results.csv",
                                                                          "paper_provenance.json"]:
        assert os.path.join(out, name) in written, name


def test_the_papers_vote_is_the_one_that_chose_priene(paper):
    results, _, votes, out = paper
    points = table(results, "selection").set_index(["test_condition", "aggregation"])["borda_points"]
    for row in votes.to_dict("records"):
        assert row["ballots"] == 9 and row["chosen"] == results["priene"][row["test_condition"]] == "veto"
        assert all(row[f"borda_{a}"] == pytest.approx(points[(row["test_condition"], a)]) for a in AGGREGATIONS)
    with open(os.path.join(out, "table_borda.tex")) as file:
        text = file.read()
    assert r"Each of 9 metrics is one ballot" in text and r"M\fsub5 (robustness)" in text and text.count(r"\textbf{veto (") == 9


def test_the_papers_p_values_are_the_analysiss(paper):
    """The aggregations' 6 pairs, and PriENE's 4 of the 16 comparisons of every aggregation with every principle"""
    results, _, _, out = paper
    shown = pd.read_csv(os.path.join(out, "table_aggregations_significance.csv"))
    both = table(results, "aggregation_contrasts")
    pair = lambda frame, a, b: frame.assign(pair=["|".join(sorted(p)) for p in zip(frame[a], frame[b])])
    merged = pair(shown, "a", "b").merge(pair(both, "society_a", "society_b"), on=["test_condition", "metric", "pair"])
    assert len(merged) == 6 * 6 * 8 and merged["p_holm_x"].to_numpy() == pytest.approx(merged["p_holm_y"].to_numpy())
    principles = pd.read_csv(os.path.join(out, "table_priene_vs_principles_significance.csv"))
    assert set(principles["a"]) == {PRIENE} and len(principles) == 6 * 9 * 4
    against = pd.concat([table(results, "priene_contrasts"), table(results, "m6_priene_contrasts")]).rename(columns={"society_b": "b"})
    merged = principles.merge(against, on=["test_condition", "metric", "b"])
    assert len(merged) == len(principles) and merged["p_holm_x"].to_numpy() == pytest.approx(merged["p_holm_y"].to_numpy(), nan_ok=True)
    with open(os.path.join(out, "table_priene_vs_principles_significance.tex")) as file:
        assert "the Holm correction is over the 16 comparisons of each of the four aggregation mechanisms" in file.read()


def test_the_papers_variance_analysis_is_over_its_six_scenarios(paper):
    """across_conditions' analysis without basic, with the uncorrected df, so not across_conditions.csv's (8 conditions)"""
    results, _, _, out = paper
    anova = pd.read_csv(os.path.join(out, "table_anova.csv")).set_index(["metric", "effect"])
    assert len(anova) == 9 * 4
    #8 societies, 3 seeds, 6 scenarios; 4 aggregations
    dfs = {effect: tuple(anova.loc[("M4_total_berries", effect), ["df_effect", "df_error"]]) for effect, _ in paper_outputs.ANOVA_EFFECTS}
    assert dfs == {"society": (7, 14), "condition": (5, 80), "society:condition": (35, 80), "aggregation:condition": (15, 40)}
    run_means = table(results, "per_seed")
    six = across_conditions(run_means[~run_means["test_condition"].str.startswith("basic")], AGGREGATIONS).set_index(["metric", "effect"])
    assert anova.loc["M4_total_berries"][["F", "p"]].to_numpy() == pytest.approx(six.loc["M4_total_berries"].loc[anova.loc["M4_total_berries"].index, ["F", "p"]].to_numpy())


def test_the_paper_calls_every_agent_surviving_m5_and_leaves_out_the_episodes_length(paper):
    _, _, _, out = paper
    for path in files(out):
        if path.endswith((".tex", ".csv")):
            with open(path) as file:
                text = file.read()
            assert "M5_robustness" not in text and text.count("M6_all_survive,") == text.count("M6_all_survive,M5 (robustness),"), path
            assert path.endswith(".csv") or not ("M6" in text or r"\fsub6" in text), path


def test_the_papers_tables_need_its_scenarios(whole):
    _, results = whole
    with pytest.raises(ValueError, match="harvest_final's"):
        paper_outputs.write(str(whole[0]), log=quiet)
