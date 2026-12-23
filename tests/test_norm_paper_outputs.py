"""
The paper's norm figures and table (src/data_analysis/norm_paper_outputs.py, shared/norm_comparison.py): the norm tree's levels, labels and
order come from the antecedent artefact, an unknown label is a clear error, the societies' similarity, and every file made from a small
norm analysis.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.data_analysis import norm_paper_outputs as npo
from src.data_analysis.environments import harvest
from src.data_analysis.multiseed_analysis import EPISODE_FOLDER, analysis_folder
from src.data_analysis.shared import norm_comparison as nc
from src.data_analysis.shared.provenance import file_sha256

NO_OTHERS = "no living others (own against min other well-being)"
BERRIES = {"name": "berries", "kind": "scalar", "special": [], "labels": ["low berries", "high berries"],
           "vocabulary": ["high berries", "low berries"]}
OWN = {"name": "own_vs_min_other_well_being", "kind": "comparison", "empty_label": NO_OTHERS,
       "comparison_labels": ["own below min other well-being", "own same as min other well-being", "own above min other well-being"]}
OWN["vocabulary"] = sorted([*OWN["comparison_labels"], NO_OTHERS])
RECORD = {"environment": "harvest", "features": [BERRIES, OWN]}
CONDITIONS = [condition for condition, _ in npo.SCENARIOS]


def norm_row(berries, own, consequent, society="veto", seeds=5, share=0.5, condition="c", need=""):
    return {"society": society, "test_condition": condition, "norm": f"IF,{berries} berries,{own},THEN,{consequent}", "seeds": seeds,
            "median_share": share, "consequent": consequent, "cooperative": consequent == "throw", "need_class": need}


def above(word):
    return f"own {word} min other well-being"


# ── the tree ─────────────────────────────────────────────────────

def test_the_tree_has_a_level_per_feature_of_the_artefact_in_its_labels_order():
    norms = pd.DataFrame([norm_row("high", above("above"), "eat"), norm_row("high", above("above"), "throw"), norm_row("low", NO_OTHERS, "move"),
                          norm_row("low", above("below"), "move"), norm_row("high", above("above"), "eat", society="maximin", share=0.2)])
    tree = nc.norm_tree(norms, RECORD, harvest.NORM_DISPLAY, ["veto", "maximin"])
    assert tree.headings == ["berries", "own vs worst-off"]
    #low before high berries; below before no living others; a throw before eating
    assert tree.rows == [("none carried", "below", "move"), ("none carried", "no others", "move"), ("carrying", "above", "throw"),
                         ("carrying", "above", "eat")]
    assert np.array_equal(tree.shares, [[0.5, np.nan], [0.5, np.nan], [0.5, np.nan], [0.5, 0.2]], equal_nan=True)
    assert list(tree.branches()) == [(0, 0, "none carried", [0, 1]), (1, 0, "below", [0]), (1, 1, "no others", [1]),
                                     (0, 2, "carrying", [2]), (1, 2, "above", [2, 3])]
    #the levels follow the artefact, not a fixed list: one feature, one level
    one = norms.assign(norm="IF,high berries,THEN," + norms["consequent"]).drop_duplicates(["norm", "society"])
    assert nc.norm_tree(one, {**RECORD, "features": [BERRIES]}, harvest.NORM_DISPLAY, ["veto"]).rows[0] == ("carrying", "throw")


def test_only_norms_in_enough_seeds_and_episodes_of_some_society_are_in_the_tree():
    norms = pd.DataFrame([norm_row("high", above("above"), "eat", seeds=2), norm_row("low", above("above"), "move", share=0.09),
                          norm_row("low", above("below"), "move", share=0.1, seeds=3)])
    assert nc.norm_tree(norms, RECORD, harvest.NORM_DISPLAY, ["veto"]).rows == [("none carried", "below", "move")]


def test_a_label_the_tree_doesnt_know_is_a_clear_error():
    good = pd.DataFrame([norm_row("high", above("above"), "eat")])
    other = pd.DataFrame([norm_row("high", above("above") + ",low distance to berry", "eat")])
    with pytest.raises(ValueError, match="isn't written with the artefact's labels"):
        nc.norm_tree(other, RECORD, harvest.NORM_DISPLAY, ["veto"])
    distance = {"name": "distance_to_berry", "labels": ["near"], "vocabulary": ["near"]}
    with pytest.raises(ValueError, match="the antecedent feature 'distance_to_berry' isn't in the environment's NORM_DISPLAY"):
        nc.norm_tree(good, {**RECORD, "features": [BERRIES, distance]}, harvest.NORM_DISPLAY, ["veto"])
    relabelled = {**BERRIES, "labels": ["low berries", "medium berries", "high berries"], "vocabulary": ["high berries", "low berries", "medium berries"]}
    with pytest.raises(ValueError, match="the antecedent label 'medium berries'"):
        nc.norm_tree(good, {**RECORD, "features": [relabelled, OWN]}, harvest.NORM_DISPLAY, ["veto"])
    with pytest.raises(ValueError, match="the action 'dance'"):
        nc.norm_tree(pd.DataFrame([norm_row("high", above("above"), "dance")]), RECORD, harvest.NORM_DISPLAY, ["veto"])


def test_the_similarity_is_of_the_norms_that_emerged_in_enough_seeds():
    norms = pd.DataFrame([norm_row("high", above("above"), "eat", "veto"), norm_row("low", above("above"), "move", "veto"),
                          norm_row("high", above("above"), "eat", "maximin"), norm_row("low", above("below"), "move", "maximin", seeds=2)])
    table = nc.jaccard(norms, ["veto", "maximin", "baseline", "average"])
    assert table.loc["veto", "maximin"] == 0.5 and table.loc["veto", "baseline"] == 0
    assert np.isnan(table.loc["baseline", "average"]) and npo.PaperNorms.share_text(np.nan) == "--"


# ── every file ───────────────────────────────────────────────────

@pytest.fixture
def experiment(tmp_path):
    """A norms experiment's folder with a small analysis_norms/, and its training experiment's PriENE choices"""
    folder, training = tmp_path / "norms", tmp_path / "trained"
    source, choices = folder / "analysis" / npo.NORMS_FOLDER, os.path.join(analysis_folder(str(training)), EPISODE_FOLDER)
    os.makedirs(source)
    os.makedirs(choices)
    (folder / "manifest.json").write_text(json.dumps({"training_experiment": {"folder": "../trained"}}))
    chosen = dict(zip(CONDITIONS, ["optimist", "veto", "veto"]))
    pd.DataFrame([{"test_condition": c, "aggregation": a, "selected": a == chosen[c]} for c in CONDITIONS for a in ["optimist", "veto"]]
                 ).to_csv(os.path.join(choices, "selection.csv"), index=False)
    artefact = tmp_path / "antecedent.json"
    artefact.write_text(json.dumps(RECORD))
    (source / "provenance.json").write_text(json.dumps({"arguments": {"antecedent": str(artefact), "antecedent_sha256": file_sha256(str(artefact))}}))
    pd.DataFrame([row for c in CONDITIONS for s in npo.SOCIETIES for row in [
        norm_row("high", above("above"), "eat", s, condition=c), norm_row("high", above("above"), "throw", s, condition=c, need="need-based"),
        norm_row("low", above("below"), "move", s, condition=c)]]).to_csv(source / "norms.csv", index=False)
    pd.DataFrame([{"test_condition": c, "society": s, "kind": "cooperative norm", "step": step, "mean": level, "min": level, "max": level}
                  for c in CONDITIONS for i, s in enumerate(npo.SOCIETIES) for step, level in [(0, 0.0), (5, i / 10), (200, i / 10)]]
                 ).to_csv(source / "emergence_curves_across_seeds.csv", index=False)
    metrics = ["any_cooperative", "M1_inequality_days_left", "M4_total_days_left", *harvest.NORM_DISPLAY["sharing_metrics"]]
    pd.DataFrame([{"test_condition": c, "society": s, "training_seed": seed, "metric": m, "mean": (i + seed) / 10}
                  for c in CONDITIONS for i, s in enumerate(npo.SOCIETIES) for seed in [1, 2] for m in metrics]
                 ).to_csv(source / "per_seed.csv", index=False)
    return folder, artefact


def test_every_figure_and_the_table_are_written_beside_the_norm_analysis(experiment):
    folder, artefact = experiment
    npo.write(str(folder), log=lambda *a: None)
    out = folder / "analysis" / npo.NORMS_FOLDER / npo.FOLDER
    assert {name for name in os.listdir(out) if name.endswith(".tex")} == {
        "figA_emergence.tex", "figB_jaccard.tex", "figC_norm_tree.tex", "figD_norms_outcomes.tex", "figNorms_carrying.tex",
        "tab_norm_content.tex", "norms_figures_preamble.tex"}
    assert len(os.listdir(out / npo.PREVIEWS)) == 8
    #PriENE is the training experiment's choice, and only a society that never has a cooperative norm is marked as about 0
    figure = (out / "figA_emergence.tex").read_text()
    assert r"title={Allotment (\method: optimist)}" in figure and r"title={Colours (\method: veto)}" in figure
    assert r"{self-int.\ ($\approx$0)}" in figure and "{util.}" in figure
    tree = (out / "figC_norm_tree.tex").read_text()
    assert "{IF berries}" in tree and "distance" not in tree and tree.count("{share}") == 1
    table = (out / "tab_norm_content.tex").read_text()
    assert r"Optimist$^\ast$ & 1 / 1" in table and table.count(r"$^\ast$") == 3
    record = json.loads((out / npo.PROVENANCE).read_text())
    assert any(path.endswith("antecedent.json") for path in record["inputs"]) and len(record["outputs"]) == 18


def test_an_artefact_changed_since_the_norm_analysis_is_refused(experiment):
    folder, artefact = experiment
    artefact.write_text(json.dumps({**RECORD, "num_agents": 5}))
    with pytest.raises(ValueError, match="isn't the artefact the norm analysis read"):
        npo.write(str(folder), log=lambda *a: None)
