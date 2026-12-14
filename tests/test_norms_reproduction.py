"""
The norms experiments' reproduction check (src/data_analysis/norms_reproduction.py; docs/norms_analysis.md, Running the experiments): a
norms experiment's agent and episode reports against the reference experiment's runs of the same ids, as text, but for the norm
columns; a run of fewer episodes is checked on those; a difference, a missing run or report is reported and the cells shown.
"""
import json
import os

import pandas as pd
import pytest

from src.data_analysis import norms_reproduction as nr
from tests.test_multiseed_analysis import write_run

CONDITION = "colours_noseasons"


def reports(episodes=3, berries=0, num_norms=5, num_emerged=1):
    agent_rows = [{"agent_id": agent, "episode": episode, "day": day, "berries": berries if (episode, day, agent) == (2, 3, 1) else 0,
                   "days_left_to_live": 4.5, "num_norms": num_norms}
                  for episode in range(1, episodes + 1) for day in range(1, 5) for agent in range(2)]
    episode_rows = [{"episode": episode, "num_emerged_norms": num_emerged, "end_day": 4, "mean_reward": 0.25}
                    for episode in range(1, episodes + 1)]
    return agent_rows, episode_rows


def experiment(root, name, runs, manifest=None):
    """runs: {(society, seed): reports(...)}"""
    folder = root / name
    for (society, seed), (agent_rows, episode_rows) in runs.items():
        write_run(str(folder / "test" / CONDITION / society / f"train_seed_{seed}"), "test", society, seed, CONDITION, agent_rows,
                  episode_rows)
    if manifest is not None:
        (folder / "manifest.json").write_text(json.dumps(manifest))
    return str(folder)


def test_only_the_norm_columns_may_differ(tmp_path):
    reference = experiment(tmp_path, "harvest_final", {("veto", 1): reports(), ("veto", 2): reports()})
    #the norm columns differ, nothing else: identical; the reference comes from the manifest's training experiment
    new = experiment(tmp_path, "harvest_norms_final", {("veto", 1): reports(num_norms=2, num_emerged=0), ("veto", 2): reports()},
                     manifest={"training_experiment": {"folder": "../harvest_final"}})
    table = nr.run(new, out=str(tmp_path / "out"), log=lambda *a: None)
    assert set(table["status"]) == {"identical"} and len(table) == 4
    row = table[(table["run"] == f"test/{CONDITION}/veto/train_seed_1") & (table["report"] == "agent_report")].iloc[0]
    assert row["columns_compared"] == 5 and row["rows_compared"] == 24 and row["rows_differing"] == 0
    for name in ["reproduction.csv", "differences.csv", "summary.md", "provenance.json"]:
        assert (tmp_path / "out" / name).exists(), name
    assert "reproduces the reference" in (tmp_path / "out" / "summary.md").read_text()
    assert os.path.realpath(nr.reference_folder(new)) == os.path.realpath(reference)
    with pytest.raises(SystemExit, match="exists"):
        nr.run(new, out=str(tmp_path / "out"), log=lambda *a: None)


def test_a_changed_value_is_a_difference_and_its_cell_is_shown(tmp_path):
    reference = experiment(tmp_path, "ref", {("veto", 1): reports()})
    new = experiment(tmp_path, "new", {("veto", 1): reports(berries=1)})
    table = nr.run(new, reference, str(tmp_path / "out"), log=lambda *a: None).set_index("report")
    assert table.loc["agent_report", "status"] == "differs" and table.loc["agent_report", "rows_differing"] == 1
    assert table.loc["agent_report", "differing_columns"] == "berries" and table.loc["episode_report", "status"] == "identical"
    differences = pd.read_csv(tmp_path / "out" / "differences.csv")
    assert differences[["episode", "column", "reference", "new"]].values.tolist() == [[2, "berries", 0, 1]]
    assert "don't reproduce" in (tmp_path / "out" / "summary.md").read_text()


def test_a_shorter_run_is_checked_on_its_episodes_and_a_missing_run_is_reported(tmp_path):
    reference = experiment(tmp_path, "ref", {("veto", 1): reports(episodes=5)})
    new = experiment(tmp_path, "new", {("veto", 1): reports(episodes=2), ("veto", 2): reports(episodes=2)})
    table = nr.run(new, reference, str(tmp_path / "out"), log=lambda *a: None)
    first = table[table["run"].str.endswith("train_seed_1")]
    assert set(first["status"]) == {"identical (first 2)"} and set(first["reference_episodes"]) == {5}
    assert set(table[table["run"].str.endswith("train_seed_2")]["status"]) == {"missing"}


def test_a_new_run_with_other_episodes_or_columns_differs(tmp_path):
    agent_rows, episode_rows = reports()
    reference = experiment(tmp_path, "ref", {("veto", 1): (agent_rows, episode_rows)})
    later = [dict(r, episode=r["episode"] + 1) for r in agent_rows], [dict(r, episode=r["episode"] + 1) for r in episode_rows]
    extra = [dict(r, extra=1) for r in agent_rows], episode_rows
    new = experiment(tmp_path, "new", {("veto", 1): later, ("veto", 2): extra})
    experiment(tmp_path, "ref", {("veto", 2): (agent_rows, episode_rows)})
    table = nr.run(new, reference, str(tmp_path / "out"), log=lambda *a: None).set_index(["run", "report"])
    assert table.loc[(f"test/{CONDITION}/veto/train_seed_1", "episode_report"), "status"] == "differs"
    row = table.loc[(f"test/{CONDITION}/veto/train_seed_2", "agent_report")]
    assert row["status"] == "differs" and row["columns_only_in_new"] == "extra" and row["rows_differing"] == 0
