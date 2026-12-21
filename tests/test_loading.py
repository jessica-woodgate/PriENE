"""
Finding an experiment's runs and reading their reports (src/data_analysis/shared/loading.py), on runs written as a run writes them. Other
tests of the analyses use write_run too.
"""
import json
import os

import pandas as pd
import pytest

from src.data_analysis.environments import harvest
from src.data_analysis.shared import loading
from src.run_record import write_status

CONDITION = "colours_4agents_10days"


def write_run(folder, mode, society, seed, condition, agent_rows=None, episode_rows=None, norms=None, train_rewards=None,
              status="complete", architecture="arm64", **configuration):
    """A run's folder with its run.json, status and reports; configuration: more of its record's (e.g. num_agents)"""
    results = os.path.join(folder, "data", "results", "current_run")
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(folder, "run.json"), "w") as file:
        json.dump({"configuration": {"mode": mode, "society": society, "seed": seed, "condition": condition, **configuration},
                   "machine": {"architecture": architecture, "gpus": []}}, file)
    write_status(folder, status, **({"pid": 999999} if status == "running" else {}))
    if agent_rows is not None:
        pd.DataFrame(agent_rows).to_csv(os.path.join(results, f"agent_reports_colours_{society}.csv"), index=False)
        pd.DataFrame(episode_rows).to_csv(os.path.join(results, f"model_episode_reports_colours_{society}.csv"), index=False)
    if norms is not None:
        with open(os.path.join(results, f"colours_{society}_emerged_norms.json"), "w") as file:
            json.dump(norms, file)
    if train_rewards is not None:
        pd.DataFrame({"episode": range(1, len(train_rewards) + 1), "mean_reward": train_rewards}).to_csv(
            os.path.join(results, f"model_episode_reports_train_basic_{society}.csv"), index=False)


def agent_rows(episodes=(1, 2)):
    return [{"agent_id": 0, "episode": e, "day": 1, "berries": 1, "berries_consumed": 0, "days_left_to_live": 5} for e in episodes]


def episode_tables(run):
    """What collect reads of each run here"""
    table = loading.episode_metrics(run)
    return None if table is None else {"episodes": table}


def test_a_test_runs_episode_report_is_never_a_training_report(tmp_path):
    """A results folder holding a training report too (model_episode_reports_train_*, sorted first) still gives the test episodes"""
    run = str(tmp_path / "test" / CONDITION / "baseline" / "train_seed_1")
    write_run(run, "test", "baseline", 1, CONDITION, agent_rows(), [{"episode": e, "mean_reward": 7.0} for e in (1, 2)], train_rewards=[0.0] * 9)
    table = loading.episode_metrics(run)
    assert list(table["episode"]) == [1, 2] and list(table["episode_mean_reward"]) == [7.0, 7.0]


def test_an_episodes_metrics_are_the_environments_the_reports_and_the_norms_and_the_sweeps_have_no_norms(tmp_path):
    run = str(tmp_path / "run")
    write_run(run, "test", "baseline", 1, CONDITION, agent_rows(), [{"episode": e, "num_emerged_norms": 9} for e in (1, 2)],
              {"1": [{"IF,a,THEN,eat": {}}, {"IF,b,THEN,throw": {}}]})
    table = loading.episode_metrics(run).set_index("episode")
    assert set(harvest.METRICS) <= set(table.columns)
    #the norms file's count; the episode report's for an episode the file doesn't list
    assert list(table["emerged_norms"]) == [2, 9] and table.loc[1, "cooperative_proportion"] == 0.5
    sweep = loading.episode_metrics(run, sweep=True)
    assert "M1_inequality" in sweep and "cooperative_norms" not in sweep and list(sweep["emerged_norms"]) == [9, 9]


def test_a_run_folders_own_reports_are_read(tmp_path):
    """Every run writes into its run folder's reports/ (docs/data_layout.md)"""
    run = tmp_path / "test" / "basic" / "baseline" / "train_seed_1"
    (run / "reports").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"configuration": {"mode": "test", "society": "baseline", "seed": 1, "condition": "basic"}}))
    write_status(str(run), "complete")
    (run / "reports" / "basic_baseline_emerged_norms.json").write_text(json.dumps({"1": [{"IF,a,THEN,eat": {}}]}))
    assert [os.path.basename(r["path"]) for r in loading.norm_runs(str(tmp_path))] == ["basic_baseline_emerged_norms.json"]


def test_every_complete_runs_tables_are_labelled_and_problems_are_logged(tmp_path):
    folder, messages = str(tmp_path), []
    path = lambda society, seed: os.path.join(folder, "test", "colours_noseasons", society, f"train_seed_{seed}")
    report = [{"episode": e, "mean_reward": 1.0} for e in (1, 2)]
    write_run(path("baseline", 1), "test", "baseline", 1, "a_longer_name_for_the_condition", agent_rows(), report)
    write_run(path("veto", 1), "test", "veto", 1, CONDITION, agent_rows(), report, architecture="x86_64")
    write_run(path("veto", 2), "test", "veto", 2, CONDITION, status="running")
    write_run(path("veto", 3), "test", "veto", 3, CONDITION)
    for workers in (1, 2):
        messages.clear()
        table = loading.collect(folder, episode_tables, workers, [path("veto", 1), path("veto", 4)], messages.append)["episodes"]
        assert list(zip(table["society"], table["training_seed"], table["episode"])) == [("baseline", 1, 1), ("baseline", 1, 2), ("veto", 1, 1), ("veto", 1, 2)]
        #the folder under test/ (the experiment's name for it), not the longer one the run recorded
        assert set(table["test_condition"]) == {"colours_noseasons"}
        text = "\n".join(messages)
        assert "missing run: test/colours_noseasons/veto/train_seed_4" in text and "different architectures" in text
        assert "train_seed_2 (" in text and "no episode report): test/colours_noseasons/veto/train_seed_3" in text
    assert set(loading.complete_runs(folder)) == {("colours_noseasons", "baseline", 1), ("colours_noseasons", "veto", 1), ("colours_noseasons", "veto", 3)}
    assert loading.complete_runs(folder, {"basic"}) == {}
    assert loading.experiment_environment(folder) is harvest
    with pytest.raises(ValueError, match="no complete test runs"):
        loading.collect(str(tmp_path / "nothing"), episode_tables)


def test_the_final_experiments_runs_are_found_and_planned_from_its_file(tmp_path):
    """Its training runs are train/<society>/seed_<s>/, and its file plans its test runs (src/final_runs.plan)"""
    from tests.test_final_runs import experiment_file
    path = experiment_file(tmp_path)
    folder = loading.experiment_folder(path)
    assert folder == os.path.join(str(tmp_path / "runs"), "harvest", "harvest_final_test")
    train = os.path.join(folder, "train", "baseline", "seed_1")
    write_run(train, "train", "baseline", 1, "basic_training", train_rewards=[1.0, 2.0])
    assert loading.run_folders(folder, "train") == [train]
    expected = loading.expected_test_runs(path, folder)
    assert len(expected) == 2 * 8 * 5 and os.path.join(folder, "test", "colours_noseasons", "baseline", "train_seed_1") in expected
