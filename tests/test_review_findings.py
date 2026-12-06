"""
Bugs found by the code review (docs/code_review.md), each shown by a test that fails on today's code. They are marked xfail(strict=True):
a fix makes its test pass, which strict turns into a failure until the marker is removed (and the test moved next to its module's tests).
"""
import json
import os
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from src import training_config as tc
from src.run_record import write_status


def review(finding):
    return pytest.mark.xfail(strict=True, reason=f"code review {finding} (docs/code_review.md)")


# --- analysis (src/data_handling/) ---

@review("B1")
def test_the_mixed_models_seed_variance_is_the_training_seeds():
    from src.data_handling.multiseed_analysis import mixed_models
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(5):
        seed_effect = rng.normal(0, 5)
        for society in ["baseline", "utilitarian"]:
            for episode in range(20):
                rows.append({"test_condition": "basic", "metric": "m", "society": society, "training_seed": seed, "episode": episode,
                             "value": seed_effect + rng.normal(0, 0.3) + (1.0 if society == "utilitarian" else 0.0)})
    table = mixed_models(pd.DataFrame(rows), metrics=None)
    #seeds vary by sd 5, episodes hardly at all
    assert (table["seed_variance"] > table["episode_variance"]).all()


def _test_run(folder, society="baseline", seed=1):
    os.makedirs(os.path.join(folder, "reports"), exist_ok=True)
    with open(os.path.join(folder, "run.json"), "w") as file:
        json.dump({"configuration": {"mode": "test", "society": society, "condition": "basic", "seed": seed}}, file)
    write_status(folder, "complete")


@review("B2")
def test_norms_by_seed_reads_a_run_folders_reports(tmp_path):
    from src.data_handling.multiseed_analysis import norms_by_seed
    run = tmp_path / "test" / "basic" / "train_seed_1" / "baseline"
    _test_run(str(run))
    (run / "reports" / "test_basic_baseline_emerged_norms.json").write_text(json.dumps({"1": [{"IF a THEN b": {}}]}))
    assert len(norms_by_seed(str(tmp_path))) == 1


@review("B3")
def test_the_final_experiments_training_runs_are_found(tmp_path):
    from src.data_handling.multiseed_analysis import run_folders
    run = tmp_path / "train" / "baseline" / "seed_1"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    assert run_folders(str(tmp_path), "train") == [str(run)]


@review("B8")
def test_merged_norms_stay_one_json_document_when_written_again(tmp_path):
    from src.data_handling.norm_processing import NormProcessing
    processing = NormProcessing(is_cooperative=lambda name: False)
    data = {"1": [{"IF a THEN b": {"reward": 1, "numerosity": 1, "fitness": 1, "adoption": 1}}]}
    out = str(tmp_path / "society")
    processing._merge_norms(data, out)
    processing._merge_norms(data, out)
    with open(out + "_merged.json") as file:
        json.load(file)


# --- experiments (src/experiments.py) ---

@review("B4")
def test_an_experiment_run_that_stopped_is_reported_stopped_not_failed(tmp_path, monkeypatch):
    from src import experiments, process_pool
    folder = tmp_path / "run"
    folder.mkdir()
    write_status(str(folder), "stopped", reason="asked to stop")
    #run.py's exit code for a run that stopped when asked to (execute.STOPPED_EXIT_CODE)
    monkeypatch.setattr(process_pool, "launch", lambda command, log_path, **kwargs: 3)
    experiment = {"output_root": str(tmp_path), "name": "harvest_x"}
    run = types.SimpleNamespace(command=["python"], folder=str(folder), name="train/baseline/seed_1")
    assert experiments.launch(experiment, run) == "stopped"


# --- the sweep engine (src/sweep/) ---

def _sweep_rows(scores_by_label):
    rows = []
    for label, scores in scores_by_label.items():
        for seed, score in enumerate(scores, start=201):
            rows.append({"label": label, "seed": seed, "stopped": False, "validated": True, "degenerate": "", "score": score,
                         "episodes": 100, "converged": True, "changes": 0 if label == "c00" else 1})
    return pd.DataFrame(rows)


@review("B5")
def test_a_configuration_with_a_validated_seed_but_no_score_isnt_ranked():
    from src.sweep.engine import selection
    ranking = selection.rank(_sweep_rows({"c00": [1.0, 1.0, 1.0], "c01": [1.2, np.nan, np.nan], "c02": [1.1, 1.1, 1.1]}))
    best = ranking[ranking["rank"] == 1].iloc[0]["label"]
    assert best == "c02"


@review("B6")
def test_a_validation_already_running_isnt_launched_again(tmp_path):
    from src.sweep.engine import runs

    def popen(*args, **kwargs):
        raise AssertionError("launched a validation that is running")
    environment = types.SimpleNamespace(name="harvest", validation_episodes=10, validate_flags=lambda: [], report_prefix="")
    spec = {"folder": str(tmp_path), "environment": environment, "name": "x", "validation_base_seed": 3000}
    run = runs.Run(spec, "A1", "c00", {}, 201)
    os.makedirs(run.validate_folder)
    write_status(run.validate_folder, "running")
    runs.validate(run, log=lambda message: None, popen=popen)


# --- the run interface (src/run_interface/) ---

@review("B7")
def test_a_recorded_test_run_with_its_checkpoints_days_resolves_again(tmp_path):
    from src.run_interface import resolve as rs
    checkpoint = tmp_path / "trained"
    (checkpoint / "4_agents").mkdir(parents=True)
    trained = tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml")).to_dict()
    (checkpoint / "4_agents" / "settings.json").write_text(json.dumps({"max_days": 50, "training_config": trained}))
    first = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(checkpoint), "agent_types": "maximin"})
    assert not first.problems
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"mode": "test", **first.config.to_dict()}))
    mode, values = rs.read_run_file(str(path))
    again = rs.resolve("test", file_values=values)
    assert not again.problems, again.problems


# --- agents and the harvest model ---

@review("B9")
def test_a_mean_loss_of_one_loss_is_that_loss():
    from src.agent.modules.dqn_decision_module import DQNDecisionModule
    module = object.__new__(DQNDecisionModule)
    module.losses = [0.5]
    assert module.get_mean_loss() == 0.5


@review("B10")
def test_every_seasons_episode_places_berries_in_id_order(tmp_path):
    from src.harvest.scenarios.basic_harvest import BasicHarvest
    model = BasicHarvest("homogeneous", 4, 12, "baseline", 8, 8, 8, 6, True, str(tmp_path / "ckpt") + "/", False, False, seed=3,
                         seasons=True, season_length=2)
    orders = []
    reset = model._reset

    def recording_reset():
        reset()
        berries = [a.unique_id for a in model.schedule.agents if a.agent_type == "berry"]
        orders.append((berries == sorted(berries), berries == [b.unique_id for b in model.berries]))
    model._reset = recording_reset
    while model.episode <= 8:
        model.step()
    assert orders and all(sorted_ and matching for sorted_, matching in orders), orders
