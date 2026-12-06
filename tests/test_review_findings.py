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
