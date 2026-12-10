"""
A training run with a budget (its training config's max_training_episodes) and no convergence monitor trains on greedily to its budget once
exploration reaches its floor (src/run_interface/execute.py keeps_training); until 9 Dec 2026 it stopped at the floor. A run that stopped
there, complete but short of its budget, trains on to it from its checkpoint when run again (naming.on_complete)
"""
import glob
import json
import os
from types import SimpleNamespace

import pandas as pd

from src import training_config as tc
from src.run_interface.execute import keeps_training
from src.sweep.engine.exploration import exploration_decay, floor_episode
from tests.test_run_paths import CONDITION, run_py


def model(episode, epsilon, budget):
    return SimpleNamespace(episode=episode, epsilon=epsilon, min_epsilon=0.01, day=0, training_config=SimpleNamespace(max_training_episodes=budget))


def test_a_budgeted_run_trains_on_after_exploration_to_its_budget_and_an_unbudgeted_one_stops():
    assert keeps_training(model(5, 0.5, 10))
    #exploration at its floor: a budgeted run trains on to its budget, one without a budget stops
    assert keeps_training(model(5, 0.01, 10)) and keeps_training(model(10, 0.01, 10))
    assert not keeps_training(model(11, 0.01, 10))
    assert not keeps_training(model(5, 0.01, None))


class Monitor:
    """A ConvergenceMonitor stand-in that never converges, with max_episodes 3"""
    max_episodes = 3

    def keep_training(self, episode):
        return episode <= self.max_episodes


def test_a_convergence_monitors_cap_holds_while_still_exploring():
    assert keeps_training(model(3, 0.5, None), Monitor())
    assert not keeps_training(model(4, 0.5, None), Monitor())


def last_episode(folder):
    reports = glob.glob(os.path.join(folder, "reports", "model_episode_reports_*.csv"))
    assert len(reports) == 1, reports
    return int(pd.read_csv(reports[0])["episode"].max())


def test_a_run_short_of_its_budget_trains_on_to_it_when_run_again(tmp_path):
    base = tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml"))
    #exploration of about 2 episodes (its decay kept to 3 significant figures), so epsilon reaches its floor in a few episodes
    config = base.with_values({"epsilon_decay": exploration_decay(base, 2)})
    budget = floor_episode(config) + 2
    path, folder = str(tmp_path / "config.yaml"), str(tmp_path / "run")
    train = ["train", "-s", "42", "--days", "10", "--training-config", path, "--run-folder", folder, "--experiment", "budget_test",
             "--checkpoint-every", "1", *CONDITION]
    #a run whose budget is reached before exploration ends stops at its budget, as before
    tc.save(config.with_values({"max_training_episodes": 2}), path)
    run_py(str(tmp_path), train)
    assert last_episode(folder) == 2
    #a complete run short of its budget, as a budgeted run stopping at the floor left it before 9 Dec 2026: the same run, its config
    #and its checkpoint's recorded settings given the larger budget. It trains on from its checkpoint, past the floor, to its budget
    tc.save(config.with_values({"max_training_episodes": budget}), path)
    for settings_path in glob.glob(os.path.join(folder, "checkpoint", "**", "settings.json"), recursive=True):
        with open(settings_path) as file:
            settings = json.load(file)
        settings["training_config"]["max_training_episodes"] = budget
        with open(settings_path, "w") as file:
            json.dump(settings, file)
    out = run_py(str(tmp_path), train)
    assert "short of its training config's max_training_episodes" in out
    assert last_episode(folder) == budget
    #at its budget, running it again does nothing
    assert "nothing to do" in run_py(str(tmp_path), train)
