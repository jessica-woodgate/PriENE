"""
Fruit Market's convergence criterion (src/convergence.py CRITERIA["fruit_market"], 9 Dec 2026): its substrate reward and hungry steps,
over windows of 100 episodes checked every 20, 5 checks in a row; and run.py train --until-converged runs it for Fruit Market
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import pytest

from src import training_config as tc
from src.convergence import CRITERIA, assess
from src.sweep.engine.exploration import exploration_decay
from tests.test_run_paths import FRUIT_MARKET, run_py

CRITERION = CRITERIA["fruit_market"]


def report(episodes, drift=0.0, floor_from=1, seed=0):
    """A Fruit Market episode report: epsilon at its floor (0.01) from floor_from, substrate reward and hungry steps noisy around a level
    that moves by drift each episode"""
    rng = np.random.default_rng(seed)
    episode = np.arange(1, episodes + 1)
    return pd.DataFrame({"episode": episode, "epsilon": np.where(episode >= floor_from, 0.01, 0.5),
                         "mean_env_reward": 30 + drift * episode + rng.normal(0, 2, episodes),
                         "steps_hungry": 500 - 10 * drift * episode + rng.normal(0, 20, episodes)})


def test_fruit_markets_criterion_is_its_substrate_reward_and_hungry_steps_over_280_episodes_at_the_floor():
    assert CRITERION["metrics"] == ["mean_env_reward", "steps_hungry"]
    needed = 2 * CRITERION["window"] + (CRITERION["consecutive"] - 1) * CRITERION["check_every"]
    assert needed == 280
    #flat learning: converged once 280 episodes are at the floor, not before
    converged, details = assess(report(279), 0.01, **CRITERION)
    assert not converged and details["episodes_needed_at_floor"] == 280
    assert assess(report(280), 0.01, **CRITERION)[0]
    #episodes before the floor don't count
    assert not assess(report(400, floor_from=150), 0.01, **CRITERION)[0]
    #still learning (reward rising, hunger falling): not converged
    assert not assess(report(600, drift=0.05), 0.01, **CRITERION)[0]


def test_run_py_trains_fruit_market_until_converged_or_its_cap(tmp_path):
    pytest.importorskip("meltingpot")
    base = tc.load(os.path.join(tc.CONFIG_DIR, "fruit_market.yaml"))
    #exploration of about one episode, so training is at the floor almost at once; it can't converge in 3 episodes, so stops at the cap
    path, folder = str(tmp_path / "config.yaml"), str(tmp_path / "run")
    tc.save(base.with_values({"epsilon_decay": exploration_decay(base, 1)}), path)
    run_py(str(tmp_path), ["train", "-s", "42", "--steps", "3", "--players", "2", "--grappling", "n", "--well-being", "need",
                           "--sanction-mode", "attributed", "--observation", "global", "--training-config", path, "--run-folder", folder,
                           "--experiment", "convergence_test", "--until-converged", "--convergence-max-episodes", "3", *FRUIT_MARKET])
    episodes = pd.read_csv(glob.glob(os.path.join(folder, "reports", "fm_model_episode_reports_*.csv"))[0])
    assert episodes["episode"].max() == 3
    records = glob.glob(os.path.join(folder, "reports", "convergence_*.json"))
    assert len(records) == 1
    with open(records[0]) as file:
        record = json.load(file)
    assert not record["converged"] and "max_episodes (3)" in record["stopped"]
    #complete at its cap: running it again does nothing
    assert "nothing to do" in run_py(str(tmp_path), ["train", "-s", "42", "--steps", "3", "--players", "2", "--grappling", "n",
                                                      "--well-being", "need", "--sanction-mode", "attributed", "--observation", "global",
                                                      "--training-config", path, "--run-folder", folder, "--experiment",
                                                      "convergence_test", "--until-converged", "--convergence-max-episodes", "3",
                                                      *FRUIT_MARKET])
