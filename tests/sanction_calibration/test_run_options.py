"""
A test run's options for a sanction calibration's rollouts (docs/sanction_calibration.md §3.4): --test-epsilon, --random-actions,
--observe-sanctions and --agent-report resolve into RunConfig.test_options (None at their defaults, so no other run changes), are refused
in training, and give a random society whose actions are drawn by type and whose sanctions are observed.
"""
import glob
import os

import numpy as np
import pytest

from src import training_config as tc
from src.agent.dqn.dqn import DQN
from src.run_interface import resolve
from src.run_interface.config import RunConfig, TestOptions as Options
from src.sanction_calibration import environments
from tests.test_run_paths import run_py, training_run

HARVEST = {"scenario": "basic", "seasons": False, "society_mix": "homogeneous", "agent_types": "baseline", "num_agents": 4, "days": 10}


def _resolve(mode, **flags):
    return resolve.resolve(mode, flags={**HARVEST, **flags})


def test_a_run_at_the_defaults_has_no_test_options():
    r = _resolve("train")
    assert not r.problems and r.config.test_options is None
    assert "test_options" not in r.config.to_dict()


def test_test_options_resolve_into_the_run_config_and_back():
    r = resolve.resolve("test", flags={"scenario": "fruit_market", "test_epsilon": 1.0, "random_actions": "by_type", "observe_sanctions": "y",
                                       "agent_report": "n"})
    options = Options(test_epsilon=1.0, random_actions="by_type", observe_sanctions=True, agent_report=False)
    assert r.values["test_epsilon"] == 1.0 and r.values["agent_report"] is False
    config = resolve.build("test", {**r.values, "scenario": "fruit_market"})
    assert config.test_options == options
    assert RunConfig.from_dict(config.to_dict()).test_options == options


@pytest.mark.parametrize("flag, value", [("test_epsilon", 1.0), ("random_actions", "by_type"), ("observe_sanctions", "y")])
def test_test_options_are_refused_in_training(flag, value):
    assert any(flag.replace("_", "-") in p for p in _resolve("train", **{flag: value}).problems)


def test_bad_test_options_and_the_agent_report_outside_fruit_market_are_refused():
    problems = " ".join(_resolve("test", test_epsilon=1.5, random_actions="sometimes", agent_report="n").problems)
    assert "--test-epsilon 1.5 must be at most 1.0" in problems
    assert "--random-actions 'sometimes'" in problems
    assert "--agent-report" in problems


# ── random actions by type ──────────────────────────────────────

def _network(actions, groups, mask=None, seed=0):
    network = DQN(actions, (3,), True, action_mask=mask, exploration_rng=np.random.default_rng(seed))
    network.action_groups = groups
    return network


@pytest.mark.parametrize("mask", [None, [True, True, True, False, True, True]])
def test_random_actions_by_type_draw_a_type_then_an_action_of_it(mask):
    #harvest's actions for 5 agents: move, eat, throw to each of 4 others (throw_3 masked out in the second case)
    groups = list(environments.get("harvest").action_types(5).values())
    network = _network(["move", "eat", "throw_1", "throw_2", "throw_3", "throw_4"], groups, mask)
    draws = np.array([network.choose_action(np.zeros(3), 1.0) for _ in range(30000)])
    shares = np.bincount(draws, minlength=6) / len(draws)
    #a third each to move and eat, and a third shared by the allowed throws
    assert shares[0] == pytest.approx(1 / 3, abs=0.015) and shares[1] == pytest.approx(1 / 3, abs=0.015)
    allowed_throws = [i for i in groups[2] if mask is None or mask[i]]
    for i in groups[2]:
        assert shares[i] == pytest.approx(1 / 3 / len(allowed_throws) if i in allowed_throws else 0, abs=0.015)


def test_fruit_market_action_types_cover_every_action_once():
    from src.fruit_market import substrate as fm
    types = environments.get("fruit_market").action_types(16)
    assert sorted(i for indices in types.values() for i in indices) == list(range(fm.NUM_ACTIONS))
    assert len(types) == 7


@pytest.mark.parametrize("mask", [None, [True, False, True, True, False, True]])
def test_uniform_random_actions_draw_exactly_as_before(mask):
    network = _network(list(range(6)), None, mask, seed=3)
    rng = np.random.default_rng(3)
    expected = []
    for _ in range(50):
        rng.uniform(0, 1)
        expected.append(int(rng.integers(6)) if mask is None else int(rng.choice(np.flatnonzero(mask))))
    assert [network.choose_action(np.zeros(3), 1.0) for _ in range(50)] == expected


# ── through run.py ──────────────────────────────────────────────

CONDITION = ["--scenario", "basic", "--seasons", "n", "--society-mix", "homogeneous", "--agent-type", "baseline", "--num-agents", "4",
             "--write-data", "y"]


def test_a_random_societys_test_run_observes_its_sanctions(tmp_path):
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"max_training_episodes": 2}), str(config))
    run_py(tmp_path, ["train", "-s", "42", "--days", "10", "--training-config", str(config), *CONDITION, "--yes"])
    trained = training_run(tmp_path)
    folder = tmp_path / "random"
    run_py(tmp_path, ["test", "-s", "42", "--checkpoint", trained, "--test-episodes", "3", "--norms", "n", *CONDITION, "--yes",
                      "--test-epsilon", "1", "--random-actions", "by_type", "--observe-sanctions", "y", "--run-folder", str(folder)])
    found = glob.glob(str(folder / "reports" / "sanction_observations_*.npz"))
    assert len(found) == 1, os.listdir(folder / "reports")
    with np.load(found[0]) as saved:
        assert saved["episodes"].tolist() == [1, 2, 3]
        assert saved["S"].shape == (3, 4, 7, 3) and (saved["steps"] > 0).all()
        assert np.abs(saved["S"]).sum() > 0
    import json
    with open(folder / "run.json") as file:
        recorded = json.load(file)["configuration"]["run_config"]["test_options"]
    #log_steps: the norms pilot's step log (src/step_log.py), off; norms_config: the norm code's defaults (src/norms_config.py)
    assert recorded == {"test_epsilon": 1.0, "random_actions": "by_type", "observe_sanctions": True, "agent_report": True,
                        "log_steps": False, "norms_config": None}


def test_a_fruit_market_test_run_without_its_agent_report_still_writes_its_episode_report_and_observations(tmp_path):
    pytest.importorskip("meltingpot")
    from tests.test_run_paths import FRUIT_MARKET
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "fruit_market.yaml")).with_values({"max_training_episodes": 1}), str(config))
    settings = ["--steps", "3", "--players", "2", "--grappling", "y", "--well-being", "need", "--sanction-mode", "attributed",
                "--observation", "global"]
    run_py(tmp_path, ["train", "-s", "42", *settings, "--training-config", str(config), *FRUIT_MARKET, "--yes"])
    folder = tmp_path / "random"
    run_py(tmp_path, ["test", "-s", "42", "--checkpoint", training_run(tmp_path, "fruit_market"), "--test-episodes", "2", "--norms", "n",
                      *FRUIT_MARKET, "--yes", "--test-epsilon", "1", "--random-actions", "by_type", "--observe-sanctions", "y",
                      "--agent-report", "n", "--run-folder", str(folder)])
    reports = os.listdir(folder / "reports")
    assert not [name for name in reports if name.startswith("fm_agent_reports_")]
    assert [name for name in reports if name.startswith("fm_model_episode_reports_")]
    found = glob.glob(str(folder / "reports" / "sanction_observations_*.npz"))
    with np.load(found[0]) as saved:
        assert saved["episodes"].tolist() == [1, 2] and saved["steps"].tolist() == [[3, 3], [3, 3]]
        assert list(saved["harmful_names"]) == ["hold_attempts", "shove_attempts", "pull_attempts", "grapple_connects"]
