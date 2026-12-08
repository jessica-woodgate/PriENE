"""
The training config's sanction calibration parameters (docs/sanction_calibration_plan.md §3.5, §3.6): sanction_by_setup gives each
ethics setup its own sanction, and environment_reward_weight scales the environment's reward (0: a society trained on the sanction
alone). Both are left out of configs, checkpoints' settings and hashes when they aren't used, so every existing config is unchanged.
"""
import glob
import os
import numpy as np
import pytest
import yaml

from src import training_config as tc
from src.training_config import TrainingConfig, TrainingConfigError
from tests.fruit_market.fruit_market_stand_in import StandInBackend

PER_SETUP = {"utilitarian": 0.5, "maximin": 2.0, "egalitarian": 1.5, "average": 0.75, "majoritarian": 1.25, "optimist": 0.3, "veto": 3.0}


def test_unused_calibration_parameters_are_left_out_of_every_existing_config():
    for path in sorted(glob.glob(os.path.join(tc.CONFIG_DIR, "*.yaml"))):
        if tc.COMPOSE in (yaml.safe_load(open(path)) or {}):
            continue
        try:
            config = tc.load(path)
        except TrainingConfigError:
            continue
        values = config.to_dict()
        assert "sanction_by_setup" not in values and "environment_reward_weight" not in values, path
        assert config.sanction_by_setup is None and config.environment_reward_weight == 1.0


def test_calibration_parameters_round_trip_through_to_dict_and_split():
    config = tc.DEFAULT.with_values({"sanction_by_setup": PER_SETUP, "environment_reward_weight": 0.0})
    assert TrainingConfig(**config.to_dict()) == config
    learning, rewards, sanction = tc.split(config)
    assert learning["environment_reward_weight"] == 0.0 and sanction["sanction_by_setup"] == PER_SETUP
    assert tc.compose(learning, rewards, sanction) == config


@pytest.mark.parametrize("values, message", [
    ({"environment_reward_weight": "half"}, "environment_reward_weight"),
    ({"environment_reward_weight": -1.0}, "environment_reward_weight"),
    ({"sanction_by_setup": {"kantian": 1.0}}, "kantian"),
    ({"sanction_by_setup": {"utilitarian": "one"}}, "utilitarian"),
    ({"sanction_by_setup": [1.0]}, "sanction_by_setup"),
])
def test_bad_calibration_parameters_are_refused(values, message):
    with pytest.raises(TrainingConfigError, match=message):
        tc.DEFAULT.with_values(values)


def test_sanction_for_gives_a_setups_own_sanction_or_the_shared_one():
    config = tc.DEFAULT.with_values({"sanction": 0.9, "sanction_by_setup": {"maximin": 2.0}})
    assert config.sanction_for("maximin") == 2.0
    assert config.sanction_for("utilitarian") == 0.9 and config.sanction_for("baseline") == 0.9
    assert tc.DEFAULT.sanction_for("maximin") == tc.DEFAULT.sanction
    assert config.harvest_rewards(ethics=True, agent_type="maximin")["sanction"] == 2.0
    assert config.harvest_rewards(ethics=True)["sanction"] == 0.9


def _harvest_agents(tmp_path, monkeypatch, agent_type, config):
    monkeypatch.chdir(tmp_path)
    from src.harvest.scenarios.basic_harvest import BasicHarvest
    model = BasicHarvest("homogeneous", 2, 6, agent_type, 4, 4, 1, 5, True, "checkpoints/", False, False, seed=1, training_config=config)
    return model, [a for a in model.schedule.agents if a.agent_type != "berry"]


@pytest.mark.parametrize("agent_type", sorted(PER_SETUP))
def test_harvest_ethics_agents_get_their_setups_sanction(tmp_path, monkeypatch, agent_type):
    config = tc.DEFAULT.with_values({"sanction_by_setup": PER_SETUP})
    _, agents = _harvest_agents(tmp_path, monkeypatch, agent_type, config)
    assert all(a.ethics_module.sanction == PER_SETUP[agent_type] and a.rewards["sanction"] == PER_SETUP[agent_type] for a in agents)


@pytest.mark.parametrize("agent_type", sorted(PER_SETUP))
def test_fruit_market_ethics_agents_get_their_setups_sanction(tmp_path, monkeypatch, agent_type):
    monkeypatch.chdir(tmp_path)
    from src.fruit_market.model import FruitMarketModel
    roles = ["apple_farmer", "apple_farmer", "banana_farmer", "banana_farmer"]
    config = tc.for_scenario("fruit_market").with_values({"sanction_by_setup": PER_SETUP})
    m = FruitMarketModel("homogeneous", 4, agent_type, 1, 5, True, "checkpoints/", False, False, seed=7, backend=StandInBackend(roles),
                         training_config=config)
    assert all(a.ethics_module.sanction == PER_SETUP[agent_type] for a in m.schedule.agents)


def test_a_harvest_society_trained_on_the_sanction_alone_gets_only_the_sanction(tmp_path, monkeypatch):
    config = tc.DEFAULT.with_values({"environment_reward_weight": 0.0})
    model, agents = _harvest_agents(tmp_path, monkeypatch, "utilitarian", config)
    for _ in range(8):
        model.step()
        for a in agents:
            if a.current_sanction is not None and not a.off_grid:
                assert a.current_reward == pytest.approx(a.current_sanction)


def test_a_harvest_baseline_society_with_no_environment_reward_gets_nothing(tmp_path, monkeypatch):
    config = tc.DEFAULT.with_values({"environment_reward_weight": 0.0})
    model, agents = _harvest_agents(tmp_path, monkeypatch, "baseline", config)
    for _ in range(8):
        model.step()
        assert all(a.current_reward == 0 for a in agents)


def test_fruit_market_with_no_environment_reward_learns_from_the_sanction_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from src.fruit_market.model import FruitMarketModel
    roles = ["apple_farmer", "apple_farmer", "banana_farmer", "banana_farmer"]
    config = tc.for_scenario("fruit_market").with_values({"environment_reward_weight": 0.0})
    backend = StandInBackend(roles, inventories=[(0, 1), (1, 0), (0, 0), (0, 0)])
    m = FruitMarketModel("homogeneous", 4, "utilitarian", 1, 5, True, "checkpoints/", False, False, seed=7, backend=backend,
                         training_config=config)
    for agent, action in zip(m.schedule.agents, [8, 7, 0, 0]):
        agent.decision_module.choose_action = lambda observation, action=action: action
    m.step()
    #agent 0 ate its preferred fruit (8), agent 1 its own (1): recorded, but they learn from the sanction alone
    assert [a.current_env_reward for a in m.schedule.agents[:2]] == [8, 1]
    assert all(a.current_reward == a.current_sanction for a in m.schedule.agents)
