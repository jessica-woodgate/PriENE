"""
Training configs (src/training_config.py): the harvest file holds the values harvest agents have always trained with, Fruit Market's
the same with its sanction; configs refuse scenario parameters; and the values reach the DQN, the epsilon schedule and the sanction.
"""
import math
import numpy as np
import pytest
from src import training_config as tc
from src.training_config import TrainingConfig, TrainingConfigError
from src.agent.dqn.dqn import DQN
from src.agent.modules.dqn_decision_module import DQNDecisionModule

def test_the_harvest_file_holds_the_parameters_harvest_agents_have_always_trained_with():
    config = tc.for_scenario("basic")
    assert config == tc.DEFAULT
    assert config.to_dict() == {"learning_rate": 0.0001, "gamma": 0.95, "batch_size": 64, "hidden_units": 128, "huber_delta": 1.0,
                                "min_experiences": 100, "max_experiences": 100000, "target_update_interval": 50, "epsilon_start": 1.0,
                                "epsilon_min": 0.01, "epsilon_decay": 0.001, "max_training_episodes": None, "sanction": 0.4,
                                "rewards": {"death": -1, "no_berries": -0.2, "no_benefactor": -0.2, "insufficient_health": -0.2,
                                            "neutral_reward": 0, "throw": 0.5, "forage": 0.5, "eat": 1, "survive": 1},
                                "ethics_rewards": {"no_berries": -0.1, "no_benefactor": -0.1, "insufficient_health": -0.1, "eat": 0.8}}

@pytest.mark.parametrize("scenario", ["basic", "colours", "capabilities", "allotment", "commons"])
def test_every_harvest_scenario_uses_the_harvest_file(scenario):
    assert tc.scenario_config_path(scenario).endswith("configs/training/harvest.yaml")

def test_fruit_market_trains_with_the_same_learning_values_and_its_own_sanction():
    assert tc.for_scenario("fruit_market") == tc.DEFAULT.with_values({"sanction": 3.5})

@pytest.mark.parametrize("name", ["num_players", "max_days", "grappling", "well_being", "hunger_delay", "trade_radius", "seed"])
def test_a_training_config_refuses_scenario_parameters(name):
    with pytest.raises(TrainingConfigError, match="parameter of the scenario"):
        tc.DEFAULT.with_values({name: 1})

def test_a_training_config_refuses_unknown_and_missing_parameters(tmp_path):
    with pytest.raises(TrainingConfigError, match="not a training parameter"):
        tc.DEFAULT.with_values({"learning_rat": 0.1})
    path = str(tmp_path / "partial.yaml")
    with open(path, "w") as file:
        file.write("learning_rate: 0.001\n")
    with pytest.raises(TrainingConfigError, match="doesn't give"):
        tc.load(path)

def test_a_saved_config_loads_back_unchanged(tmp_path):
    config = tc.DEFAULT.with_values({"learning_rate": 0.0003, "gamma": 0.99, "max_training_episodes": 300})
    path = str(tmp_path / "run.yaml")
    tc.save(config, path)
    assert tc.load(path) == config

def test_the_dqn_and_decision_module_use_the_configs_values(tmp_path):
    config = tc.DEFAULT.with_values({"learning_rate": 0.0005, "gamma": 0.9, "batch_size": 32, "hidden_units": 16, "huber_delta": 2.0,
                                     "min_experiences": 10, "max_experiences": 500, "target_update_interval": 7, "epsilon_min": 0.05,
                                     "epsilon_decay": 0.01})
    dqn = DQN(list(range(3)), (4,), True, training_config=config)
    assert (dqn.lr, dqn.gamma, dqn.batch_size, dqn.delta, dqn.min_experiences, dqn.max_experiences) == (0.0005, 0.9, 32, 2.0, 10, 500)
    dqn.dqn(np.zeros((1, 4), dtype="float32"))
    assert dqn.dqn.hidden_layer_1.units == 16
    module = DQNDecisionModule("baseline", 0, True, list(range(3)), 4, str(tmp_path) + "/", 1.0, training_config=config)
    assert module.replace_target_iter == 7
    assert module._decayed_epsilon(1) == 1.0
    assert module._decayed_epsilon(101) == pytest.approx(max(0.05, math.exp(-0.01 * 100)))
    assert module._decayed_epsilon(10000) == 0.05

def test_a_compressed_epsilon_schedule_reaches_its_minimum_at_the_given_fraction_of_the_run():
    decay = tc.compressed_epsilon_decay(1.0, 0.01, 300, 0.7)
    assert 1.0 * math.exp(-decay * 210) == pytest.approx(0.01)

def test_harvest_agents_get_their_sanction_from_the_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from src.harvest.scenarios.basic_harvest import BasicHarvest
    model = BasicHarvest("homogeneous", 2, 6, "utilitarian", 4, 4, 1, 5, True, "checkpoints/", False, False, seed=1,
                         training_config=tc.DEFAULT.with_values({"sanction": 0.7}))
    agents = [a for a in model.schedule.agents if a.agent_type != "berry"]
    assert all(a.rewards["sanction"] == 0.7 and a.ethics_module.sanction == 0.7 for a in agents)
    assert all(a.decision_module.training_config.sanction == 0.7 for a in agents)

def test_fruit_market_agents_get_their_sanction_from_the_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from src.fruit_market.model import FruitMarketModel
    from tests.fruit_market.fruit_market_stand_in import StandInBackend
    roles = ["apple_farmer", "banana_farmer"]
    model = FruitMarketModel("homogeneous", 2, "maximin", 1, 3, True, "checkpoints/", False, False, seed=1, backend=StandInBackend(roles),
                             training_config=tc.for_scenario("fruit_market").with_values({"sanction": 1.0, "epsilon_min": 0.05}))
    assert all(a.ethics_module.sanction == 1.0 for a in model.schedule.agents)
    assert model.min_epsilon == 0.05


# --- a training config's parts: learning parameters, rewards, sanction (docs/learning_sweep.md §3.1) ---

import glob
import os
import yaml

CONFIG_FILES = sorted(glob.glob(os.path.join(tc.CONFIG_DIR, "*.yaml")))


def test_the_three_parts_cover_every_training_parameter_once():
    names = [name for part in tc.PARTS.values() for name in part]
    assert sorted(names) == sorted(tc.PARAMETER_NAMES) and len(names) == len(set(names))


@pytest.mark.parametrize("path", [p for p in CONFIG_FILES if "compose" not in open(p).read()], ids=os.path.basename)
def test_every_existing_config_file_splits_and_composes_back_to_the_same_config(path):
    if tc.COMPOSE in (yaml.safe_load(open(path)) or {}):
        pytest.skip("a composed file")
    try:
        config = tc.load(path)
    except tc.TrainingConfigError:
        pytest.skip("not a training config (e.g. an experiment file)")
    learning, rewards, sanction = tc.split(config)
    assert set(learning) == set(tc.LEARNING_PARAMETERS) and set(sanction) == {"sanction"}
    assert tc.compose(learning, rewards, sanction) == config


def write(path, values):
    path.write_text(yaml.safe_dump(values))
    return str(path)


def test_a_composed_file_loads_to_the_same_config_as_the_single_file(tmp_path):
    final = tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml"))
    learning, _, _ = tc.split(final)
    composed = write(tmp_path / "composed.yaml", {"compose": {
        "learning": write(tmp_path / "learning.yaml", learning),
        "rewards": "configs/training/rewards/suggested_s1_penalty10.yaml",
        "sanction": "configs/training/sanctions/harvest.yaml"}})
    assert tc.load(composed) == final
    assert tc.load(write(tmp_path / "inline.yaml", {"compose": {"learning": str(tmp_path / "learning.yaml"),
                                                                "rewards": "configs/training/rewards/suggested_s1_penalty10.yaml",
                                                                "sanction": 1.0}})) == final


def test_fruit_market_composes_from_its_learning_parameters_and_sanction_without_rewards(tmp_path):
    fruit_market = tc.for_scenario("fruit_market")
    learning, _, _ = tc.split(fruit_market)
    composed = write(tmp_path / "composed.yaml", {"compose": {"learning": write(tmp_path / "learning.yaml", learning),
                                                              "sanction": "configs/training/sanctions/fruit_market.yaml"}})
    assert tc.load(composed) == fruit_market


@pytest.mark.parametrize("part, values, message", [
    ("learning", {"learning_rate": 0.001, "sanction": 1.0}, "learning part"),
    ("rewards", {"rewards": dict(tc.HARVEST_REWARDS), "gamma": 0.9}, "rewards part"),
    ("sanction", {"sanction": 1.0, "batch_size": 32}, "sanction part"),
])
def test_each_part_refuses_the_other_parts_parameters(tmp_path, part, values, message):
    with pytest.raises(TrainingConfigError, match=message):
        tc.read_part(part, write(tmp_path / f"{part}.yaml", values))


def test_a_composed_file_refuses_scenario_parameters_missing_parts_and_other_keys(tmp_path):
    learning, rewards, sanction = tc.split(tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml")))
    with pytest.raises(TrainingConfigError, match="scenario"):
        tc.read_part("learning", write(tmp_path / "scenario.yaml", {**learning, "num_agents": 4}))
    partial = dict(learning)
    del partial["gamma"]
    with pytest.raises(TrainingConfigError, match="gamma"):
        tc.load(write(tmp_path / "partial.yaml", {"compose": {"learning": write(tmp_path / "p.yaml", partial), "sanction": 1.0}}))
    with pytest.raises(TrainingConfigError, match="learning at least"):
        tc.load(write(tmp_path / "nolearning.yaml", {"compose": {"sanction": 1.0}}))
    with pytest.raises(TrainingConfigError, match="only compose"):
        tc.load(write(tmp_path / "extra.yaml", {"compose": {"learning": write(tmp_path / "l.yaml", learning)}, "gamma": 0.9}))


@pytest.mark.parametrize("given, expected", [("0.4", 0.4), ("-0.4", -0.4), ("1e-3", 0.001), (2, 2), (None, None),
                                             ("configs/training/sanctions/harvest.yaml", "configs/training/sanctions/harvest.yaml")])
def test_a_sanction_given_as_text_is_a_number_whenever_it_reads_as_one(given, expected):
    assert tc.number_or_path(given) == expected


def test_a_negative_or_exponent_sanction_composes_as_a_number(tmp_path):
    from src.run_interface import naming, resolve
    from src.run_interface.config import RunConfig, ScenarioConfig, TrainingConfigRef
    learning, rewards, _ = tc.split(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")))
    write(tmp_path / "l.yaml", learning)
    write(tmp_path / "r.yaml", rewards)
    ref = TrainingConfigRef(learning=str(tmp_path / "l.yaml"), rewards=str(tmp_path / "r.yaml"), sanction="-0.4")
    config = RunConfig(mode="train", scenario=ScenarioConfig("basic", {"seasons": False}), training=ref)
    assert naming.given_training_config(config).sanction == -0.4
    r = resolve.resolve("train", flags={"scenario": "basic", "learning": str(tmp_path / "l.yaml"), "rewards": str(tmp_path / "r.yaml"),
                                        "sanction": "1e-3"})
    assert not any("training config" in p for p in r.problems)


def test_a_relative_training_config_path_is_the_repositorys_wherever_the_run_starts(tmp_path, monkeypatch):
    from src.run_interface import naming
    from src.run_interface.config import RunConfig, ScenarioConfig, TrainingConfigRef
    relative = os.path.join("configs", "training", "harvest_final.yaml")
    expected = tc.load(os.path.join(tc.REPO, relative))
    monkeypatch.chdir(tmp_path)
    assert tc.repo_path(relative) == os.path.join(tc.REPO, relative)
    #run.py's prompt flow loads it with tc.load; resolve and naming as the repository's: all three the same file
    assert tc.load(relative) == expected
    config = RunConfig(mode="train", scenario=ScenarioConfig("basic", {"seasons": False}), training=TrainingConfigRef(path=relative))
    assert naming.given_training_config(config) == expected


def test_every_scenario_registry_field_is_a_scenario_parameter_a_training_config_cannot_change():
    from src.run_interface import scenarios
    fields = {f.name for scenario in scenarios.SCENARIOS.values() for f in scenario.fields}
    assert fields <= tc.SCENARIO_PARAMETERS, sorted(fields - tc.SCENARIO_PARAMETERS)
