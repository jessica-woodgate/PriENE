"""run.py's interface (docs/run_interface.md): RunConfig, the seed registry"""
import pytest
import yaml

from src.runs import seeds
from src.runs.config import RunConfig, ScenarioConfig, SeedConfig, SocietyConfig


# --- RunConfig ---

def test_a_run_config_goes_to_yaml_and_back_unchanged():
    config = RunConfig(mode="test", scenario=ScenarioConfig("allotment", {"seasons": True, "season_length": 25, "groups": 2}),
                       society=SocietyConfig(mix="heterogeneous", agent_types="maximin", num_agents=6, layout="separate"),
                       seeds=SeedConfig(training=3, test=4000, purpose="final"))
    text = yaml.safe_dump(config.to_dict(), sort_keys=False)
    assert RunConfig.from_dict(yaml.safe_load(text)) == config
    assert RunConfig.from_dict({}) == RunConfig()


def test_a_run_config_refuses_unknown_parts_and_keys():
    with pytest.raises(ValueError, match="unknown parts"):
        RunConfig.from_dict({"scenery": {}})
    with pytest.raises(ValueError, match="unknown keys in society"):
        RunConfig.from_dict({"society": {"agents": 4}})


def test_run_configs_are_frozen_and_compared_by_value():
    config = RunConfig()
    with pytest.raises(Exception):
        config.mode = "test"
    assert config.with_parts(mode="test") == RunConfig(mode="test") != config


# --- the seed registry ---

def test_the_seed_registry_holds_every_reserved_set_once():
    assert seeds.training_seeds("final") == [1, 2, 3, 4, 5]
    assert seeds.training_seeds("reward_trials") == [101, 102, 103] and seeds.training_seeds("sweeps") == [201, 202, 203]
    assert [seeds.test_seeds(p) for p in ("reference", "reward_ablation_validation", "sweep_validation", "final")] == [[1000], [2000], [3000], [4000]]


def test_the_tools_reserved_sets_come_from_the_registry_unchanged():
    from src import experiments, final_runs
    from src.sweep import harvest
    from src.sweep.engine import spec
    assert final_runs.SEEDS == [1, 2, 3, 4, 5] and final_runs.TUNING_SEEDS == {101, 102, 103, 201, 202, 203}
    assert final_runs.TUNING_TEST_SEEDS == {1000, 2000, 3000}
    for module in (harvest, spec):
        assert module.RESERVED_TRAINING_SEEDS == {1, 2, 3, 4, 5, 101, 102, 103} and module.RESERVED_TEST_SEEDS == {1000, 2000, 4000}
    assert experiments.DEFAULTS["test_seed"] == 4000


@pytest.mark.parametrize("training, test, purpose, expected", [
    ([201], 4000, "final", ["training seed 201 is reserved for sweeps"]),
    ([1], 3000, "sweeps", ["training seed 1 is reserved for final"]),
    ([201], 3000, "sweeps", []),
    ([3], 4000, "final", []),
    ([42], 1000, "adhoc", []),
    ([1], 4000, "adhoc", ["training seed 1 is reserved for final", "test seed 4000 is reserved for final"]),
])
def test_seeds_reserved_for_another_purpose_are_found(training, test, purpose, expected):
    found = seeds.problems(training, test, purpose)
    assert [problem.split(" (")[0] for problem in found] == expected
