"""run.py's interface (src/run_interface/): RunConfig, the seed registry"""
import pytest
import yaml

from src.run_interface import seeds
from src.run_interface.config import RunConfig, ScenarioConfig, SeedConfig, SocietyConfig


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
    #the calibration has no training seeds of its own: it shares the final experiments'
    assert seeds.test_seeds("calibration") == [5000] and seeds.training_seeds("calibration") == [1, 2, 3, 4, 5]
    #the norms pilot tests the final experiments' networks (their training seeds) on a test seed of its own
    assert seeds.test_seeds("norms_pilot") == [6000] and seeds.training_seeds("norms_pilot") == [1, 2, 3, 4, 5]
    assert seeds.owners(1, "training") == ["final"]


def test_the_tools_reserved_sets_come_from_the_registry_unchanged():
    from src import experiments, final_runs
    from src.sweep.engine import spec
    assert final_runs.SEEDS == [1, 2, 3, 4, 5] and final_runs.TUNING_SEEDS == {101, 102, 103, 201, 202, 203}
    #the sanction calibration's test seed (5000) and the norms pilot's (6000) are reserved from the final experiments and the sweeps too
    assert final_runs.TUNING_TEST_SEEDS == {1000, 2000, 3000, 5000, 6000}
    for module in (spec,):
        assert module.RESERVED_TRAINING_SEEDS == {1, 2, 3, 4, 5, 101, 102, 103} and module.RESERVED_TEST_SEEDS == {1000, 2000, 4000, 5000, 6000}
    assert experiments.DEFAULTS["test_seed"] == 4000


# --- the scenario registry ---

from src.run_interface import scenarios
from src.run_interface.scenarios.fields import Field


def test_every_scenario_is_registered_with_run_pys_values():
    assert list(scenarios.SCENARIOS) == ["basic", "colours", "capabilities", "allotment", "commons", "fruit_market", "commons_harvest"]
    basic = scenarios.get("basic").defaults("train")
    #run.py's defaults (PAPER_DEFAULTS): no seasons, 200 days, homogeneous, every agent type, 4 agents
    assert basic == {"seasons": False, "days": 200, "society_mix": "homogeneous", "agent_types": "all", "num_agents": 4}
    assert scenarios.get("allotment").defaults("train")["groups"] == 2
    assert scenarios.get("allotment").defaults("train", {"num_agents": 2, "society_mix": "heterogeneous"})["layout"] == "split"
    assert "layout" not in scenarios.get("allotment").defaults("train")
    assert "days" not in scenarios.get("basic").defaults("test")


def test_the_registrys_copies_of_model_values_are_the_models():
    from src.harvest.scenarios.commons_harvest import CommonsHarvest
    from src.fruit_market.features import OBSERVATION_MODES
    from src.fruit_market.sanction import SANCTION_MODES
    from src.fruit_market.well_being import WELL_BEING_MODES
    from src.fruit_market import run_scenario as fruit_market
    from src.harvest import run_scenarios as harvest
    assert (harvest.CARRYING_CAPACITY_PER_AGENT, harvest.DEFAULT_GROWTH_RATE) == (CommonsHarvest.CARRYING_CAPACITY_PER_AGENT,
                                                                              CommonsHarvest.DEFAULT_GROWTH_RATE)
    assert (list(fruit_market.WELL_BEING_MODES), list(fruit_market.SANCTION_MODES), list(fruit_market.OBSERVATION_MODES)) == (
        list(WELL_BEING_MODES), list(SANCTION_MODES), list(OBSERVATION_MODES))


def test_derived_values_are_run_pys():
    assert scenarios.get("allotment").derived({"num_agents": 6, "groups": 2}) == {"grid": "24 x 12", "berries": 18, "regrowth delays": "0-2"}
    assert scenarios.get("colours").derived({"num_agents": 4}) == {"grid": "8 x 8", "berries": 12}
    commons = scenarios.get("commons").defaults("train", {"num_agents": 4})
    #run.py: min(12 per agent, cells less agents), half of it to start
    assert (commons["carrying_capacity"], commons["initial_stock"]) == (48, 24)


@pytest.mark.parametrize("name, values, mode, expected", [
    ("allotment", {"society_mix": "heterogeneous", "layout": "separate", "groups": 3, "num_agents": 6}, "train", ["separate allotments need"]),
    ("allotment", {"society_mix": "heterogeneous", "num_agents": 5}, "train", ["isn't one of", "even number of agents"]),
    ("allotment", {"layout": "separate"}, "train", ["--layout: not a condition of allotment train runs here"]),
    ("capabilities", {"groups": 5, "num_agents": 4}, "train", ["--groups 5 must be at most 4"]),
    ("commons", {"num_agents": 4, "carrying_capacity": 61}, "train", ["--carrying-capacity 61 must be at most 60"]),
    ("commons", {"num_agents": 4, "carrying_capacity": 10, "initial_stock": 11}, "train", ["--initial-stock 11 must be at most 10"]),
    ("commons", {"growth_rate": 0.0}, "train", ["--growth-rate 0.0 must be more than 0"]),
    ("basic", {"steps": 100}, "train", ["--steps: not a condition of basic (it is fruit_market's and commons_harvest's)"]),
    ("basic", {"days": 100}, "test", ["--days: not a condition of basic test runs (only train)"]),
    ("basic", {"society_mix": "heterogeneous", "agent_types": "baseline"}, "train", ["baseline isn't run alone"]),
    ("basic", {"seasons": True, "season_length": 300, "days": 200}, "train", ["longer than an episode"]),
    ("fruit_market", {"players": 6}, "train", ["--players 6 isn't one of [2, 4, 8, 16]"]),
    ("basic", {"seasons": True, "season_length": 25}, "train", []),
])
def test_each_rule_finds_its_problem(name, values, mode, expected):
    found = scenarios.problems(name, values, mode)
    assert len(found) == len(expected) and all(e in f for e, f in zip(expected, found)), found


def test_describe_lists_every_field_with_its_default_allowed_values_modes_and_help():
    text = scenarios.describe("allotment")
    for name in ("seasons", "season_length", "days", "society_mix", "agent_types", "num_agents", "groups", "layout"):
        assert f"  {name} " in text
    assert "regrowth delays 0-2" in text and "split, separate" in text
    assert "players" in scenarios.describe("fruit_market") and "2, 4, 8, 16" in scenarios.describe("fruit_market")


def test_a_new_field_needs_only_its_declaration():
    from src.harvest import run_scenarios

    class Toy(run_scenarios.Basic):
        name = "toy"

        def own_fields(self):
            return [Field("wind", "float", 0.5, minimum=0, maximum=1, help="how strongly berries drift", prompt="How much wind")]
    toy = Toy()
    assert toy.defaults("train")["wind"] == 0.5 and toy.field("wind").flag == "--wind"
    assert toy.problems({"wind": 2.0}, "train") == ["--wind 2.0 must be at most 1"]
    assert "  wind " in toy.describe() and "how strongly berries drift" in toy.describe()


def test_field_values_parse_from_flags_prompts_and_yaml_alike():
    seasons, groups, rate = Field("seasons", "bool"), Field("groups", "int"), Field("growth_rate", "float")
    assert [seasons.parse(v) for v in ("y", "n", "yes", True, "false")] == [True, False, True, True, False]
    assert groups.parse("3") == groups.parse(3) == 3 and rate.parse("0.5") == rate.parse(0.5) == 0.5
    with pytest.raises(ValueError, match="whole number"):
        groups.parse("two")


@pytest.mark.parametrize("training, test, purpose, expected", [
    ([201], 4000, "final", ["training seed 201 is reserved for sweeps"]),
    ([1], 3000, "sweeps", ["training seed 1 is reserved for final"]),
    ([201], 3000, "sweeps", []),
    ([3], 4000, "final", []),
    ([42], 1000, "adhoc", []),
    ([1], 4000, "adhoc", ["training seed 1 is reserved for final", "test seed 4000 is reserved for final"]),
    #the calibration shares the final experiments' training seeds, but not their test seed, nor anyone else's seeds
    ([1, 2, 3, 4, 5], 5000, "calibration", []),
    ([1], 4000, "calibration", ["test seed 4000 is reserved for final"]),
    ([201], 5000, "calibration", ["training seed 201 is reserved for sweeps"]),
    ([1], 5000, "final", ["test seed 5000 is reserved for calibration"]),
    ([42], 5000, "adhoc", ["test seed 5000 is reserved for calibration"]),
    #the norms pilot shares the final experiments' training seeds; its test seed and the final tests' are kept apart both ways
    ([1, 2, 3, 4, 5], 6000, "norms_pilot", []),
    ([1], 4000, "norms_pilot", ["test seed 4000 is reserved for final"]),
    ([1], 6000, "final", ["test seed 6000 is reserved for norms_pilot"]),
])
def test_seeds_reserved_for_another_purpose_are_found(training, test, purpose, expected):
    found = seeds.problems(training, test, purpose)
    assert [problem.split(" (")[0] for problem in found] == expected


# --- a test's training config ---

def checkpoint_trained_with(folder, training_config):
    """A checkpoint folder whose settings.json records the training config it was trained with (None: the scenario's own)"""
    import json
    import os
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "settings.json"), "w") as file:
        json.dump({} if training_config is None else {"training_config": training_config.to_dict()}, file)
    return str(folder) + "/"


def test_a_test_given_the_default_training_config_is_refused_if_its_checkpoint_was_trained_with_another(tmp_path):
    import os
    from src import training_config as tc
    from src.run_interface import execute
    from src.run_interface.config import TrainingConfigRef
    default_path = os.path.join(tc.CONFIG_DIR, "harvest.yaml")
    other = tc.load(default_path).with_values({"learning_rate": 0.123})
    config = RunConfig(mode="test", scenario=ScenarioConfig("basic", {"seasons": False}), training=TrainingConfigRef(path=default_path))
    with pytest.raises(SystemExit, match="isn't the training config"):
        execute.training_config_of(config, checkpoint_trained_with(tmp_path / "other", other))
    #the default, for a checkpoint trained with its scenario's own (not recorded) or recorded as the default, is accepted
    assert execute.training_config_of(config, checkpoint_trained_with(tmp_path / "own", None))[0] == tc.load(default_path)
    assert execute.training_config_of(config, checkpoint_trained_with(tmp_path / "same", tc.load(default_path)))[0] == tc.load(default_path)


def composed_parts(tmp_path):
    """Training config parts (a learning part of its own) and the config they compose to"""
    import os
    from src import training_config as tc
    learning, rewards, _ = tc.split(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"learning_rate": 0.0321}))
    (tmp_path / "fast_learning.yaml").write_text(yaml.safe_dump(learning))
    (tmp_path / "harvest_rewards.yaml").write_text(yaml.safe_dump(rewards))
    from src.run_interface.config import TrainingConfigRef
    return TrainingConfigRef(learning=str(tmp_path / "fast_learning.yaml"), rewards=str(tmp_path / "harvest_rewards.yaml"), sanction=0.4)


def test_the_summary_names_the_run_folder_the_run_writes_when_given_training_config_parts(tmp_path):
    from src.run_interface import execute, naming
    parts = composed_parts(tmp_path)
    train = RunConfig(mode="train", scenario=ScenarioConfig("basic", {"seasons": False}), training=parts)
    assert naming.config_name(train) == execute.training_config_of(train)[1] == "fast_learning"
    composed = execute.training_config_of(train)[0]
    test = RunConfig(mode="test", scenario=ScenarioConfig("basic", {"seasons": False}), training=parts)
    assert naming.config_name(test) == execute.training_config_of(test, checkpoint_trained_with(tmp_path / "c", composed))[1] == "fast_learning"


def test_fruit_market_runs_with_other_training_configs_get_folders_of_their_own(tmp_path):
    import dataclasses
    import os
    from src import training_config as tc
    from src.run_interface import naming
    from src.run_interface.config import TrainingConfigRef
    own = os.path.join(tc.CONFIG_DIR, "fruit_market.yaml")
    other = tmp_path / "fast.yaml"
    tc.save(tc.load(own).with_values({"learning_rate": 0.0321}), str(other))
    base = RunConfig(mode="train", scenario=ScenarioConfig("fruit_market", {}), society=SocietyConfig("homogeneous", "baseline", 16))
    plain = naming.condition(base, naming.config_name(base))
    assert naming.config_name(dataclasses.replace(base, training=TrainingConfigRef(path=own))) is None
    fast = dataclasses.replace(base, training=TrainingConfigRef(path=str(other)))
    assert naming.config_name(fast) == "fast" and naming.condition(fast, naming.config_name(fast)) == plain + "_fast"


def test_will_says_what_relaunching_a_complete_direct_run_does(tmp_path, monkeypatch):
    import dataclasses
    from src.run_interface import interactive, naming
    from src.run_interface.config import TrainingOptions
    from src.run_record import write_status
    monkeypatch.chdir(tmp_path)

    def complete(config):
        import os
        folder = naming.run_folder(naming.in_a_run_folder(config), config.society.agent_types, naming.config_name(config))
        os.makedirs(folder)
        write_status(folder, "complete")
        return config
    society = SocietyConfig("homogeneous", "baseline", 4)
    test = complete(RunConfig(mode="test", scenario=ScenarioConfig("basic", {"seasons": False}), society=society))
    assert interactive.will(test).startswith("run again")
    train = complete(RunConfig(mode="train", scenario=ScenarioConfig("basic", {"seasons": False}), society=society))
    assert interactive.will(train).startswith("ask")
    assert interactive.will(dataclasses.replace(train, training_options=TrainingOptions(continue_run=True))).startswith("continue")
    assert interactive.will(dataclasses.replace(train, training_options=TrainingOptions(continue_run=False))) == "do nothing (complete)"
