"""From flags, a --config YAML file, a preset, answers and defaults to one RunConfig, with every problem at once (src/run_interface/resolve.py)"""
import os

import pytest
import yaml

from src import training_config as tc
from src.run_interface import resolve as rs
from src.run_interface import scenarios

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def example(scenario):
    """A value for each field of scenario that isn't its default, as flags give them (text)"""
    values = {"scenario": scenario}
    for f in scenarios.get(scenario).fields:
        choices = f.choices_for({"num_agents": 6})
        if f.kind == "bool":
            values[f.name] = "y" if not f.default_for({}) else "n"
        elif choices:
            #a field with one choice (Commons Harvest's well-being) is given its only value
            others = [c for c in choices if c != f.default_for({"num_agents": 6})] or list(choices)
            values[f.name] = str(others[-1] if f.name != "agent_types" else "maximin")
        elif f.kind == "int":
            values[f.name] = ("2" if f.name in ("groups", "initial_stock") else "3" if f.name == "season_length"
                              else "4" if f.name == "players" else "20")
        elif f.kind == "float":
            values[f.name] = "0.5"
    if scenario not in ("fruit_market", "commons_harvest"):
        values["num_agents"], values["seasons"] = "6", "y"
        if scenario == "allotment":
            values["society_mix"] = "heterogeneous"
    return values


@pytest.mark.parametrize("scenario", list(scenarios.SCENARIOS))
def test_every_field_given_by_flag_by_yaml_or_by_answer_gives_the_same_run(scenario, tmp_path):
    flags = example(scenario)
    by_flags = rs.resolve("train", flags=flags)
    assert not by_flags.problems, by_flags.problems
    #the same run's YAML, read back
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(by_flags.config.to_dict()))
    mode, values = rs.read_run_file(str(path))
    by_file = rs.resolve(mode, file_values=values)
    assert by_file.config == by_flags.config and set(by_file.sources.values()) <= {"file", "default"}
    #the same answered at prompts
    answers = dict(flags)
    by_answers = rs.resolve("train", flags={"scenario": scenario}, ask=lambda f, values, default: answers.get(f.name))
    assert by_answers.config == by_flags.config


def test_flags_override_the_file_which_overrides_answers_presets_and_defaults():
    file_values = {"scenario": "colours", "seed": 5, "num_agents": 6}
    r = rs.resolve("train", flags={"seed": "9"}, file_values=file_values, preset="paper",
                   ask=lambda f, values, default: {"num_agents": "2", "seasons": "y"}.get(f.name))
    assert r.config.seeds.training == 9 and r.sources["seed"] == "flag"
    assert r.config.society.num_agents == 6 and r.sources["num_agents"] == "file"
    assert r.config.scenario.get("seasons") is True and r.sources["seasons"] == "answer"
    assert r.config.society.agent_types == "all" and r.sources["agent_types"] == "preset"
    assert r.sources["checkpoint_every"] == "default"


def test_the_paper_preset_is_run_pys_defaults():
    train = rs.resolve("train", preset="paper").config
    assert (train.scenario.name, train.episodes.days, train.society.mix, train.society.agent_types, train.society.num_agents) == (
        "basic", 200, "homogeneous", "all", 4)
    test = rs.resolve("test", preset="paper")
    assert test.values["scenario"] == "colours" and test.values["checkpoint"] == "200_days" and test.values["norms_module"] == "rule_based"


@pytest.mark.parametrize("checkpoint, days", [("200_days", 200), ("50_days", 50), (None, 200)])
def test_an_archived_checkpoints_days_come_from_its_name(checkpoint, days):
    #the paper's archived checkpoints have no settings.json: their days are in their name, so the run folder isn't named "Nonedays";
    #None: the paper preset's own checkpoint (200_days)
    r = rs.resolve("test", flags={"checkpoint": checkpoint} if checkpoint else {}, preset="paper")
    from src.run_interface import interactive
    assert r.values["days"] == days and r.sources["days"] == "checkpoint"
    assert f"colours_4agents_{days}days" in interactive.summary(r)


def test_every_problem_is_found_at_once():
    r = rs.resolve("train", flags={"scenario": "allotment", "society_mix": "heterogeneous", "layout": "separate", "groups": "3",
                                   "num_agents": "6", "seed": "201", "until_converged": True, "write_data": "n", "steps": "100",
                                   "purpose": "final", "wind": "3"})
    found = "\n".join(r.problems)
    for expected in ("separate allotments need an even number", "--until-converged: needs the run's data written",
                     "--steps: not a condition of allotment (it is fruit_market's and commons_harvest's)", "training seed 201 is reserved for sweeps",
                     "--wind: not a field of any run"):
        assert expected in found
    assert r.config is None and len(r.problems) == 5


def test_until_converged_is_accepted_for_fruit_market_which_has_its_own_convergence_criterion():
    #refused until 9 Dec 2026, when Fruit Market had no convergence monitor (src/convergence.py CRITERIA now has its criterion)
    r = rs.resolve("train", flags={"scenario": "fruit_market", "until_converged": True, "society_mix": "homogeneous",
                                   "agent_type": "baseline", "write_data": "y"})
    assert not r.problems and r.config.training_options.until_converged


def test_a_fruit_market_runs_reports_are_found_when_checking_its_training_is_finished(tmp_path):
    import json
    from src.convergence import CONVERGENCE_PREFIX, training_finished
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "fm_model_episode_reports_train_x.csv").write_text("episode\n1\n")
    assert not training_finished(str(tmp_path))
    (reports / f"{CONVERGENCE_PREFIX}train_x.json").write_text(json.dumps({"converged": True}))
    assert training_finished(str(tmp_path))


def test_a_reserved_seed_warns_a_direct_run_but_stops_a_final_one():
    direct = rs.resolve("train", flags={"scenario": "basic", "seed": "201"})
    assert direct.config is not None and direct.warnings == ["training seed 201 is reserved for sweeps (configs/seeds.yaml)"]
    final = rs.resolve("train", flags={"scenario": "basic", "seed": "201", "purpose": "final"})
    assert final.config is None and "reserved for sweeps" in final.problems[0]


def test_non_interactive_resolution_never_asks_and_names_what_is_missing():
    r = rs.resolve("train", flags={})
    assert r.problems == ["--scenario: needed (basic, colours, capabilities, allotment, commons, fruit_market, commons_harvest)"]


def test_a_composed_training_config_resolves_as_the_single_file(tmp_path):
    learning, _, _ = tc.split(tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml")))
    (tmp_path / "learning.yaml").write_text(yaml.safe_dump(learning))
    single = rs.resolve("train", flags={"scenario": "basic", "training_config": "configs/training/harvest_final.yaml"})
    parts = rs.resolve("train", flags={"scenario": "basic", "learning": str(tmp_path / "learning.yaml"),
                                       "rewards": "configs/training/rewards/suggested_s1_penalty10.yaml", "sanction": "1.0"})
    assert not single.problems and not parts.problems
    assert tc.load(os.path.join(REPO, single.config.training.path)) == tc.compose(
        tc.read_part("learning", parts.config.training.learning), tc.read_part("rewards", parts.config.training.rewards), {"sanction": 1.0})
    assert single.config.training.hashes
    both = rs.resolve("train", flags={"scenario": "basic", "training_config": "configs/training/harvest_final.yaml", "learning": "x.yaml"})
    assert "give one file, or the parts" in both.problems[0]


def test_a_test_run_takes_its_days_from_its_checkpoint_and_refuses_another_training_config(tmp_path):
    import json
    checkpoint = tmp_path / "trained"
    (checkpoint / "4_agents").mkdir(parents=True)
    trained = tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml")).to_dict()
    (checkpoint / "4_agents" / "settings.json").write_text(json.dumps({"max_days": 50, "training_config": trained}))
    r = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(checkpoint), "agent_types": "maximin"})
    assert not r.problems and r.config.episodes.days == 50 and r.sources["days"] == "checkpoint"
    other = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(checkpoint), "training_config": "configs/training/harvest.yaml"})
    assert "isn't the one the checkpoint was trained with" in other.problems[0]
    missing = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(tmp_path / "nowhere")})
    assert "not a run's folder" in missing.problems[0]


def test_a_test_run_takes_its_number_of_agents_from_its_checkpoint(tmp_path):
    """The checkpoint's only <n>_agents, else the default's; a number it hasn't is refused, as is a choice left open (code review B22)"""
    import json
    trained = tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml")).to_dict()

    def checkpoint(name, *counts):
        for n in counts:
            (tmp_path / name / f"{n}_agents").mkdir(parents=True)
            (tmp_path / name / f"{n}_agents" / "settings.json").write_text(json.dumps({"max_days": 10 * n, "training_config": trained}))
        return str(tmp_path / name)
    only = rs.resolve("test", flags={"scenario": "colours", "checkpoint": checkpoint("six", 6)})
    assert not only.problems and only.config.society.num_agents == 6 and only.sources["num_agents"] == "checkpoint"
    assert only.config.episodes.days == 60
    both = checkpoint("both", 4, 6)
    default = rs.resolve("test", flags={"scenario": "colours", "checkpoint": both})
    assert not default.problems and default.config.society.num_agents == 4 and default.config.episodes.days == 40
    chosen = rs.resolve("test", flags={"scenario": "colours", "checkpoint": both, "num_agents": "6"})
    assert not chosen.problems and chosen.config.society.num_agents == 6 and chosen.config.episodes.days == 60
    missing = rs.resolve("test", flags={"scenario": "colours", "checkpoint": both, "num_agents": "8"})
    assert "--num-agents 8: the checkpoint has no 8_agents (it has 4_agents, 6_agents)" in missing.problems
    open_choice = rs.resolve("test", flags={"scenario": "colours", "checkpoint": checkpoint("open", 6, 8)})
    assert "--num-agents: the checkpoint has 6_agents, 8_agents; give one" in open_choice.problems


def test_a_fruit_market_test_reads_its_players_numerically_or_as_given(tmp_path):
    """16_agents sorts before 2_agents as text: the default (16) is taken, or the players given (code review B22)"""
    import json
    trained = tc.for_scenario("fruit_market").to_dict()
    for players in [2, 16]:
        folder = tmp_path / "trained" / f"{players}_agents"
        folder.mkdir(parents=True)
        (folder / "settings.json").write_text(json.dumps({
            "scenario": "fruit_market", "max_days": 100, "num_agents": players, "grappling": False, "well_being": "hunger",
            "sanction": "none", "observation": "full", "training_config": trained}))
    default = rs.resolve("test", flags={"scenario": "fruit_market", "checkpoint": str(tmp_path / "trained")})
    assert default.values["players"] == 16
    given = rs.resolve("test", flags={"scenario": "fruit_market", "checkpoint": str(tmp_path / "trained"), "players": "2"})
    assert given.values["players"] == 2 and given.values["_checkpoint_path"].endswith("2_agents/")


def test_a_recorded_test_run_resolves_again_and_refuses_days_other_than_its_checkpoints(tmp_path):
    """A test's run.json records its checkpoint's days: read back (--config), they are the checkpoint's; other days are refused (code
    review B7)"""
    import json
    checkpoint = tmp_path / "trained"
    (checkpoint / "4_agents").mkdir(parents=True)
    trained = tc.load(os.path.join(tc.CONFIG_DIR, "harvest_final.yaml")).to_dict()
    (checkpoint / "4_agents" / "settings.json").write_text(json.dumps({"max_days": 50, "training_config": trained}))
    first = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(checkpoint), "agent_types": "maximin"})
    assert not first.problems
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"mode": "test", **first.config.to_dict()}))
    mode, values = rs.read_run_file(str(path))
    again = rs.resolve(mode, file_values=values)
    assert not again.problems, again.problems
    assert again.config == first.config
    flagged = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(checkpoint), "days": "50"})
    assert not flagged.problems and flagged.config.episodes.days == 50
    other = rs.resolve("test", flags={"scenario": "colours", "checkpoint": str(checkpoint), "days": "100"})
    assert other.problems == ["--days 100: the checkpoint was trained with 50, and a test runs at its checkpoint's"]


def test_old_flag_names_still_work():
    assert rs.resolve("train", flags={"scenario": "basic", "agent_type": "veto"}).config.society.agent_types == "veto"


def test_validate_finds_a_run_files_problems_and_checks_experiment_and_sweep_files(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"mode": "train", "scenario": {"name": "allotment", "fields": {"groups": 9}},
                                   "society": {"num_agents": 4}}))
    kind, problems, _ = rs.validate_file(str(bad))
    assert kind == "run" and problems == ["--groups 9 must be at most 4"]
    assert rs.validate_file(os.path.join(REPO, "configs", "experiments", "harvest_final.yaml"))[:2] == ("final experiment", [])
    assert rs.validate_file(os.path.join(REPO, "configs", "sweeps", "harvest_learning.yaml"))[:2] == ("learning-parameter sweep", [])
    assert rs.validate_file(os.path.join(REPO, "configs", "experiments", "harvest_example.yaml"))[:2] == ("experiment", [])
