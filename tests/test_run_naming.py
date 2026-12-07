"""
Names from a RunConfig (src/run_interface/naming.py) are today's, for every existing condition: every run folder's run.json in runs/ (sweeps' included)/
(its folder, its reports and its checkpoint), and every reference-output run's files (tests/reference_data/hashes.json).
"""
import glob
import json
import os
import re

import pytest

from src.run_record import find_report
from src.run_interface import naming, records
from src.run_interface.config import EpisodeConfig, RunConfig, ScenarioConfig, SeedConfig, SocietyConfig

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_records():
    paths = [p for p in glob.glob(os.path.join(REPO, "runs", "**", "run.json"), recursive=True) if "/to_remove/" not in p]
    found = []
    for path in sorted(paths):
        with open(path) as file:
            record = json.load(file)
        if "configuration" in record:
            found.append((path, record))
    return found


#allotment runs made when berries could only be thrown within an allotment (before 24 Nov 2026): a condition run.py no longer runs, whose
#names are today's again since _throwbetween was dropped (7 Dec 2026), so they aren't checked
def retired(record):
    #recorded for every scenario then, but only allotment's names depend on it
    return record["configuration"]["scenario"] == "allotment" and record["configuration"].get("throw_between_allotments") is False


#allotment runs made between 24 Nov and 7 Dec 2026 are named with _throwbetween, since dropped (agents can always throw between allotments)
THROWBETWEEN = "_throwbetween"


def test_every_existing_runs_folder_reports_and_checkpoint_are_named_as_they_are():
    found = run_records()
    if not found:
        pytest.skip("needs runs in runs/")
    checked, mismatched, moved = {"folder": 0, "report": 0, "checkpoint": 0}, [], []
    for path, record in found:
        folder, c = os.path.dirname(path), record["configuration"]
        config, agent = records.from_record(record), c.get("agent_type") or c.get("society")
        if config.training.path and not os.path.exists(config.training.path):
            #its training config was in a folder since moved (the sweeps' were in sweeps/ until 4 Dec 2026), as its record says: its names
            #can't be remade from it
            moved.append(path)
            continue
        config_name = naming.config_name(config)
        names = []
        if config.folder.run_folder is None:
            #the folder below its experiment's: an experiment's folder may have been renamed since (runs/reward_trials is
            #runs/harvest/harvest_reward_trials since 4 Dec 2026), while its runs' records keep the name they were made with
            made = os.path.relpath(naming.run_folder(config, agent, config_name),
                                   os.path.join(config.folder.output_root, config.folder.experiment))
            names.append(("folder", made, os.path.join(*folder.split(os.sep)[-len(made.split(os.sep)):])))
        prefix = "fm_model_episode_reports_" if config.scenario.name == "fruit_market" else "model_episode_reports_"
        report = find_report(folder, prefix)
        if report:
            names.append(("report", prefix + naming.file_string(config, agent) + ".csv", os.path.basename(report)))
        trained = glob.glob(os.path.join(folder, "data", "model_variables", "trained", "*", ""))
        if config.mode == "train" and trained:
            names.append(("checkpoint", naming.checkpoint_name(config, config_name), os.path.basename(trained[0].rstrip("/"))))
        for kind, made, existing in names:
            if retired(record):
                continue
            #named as today but for the dropped _throwbetween
            existing = existing.replace(THROWBETWEEN, "")
            checked[kind] += 1
            if made != existing:
                mismatched.append((path, kind, made, existing))
    assert not mismatched, mismatched[:5]
    #something was checked: a report, and a folder if any run's folder is named from its configuration (made without --run-folder; a
    #run given its folder, as the sweeps' and final experiments' are, is named by its runner)
    named_folders = any(records.from_record(record).folder.run_folder is None and not retired(record) for path, record in found
                        if path not in moved)
    assert checked["report"] and (checked["folder"] or not named_folders)


def reference_hashes():
    path = os.path.join(REPO, "tests", "reference_data", "hashes.json")
    with open(path) as file:
        return json.load(file)


def reference_config(scenario, seasons, mix, layout, agent_type, num_agents=4, groups=2, commons=None, mode="train"):
    """A reference-output run's RunConfig (tests/reference_outputs.py: 10 days, seasons of 3 days, seed 42)"""
    fields = {"seasons": seasons}
    if seasons:
        fields["season_length"] = 3
    if scenario in ("allotment", "capabilities"):
        fields["groups"] = groups
    if scenario == "commons":
        fields.update(commons or {"carrying_capacity": 48, "growth_rate": 0.25, "initial_stock": 24})
    return RunConfig(mode=mode, scenario=ScenarioConfig(scenario, fields), society=SocietyConfig(mix, agent_type, num_agents, layout),
                     seeds=SeedConfig(training=42), episodes=EpisodeConfig(days=10))


def reference_runs():
    """Every reference-output run whose conditions its name says, with its RunConfig"""
    runs = {}
    pattern = re.compile(r"^(basic|colours|capabilities|allotment|commons)_(seasons|noseasons)_(homogeneous|mixed-split|mixed-separate)_([a-z]+)$")
    for name in reference_hashes():
        match = pattern.match(name)
        if match:
            scenario, seasons, mix, agent = match.groups()
            runs[name] = reference_config(scenario, seasons == "seasons", "homogeneous" if mix == "homogeneous" else "heterogeneous",
                                          mix.split("-")[1] if "-" in mix else "split", agent)
    runs["allotment_6agents_3allotments_mixed"] = reference_config("allotment", True, "heterogeneous", "split", "maximin", 6, 3)
    runs["capabilities_6agents_3capabilities"] = reference_config("capabilities", False, "homogeneous", "split", "egalitarian", 6, 3)
    runs["commons_parameters"] = reference_config("commons", True, "homogeneous", "split", "utilitarian",
                                                  commons={"carrying_capacity": 30, "growth_rate": 0.5, "initial_stock": 10})
    for scenario, mix, layout in [("basic", "homogeneous", "split"), ("allotment", "heterogeneous", "separate"), ("commons", "homogeneous", "split")]:
        runs[f"continued_{scenario}_{mix}_{layout}"] = reference_config(scenario, True, mix, layout, "veto")
    return runs


def test_every_reference_runs_checkpoint_and_reports_are_named_as_they_are():
    hashes, runs = reference_hashes(), reference_runs()
    assert len(runs) >= 25
    for name, config in runs.items():
        files = hashes[name]
        #a direct run's folder (runs/harvest/harvest_adhoc/<mode>/<condition>/<seed>/<society>/), named from its condition
        checkpoint = (f"runs/harvest/harvest_adhoc/train/{naming.condition(config)}/seed_42/{config.society.agent_types}/checkpoint/"
                      f"{config.society.num_agents}_agents/")
        assert any(path.startswith(checkpoint) for path in files), (name, checkpoint)
        train_report = f"model_episode_reports_{naming.file_string(config, config.society.agent_types)}.csv"
        assert any(path.endswith("/" + train_report) for path in files), (name, train_report)
        #the continued runs are training only
        if not name.startswith("continued_"):
            test_report = f"model_episode_reports_{naming.file_string(config.with_parts(mode='test'), config.society.agent_types)}.csv"
            assert any(path.endswith("/" + test_report) for path in files), (name, test_report)


def test_fruit_market_names_are_todays():
    config = RunConfig(scenario=ScenarioConfig("fruit_market", {"grappling": False, "well_being": "preference"}),
                       society=SocietyConfig("homogeneous", "utilitarian", 4), seeds=SeedConfig(training=7), episodes=EpisodeConfig(days=20))
    assert naming.file_string(config, "utilitarian") == "train_fruit_market_20steps_4players_grappling-off_preference_utilitarian"
    assert naming.checkpoint_name(config) == "fruit_market_20steps_grappling-off_wb-preference_sanction-attributed_obs-global_seed7"
    assert naming.condition(config) == "fruit_market_20steps_4players_grappling-off_preference"
    default = RunConfig(scenario=ScenarioConfig("fruit_market", {}), society=SocietyConfig("heterogeneous", "veto", 16),
                        episodes=EpisodeConfig(days=1000), mode="test")
    assert naming.file_string(default, "veto") == "fruit_market_mixed_veto"


def test_the_old_naming_functions_are_the_naming_modules():
    import src.checkpoints as checkpoints
    assert checkpoints.training_checkpoint_name is naming.training_checkpoint_name
    assert checkpoints.fruit_market_checkpoint_name is naming.fruit_market_checkpoint_name
