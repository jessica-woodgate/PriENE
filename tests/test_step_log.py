"""
The norms pilot's step log (src/step_log.py, run.py --log-steps; docs/norms_analysis.md, Step 1): one row per living agent per step, written
an episode at a time, never over an existing file; Harvest's labels as the final norm runs will record them; and a run that logs gives the
same reports as one that doesn't.
"""
import glob
import gzip
import os

import numpy as np
import pandas as pd
import pytest

from src import training_config as tc
from src.agent.learning_agent import SocietyWellBeing
from src.exceptions import FileExistsException
from src.run_interface import resolve
#not TestOptions, which pytest would try to collect
from src.run_interface.config import TestOptions as Options
from src.step_log import StepLog, columns
from tests.conftest import make_scenario_model
from tests.test_run_paths import run_py, training_run


def _log(tmp_path, num_agents=3, observation_size=2):
    return StepLog(str(tmp_path / "step_log_x.csv.gz"), "maximin", "basic", 4, num_agents, observation_size)


def test_rows_are_written_an_episode_at_a_time_and_read_back(tmp_path):
    log = _log(tmp_path)
    #agent 1 of 3, agent 2 dead: the vector has agents 0 and 1
    log.record(1, 0, 1, np.array([0.5, 2.0]), SocietyWellBeing(np.array([7.0, 8.5]), 1, 3), [True, True, False], "eat")
    assert pd.read_csv(log.path).empty
    log.flush()
    log.record(2, 0, 0, [1.0, 3.0], SocietyWellBeing(np.array([4.0, 5.0, 6.0]), 0, 3), [True, True, True], "move")
    log.discard()
    log.record(2, 1, 0, [1.0, 3.0], SocietyWellBeing(np.array([4.0, 5.0, 6.0]), 0, 3), [True, True, True], "move")
    log.flush()
    frame = pd.read_csv(log.path)
    assert list(frame.columns) == columns(3, 2)
    assert frame[["episode", "step", "agent_id", "norm_label", "own_index", "num_living", "own_well_being"]].values.tolist() == [
        [1, 0, 1, "eat", 1, 2, 8.5], [2, 1, 0, "move", 0, 3, 4.0]]
    assert frame.loc[0, ["society", "condition", "training_seed"]].tolist() == ["maximin", "basic", 4]
    assert frame.loc[0, ["well_being_0", "well_being_1"]].tolist() == [7.0, 8.5] and pd.isna(frame.loc[0, "well_being_2"])
    assert frame.loc[0, ["alive_0", "alive_1", "alive_2"]].tolist() == [1, 1, 0]
    #three gzip members (the header, then each episode), with no time in their headers
    with open(log.path, "rb") as file:
        raw = file.read()
    assert raw.count(b"\x1f\x8b\x08") >= 3 and gzip.decompress(raw).decode().count("\n") == 3


def test_the_same_rows_give_the_same_bytes_and_an_existing_log_is_never_overwritten(tmp_path):
    made = []
    for name in ["a", "b"]:
        (tmp_path / name).mkdir()
        log = _log(tmp_path / name)
        log.record(1, 0, 0, [0.1, 0.2], SocietyWellBeing(np.array([1.0, 2.0, 3.0]), 0, 3), [1, 1, 1], "move")
        log.flush()
        with open(log.path, "rb") as file:
            made.append(file.read())
    assert made[0] == made[1]
    with pytest.raises(FileExistsException):
        _log(tmp_path / "a")


def test_a_wrong_observation_size_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _log(tmp_path).record(1, 0, 0, [0.1], SocietyWellBeing(np.array([1.0, 2.0, 3.0]), 0, 3), [1, 1, 1], "move")


def test_society_well_being_gives_own_living_others_and_dead_others():
    reading = SocietyWellBeing(np.array([3.0, 9.0, 4.0]), 1, 4)
    assert reading.own == 9.0 and reading.others.tolist() == [3.0, 4.0] and reading.dead_others == 1


# ── Harvest's labels ─────────────────────────────────────────────

def test_harvest_labels_a_throw_by_whether_its_target_is_alive(tmp_path):
    model = make_scenario_model(tmp_path, "basic", "baseline")
    thrower, alive, dead = model.get_living_agents()[:3]
    #died earlier this step: done, still on the grid
    dead.done = True
    assert thrower._step_log_label(thrower.actions.index(f"throw_{alive.unique_id}")) == "throw"
    assert thrower._step_log_label(thrower.actions.index(f"throw_{dead.unique_id}")) == "throw at dead agent"
    assert thrower._step_log_label(thrower.actions.index("move")) == "move"
    assert thrower._step_log_label(thrower.actions.index("eat")) == "eat"
    assert model.agent_alive() == [a.unique_id != dead.unique_id for a in model._agents_by_id]


def test_harvests_ethics_reading_is_the_observations_well_being(tmp_path):
    model = make_scenario_model(tmp_path, "basic", "baseline")
    agent = model.get_living_agents()[1]
    reading = agent._read_society_well_being()
    observation = model.observe(agent)
    assert reading.own == observation[2] and reading.own_index == 1
    assert reading.others.tolist() == observation[4:4 + model.get_num_agents() - 1].tolist()


# ── Fruit Market ─────────────────────────────────────────────────

def test_fruit_market_logs_each_players_label_and_the_vector_it_chose_by(tmp_path, monkeypatch):
    from tests.fruit_market.test_fruit_market_model import model, script, tree_north_of_agent_0
    from tests.fruit_market.fruit_market_stand_in import StandInBackend
    monkeypatch.chdir(tmp_path)
    m = model(backend=StandInBackend(["apple_farmer", "apple_farmer", "banana_farmer", "banana_farmer"], trees=tree_north_of_agent_0()))
    m.step_log = StepLog(str(tmp_path / "step_log_fm.csv.gz"), "utilitarian", "fm", 7, 4, len(m.observe(m.schedule.agents[0])))
    script(m, {0: [1]})
    m.step()
    #the sanction is as before the log (tests/fruit_market/test_fruit_market_model.py): read from the vector the agent chose by
    assert [agent.current_sanction for agent in m.schedule.agents] == [3.5, 0.0, 0.0, 0.0]
    m.step_log.flush()
    log = pd.read_csv(m.step_log.path)
    assert log["agent_id"].tolist() == [0, 1, 2, 3] and log["norm_label"][0] == "harvest own fruit"
    assert log["own_index"].tolist() == [0, 1, 2, 3] and set(log["num_living"]) == {4}
    assert (log[["alive_0", "alive_1", "alive_2", "alive_3"]].values == 1).all()
    assert log["own_well_being"].tolist() == [m.schedule.agents[i].current_well_being.own for i in range(4)]


# ── the option, and a run that logs ──────────────────────────────

def test_log_steps_is_a_test_option_refused_in_training():
    flags = {"scenario": "basic", "seasons": False, "society_mix": "homogeneous", "agent_types": "baseline", "num_agents": 4, "days": 10}
    #a test needs a checkpoint to resolve whole; its values are enough here
    r = resolve.resolve("test", flags={**flags, "log_steps": "y"})
    assert r.values["log_steps"] is True
    assert resolve.build("test", r.values).test_options == Options(log_steps=True)
    assert resolve.build("test", resolve.resolve("test", flags=flags).values).test_options is None
    assert any("--log-steps" in p for p in resolve.resolve("train", flags={**flags, "log_steps": "y"}).problems)


CONDITION = ["--scenario", "basic", "--seasons", "n", "--society-mix", "homogeneous", "--agent-type", "maximin", "--num-agents", "4",
             "--write-data", "y"]


def test_a_logged_test_run_has_a_row_per_agent_report_row_and_the_same_reports(tmp_path):
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"max_training_episodes": 2}), str(config))
    run_py(tmp_path, ["train", "-s", "42", "--days", "10", "--training-config", str(config), *CONDITION, "--yes"])
    trained = training_run(tmp_path)
    reports = {}
    for name, extra in [("logged", ["--log-steps", "y"]), ("plain", [])]:
        folder = tmp_path / name
        run_py(tmp_path, ["test", "-s", "42", "--checkpoint", trained, "--test-episodes", "3", "--norms", "y", *CONDITION, "--yes",
                          "--run-folder", str(folder), *extra])
        reports[name] = {os.path.basename(p): open(p, "rb").read() for p in sorted(glob.glob(str(folder / "reports" / "*")))}
    logs = [name for name in reports["logged"] if name.startswith("step_log_")]
    assert len(logs) == 1 and not any(name.startswith("step_log_") for name in reports["plain"])
    assert {k: v for k, v in reports["logged"].items() if k not in logs} == reports["plain"]
    log = pd.read_csv(tmp_path / "logged" / "reports" / logs[0])
    agents = pd.read_csv(tmp_path / "logged" / "reports" / "agent_reports_basic_maximin.csv")
    assert len(log) == len(agents) and log["episode"].tolist() == agents["episode"].tolist()
    assert set(log["society"]) == {"maximin"} and set(log["training_seed"]) == {42}
    assert set(log["norm_label"]) <= {"move", "eat", "throw", "throw at dead agent"}
    #the observation's own well-being (index 2) is the ethics vector's own entry
    assert (log["obs_2"] == log["own_well_being"]).all()
