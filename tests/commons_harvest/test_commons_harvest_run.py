"""
run.py's commons_harvest scenario end to end with the real substrate (skipped without Melting Pot): training through the described flow
saves a checkpoint named by its settings, and testing loads it with the settings it was trained with and writes Commons Harvest's reports;
the prompt flow hands Commons Harvest to the registry's prompts. Baseline and ethics agents.
"""
import glob
import io
import json
import os
import runpy
import sys

import pandas as pd
import pytest

pytest.importorskip("meltingpot")

from src.commons_harvest.model import CommonsHarvestModel

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def short_training(monkeypatch):
    #training stops once exploration has decayed below this, i.e. a step into its second episode
    original_init = CommonsHarvestModel.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.min_epsilon = 0.9995
    monkeypatch.setattr(CommonsHarvestModel, "__init__", init)


def run(argv, monkeypatch, answers=()):
    monkeypatch.setattr(sys, "argv", [os.path.join(REPO, "run.py"), *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(answers) + "\n"))
    with pytest.raises(SystemExit) as finished:
        runpy.run_path(os.path.join(REPO, "run.py"), run_name="__main__")
    assert finished.value.code == 0


def adhoc_run(root, mode):
    found = glob.glob(os.path.join(str(root), "runs", "commons_harvest", "commons_harvest_adhoc", mode, "*", "*", "*", ""))
    assert len(found) == 1, found
    return found[0]


@pytest.mark.parametrize("agent_type", ["baseline", "utilitarian"])
def test_commons_harvest_trains_then_tests_through_run_py(in_tmp_dir, short_training, monkeypatch, agent_type):
    run(["train", "--yes", "-s", "42", "--scenario", "commons_harvest", "--steps", "20", "--players", "2", "--zapping", "n",
         "--agent-type", agent_type], monkeypatch)
    trained = adhoc_run(in_tmp_dir, "train")
    checkpoint = trained + "checkpoint/2_agents/"
    with open(checkpoint + "settings.json") as file:
        assert json.load(file) == {"scenario": "commons_harvest", "substrate": "open", "max_days": 20, "num_agents": 2, "zapping": False,
                                   "well_being": "wealth", "sanction": "attributed", "observation": "global", "seed": 42,
                                   "society_mix": "homogeneous"}
    assert sorted(os.listdir(checkpoint + agent_type)) == ["agent_0", "agent_1"]
    name = f"commons_harvest_20steps_2players_zapping-off_{agent_type}"
    assert list(pd.read_csv(f"{trained}reports/ch_model_episode_reports_train_{name}.csv")["episode"]) == [1]
    monkeypatch.chdir(in_tmp_dir)
    run(["test", "--yes", "--scenario", "commons_harvest", "--checkpoint", trained, "--test-episodes", "2", "--agent-type", agent_type,
         "--norms", "y"], monkeypatch)
    reports = adhoc_run(in_tmp_dir, "test") + "reports/"
    agents = pd.read_csv(f"{reports}ch_agent_reports_{name}.csv")
    assert len(agents) == 2 * 20 * 2 and set(agents["action"]).isdisjoint({7})
    assert (agents["ethics_sanction"].isna().all()) == (agent_type == "baseline")
    assert list(pd.read_csv(f"{reports}ch_model_episode_reports_{name}.csv")["episode"]) == [1, 2]
    assert os.path.exists(f"{reports}{name}_emerged_norms.json")


def test_the_prompt_flow_hands_commons_harvest_to_the_registrys_prompts(in_tmp_dir, short_training, monkeypatch):
    #not a terminal, so the registry's flow resolves the given flags and the scenario answered at the prompt, without asking
    run(["train", "-s", "7", "--steps", "10", "--players", "2", "--agent-type", "maximin"], monkeypatch, answers=["commons_harvest"])
    trained = adhoc_run(in_tmp_dir, "train")
    assert os.path.exists(trained + "checkpoint/2_agents/maximin")
