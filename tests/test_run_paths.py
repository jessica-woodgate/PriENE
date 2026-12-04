"""
run.py's two ways of being told a run (docs/run_interface.md): its prompts (answered by flags, as today) and a described run (--yes: the
flags resolved into one RunConfig) give the same outputs, file for file, through the one run loop (src/run_interface/execute.py)
"""
import glob
import os
import subprocess
import sys

import pytest

from src import training_config as tc
from src.final_runs import content_hash

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDITION = ["--scenario", "allotment", "--seasons", "y", "--season-length", "3", "--society-mix", "heterogeneous", "--agent-type",
             "maximin", "--num-agents", "4", "--groups", "2", "--layout", "separate", "--write-data", "y"]


def run_py(cwd, args):
    result = subprocess.run([sys.executable, os.path.join(REPO, "run.py"), *args], cwd=cwd, capture_output=True, text=True,
                            stdin=subprocess.DEVNULL)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def outputs(folder):
    return {os.path.relpath(path, folder): content_hash(path) for path in sorted(glob.glob(os.path.join(folder, "data", "**", "*"), recursive=True))
            if os.path.isfile(path)}


def test_prompted_and_described_runs_give_the_same_outputs(tmp_path):
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"max_training_episodes": 3}), str(config))
    made = {}
    for way, extra in [("prompted", []), ("described", ["--yes"])]:
        folder = tmp_path / way
        folder.mkdir()
        run_py(folder, ["train", "-s", "42", "--days", "10", "--training-config", str(config), *CONDITION, *extra])
        trained = glob.glob(str(folder / "data" / "model_variables" / "trained" / "*"))
        assert len(trained) == 1
        out = run_py(folder, ["test", "-s", "42", "--checkpoint", trained[0], "--test-episodes", "2", "--norms", "y", "--norms-module",
                              "rule_based", "--render", "n", *CONDITION, *extra])
        if way == "described":
            assert "Run (test)" in out and "will" in out
        made[way] = outputs(folder)
    assert made["prompted"] and made["prompted"] == made["described"]


FRUIT_MARKET = ["--scenario", "fruit_market", "--society-mix", "homogeneous", "--agent-type", "utilitarian", "--write-data", "y"]


def test_prompted_and_described_fruit_market_runs_give_the_same_outputs(tmp_path):
    pytest.importorskip("meltingpot")
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "fruit_market.yaml")).with_values({"max_training_episodes": 1}), str(config))
    made = {}
    for way, extra in [("prompted", []), ("described", ["--yes"])]:
        folder = tmp_path / way
        folder.mkdir()
        run_py(folder, ["train", "-s", "42", "--steps", "3", "--players", "2", "--grappling", "n", "--well-being", "need",
                        "--sanction-mode", "attributed", "--observation", "global", "--training-config", str(config),
                        *FRUIT_MARKET, *extra])
        trained = glob.glob(str(folder / "data" / "model_variables" / "trained" / "*"))
        assert len(trained) == 1
        run_py(folder, ["test", "-s", "42", "--checkpoint", trained[0], "--test-episodes", "2", "--norms", "y", "--norms-module",
                        "rule_based", *FRUIT_MARKET, *extra])
        #Melting Pot's substrate isn't reproducible run to run (the same command twice writes different reports), so the two ways are
        #compared by the files they write and the settings recorded beside the checkpoint
        with open(os.path.join(trained[0], "2_agents", "settings.json")) as file:
            made[way] = (sorted(outputs(folder)), file.read())
    assert made["prompted"][0] and made["prompted"] == made["described"]


def test_a_described_run_with_problems_runs_nothing_and_lists_them(tmp_path):
    result = subprocess.run([sys.executable, os.path.join(REPO, "run.py"), "train", "--yes", "--scenario", "allotment", "--society-mix",
                             "heterogeneous", "--layout", "separate", "--groups", "3", "--num-agents", "5", "--steps", "10"],
                            cwd=tmp_path, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert result.returncode == 2 and "problems; nothing was run" in result.stderr
    for expected in ("--num-agents 5", "separate allotments need an even number", "--steps: not a condition of allotment"):
        assert expected in result.stderr
    assert not (tmp_path / "data").exists()
