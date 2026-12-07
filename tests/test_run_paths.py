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


#a run folder's own record (times, the machine, the directory) is left out
RECORD = {"run.json", "status.json", "run.log"}


def outputs(folder):
    return {os.path.relpath(path, folder): content_hash(path) for path in sorted(glob.glob(os.path.join(folder, "runs", "**", "*"), recursive=True))
            if os.path.isfile(path) and os.path.basename(path) not in RECORD}


def training_run(folder, environment="harvest"):
    """The one training run's folder a direct run.py train made (runs/<environment>/<environment>_adhoc/train/...)"""
    found = glob.glob(str(folder / "runs" / environment / f"{environment}_adhoc" / "train" / "*" / "*" / "*" / ""))
    assert len(found) == 1, found
    return found[0].rstrip("/")


def test_prompted_and_described_runs_give_the_same_outputs(tmp_path):
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"max_training_episodes": 3}), str(config))
    made = {}
    for way, extra in [("prompted", []), ("described", ["--yes"])]:
        folder = tmp_path / way
        folder.mkdir()
        run_py(folder, ["train", "-s", "42", "--days", "10", "--training-config", str(config), *CONDITION, *extra])
        out = run_py(folder, ["test", "-s", "42", "--checkpoint", training_run(folder), "--test-episodes", "2", "--norms", "y", "--norms-module",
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
        trained = training_run(folder, "fruit_market")
        run_py(folder, ["test", "-s", "42", "--checkpoint", trained, "--test-episodes", "2", "--norms", "y", "--norms-module",
                        "rule_based", *FRUIT_MARKET, *extra])
        #Melting Pot's substrate isn't reproducible run to run (the same command twice writes different reports), so the two ways are
        #compared by the files they write and the settings recorded beside the checkpoint
        with open(os.path.join(trained, "checkpoint", "2_agents", "settings.json")) as file:
            made[way] = (sorted(outputs(folder)), file.read())
    assert made["prompted"][0] and made["prompted"] == made["described"]


def test_a_dry_run_prints_the_summary_and_the_resolved_yaml_and_runs_nothing(tmp_path):
    #piped answers (as an old job script's heredoc) aren't prompts: a dry run without the fields runs nothing and lists them
    result = subprocess.run([sys.executable, os.path.join(REPO, "run.py"), "train", "--dry-run"], cwd=tmp_path, capture_output=True,
                            text=True, input="basic\nn\n200\nhomogeneous\nbaseline\n4\ny\n", timeout=120)
    assert result.returncode == 2 and "problems; nothing was run" in result.stderr
    assert not (tmp_path / "runs").exists()
    out = run_py(tmp_path, ["train", "--dry-run", "--days", "200", *CONDITION])
    assert "Run (train)" in out and "will" in out and "mode: train" in out
    assert not (tmp_path / "runs").exists()


def test_a_flag_given_with_its_default_value_still_overrides_the_run_file(tmp_path):
    out = run_py(tmp_path, ["train", "--dry-run", "--seed", "7", "--checkpoint-every", "5", "--days", "200", *CONDITION])
    run_file = tmp_path / "run.yaml"
    run_file.write_text(out[out.index("mode: train"):])
    assert "training: 7" in run_file.read_text() and "checkpoint_every: 5" in run_file.read_text()
    #--seed 42 and --checkpoint-every 1 are argparse's defaults: given, they still win over the file's values (flags > --config)
    again = run_py(tmp_path, ["train", "--dry-run", "--config", str(run_file), "--seed", "42", "--checkpoint-every", "1"])
    resolved = again[again.index("mode: train"):]
    assert "training: 42" in resolved and "checkpoint_every: 1" in resolved
    #not given: the file's values
    kept = run_py(tmp_path, ["train", "--dry-run", "--config", str(run_file)])
    assert "training: 7" in kept[kept.index("mode: train"):]


def test_a_fruit_market_test_refuses_a_training_config_other_than_its_checkpoints(tmp_path, monkeypatch):
    pytest.importorskip("meltingpot")
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "fruit_market.yaml")).with_values({"max_training_episodes": 1}), str(config))
    other = tmp_path / "other.yaml"
    tc.save(tc.load(str(config)).with_values({"learning_rate": 0.0123}), str(other))
    run_py(tmp_path, ["train", "-s", "42", "--steps", "3", "--players", "2", "--grappling", "n", "--well-being", "need",
                      "--sanction-mode", "attributed", "--observation", "global", "--training-config", str(config), *FRUIT_MARKET, "--yes"])
    trained = training_run(tmp_path, "fruit_market")
    out = run_py(tmp_path, ["test", "-s", "42", "--checkpoint", trained, "--test-episodes", "1", "--norms", "n", *FRUIT_MARKET,
                            "--training-config", str(config), "--dry-run"])
    import dataclasses
    import yaml
    from src.run_interface import execute
    from src.run_interface.config import RunConfig, TrainingConfigRef
    resolved = RunConfig.from_dict(yaml.safe_load(out[out.index("mode: test"):]))
    #execute itself (as the prompt flow reaches it) checks a given file, or composed parts, against the checkpoint's
    learning = tmp_path / "learning.yaml"
    learning.write_text(yaml.safe_dump(tc.split(tc.load(str(other)))[0]))
    monkeypatch.chdir(tmp_path)
    sanction = os.path.join(tc.CONFIG_DIR, "sanctions", "fruit_market.yaml")
    for ref in [TrainingConfigRef(path=str(other)), TrainingConfigRef(learning=str(learning), sanction=sanction)]:
        with pytest.raises(SystemExit, match="isn't the training config"):
            execute.execute_fruit_market(dataclasses.replace(resolved, training=ref))


@pytest.mark.parametrize("flag", [["--learning", "configs/training/harvest.yaml"], ["--sanction", "0.4"], ["--purpose", "adhoc"]])
def test_flags_only_the_described_flow_knows_send_a_run_there_rather_than_being_ignored(tmp_path, flag):
    #without --yes, --preset or --config these flags went to the prompt flow, which ignored them and trained with the scenario's config
    result = subprocess.run([sys.executable, os.path.join(REPO, "run.py"), "train", *flag], cwd=tmp_path, capture_output=True, text=True,
                            input="basic\nn\n200\nhomogeneous\nbaseline\n4\ny\n", timeout=120)
    assert result.returncode == 2 and "problems; nothing was run" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_a_described_run_with_problems_runs_nothing_and_lists_them(tmp_path):
    result = subprocess.run([sys.executable, os.path.join(REPO, "run.py"), "train", "--yes", "--scenario", "allotment", "--society-mix",
                             "heterogeneous", "--layout", "separate", "--groups", "3", "--num-agents", "5", "--steps", "10"],
                            cwd=tmp_path, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert result.returncode == 2 and "problems; nothing was run" in result.stderr
    for expected in ("--num-agents 5", "separate allotments need an even number", "--steps: not a condition of allotment"):
        assert expected in result.stderr
    assert not (tmp_path / "data").exists()
