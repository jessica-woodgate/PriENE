"""
Testing a frozen final experiment's networks again (src/norms_test.py): the experiment file and what it refuses, the runs it plans (reaching
the training experiment by a relative path, with the step logs on), freezing, and refusing to run once the training experiment or its
checkpoints have changed.
"""
import json
import os
import subprocess

import pytest
import yaml

from src import final_runs as fr
from src import norms_test as nt
from src.run_record import write_status
from tests.test_final_runs import experiment_file as final_file, frozen as frozen_final, git_repo, REPO, SOCIETIES


def verified_final(tmp_path):
    """A frozen final experiment whose training is marked verified, with one checkpoint file recorded"""
    experiment, repo = frozen_final(tmp_path)
    folder = experiment["folder"]
    checkpoint = os.path.join(folder, "train", "maximin", "seed_2", "checkpoint", "4_agents")
    os.makedirs(checkpoint)
    with open(os.path.join(checkpoint, "weights.bin"), "wb") as file:
        file.write(b"weights")
    manifest = fr.read_manifest(experiment)
    manifest["training_complete"] = True
    manifest["checkpoint_checksums"] = {"train/maximin/seed_2": {"checkpoint/4_agents/weights.bin": fr.content_hash(
        os.path.join(checkpoint, "weights.bin"))}}
    with open(os.path.join(folder, fr.MANIFEST), "w") as file:
        json.dump(manifest, file)
    return experiment, repo


def pilot_file(tmp_path, training, **changes):
    values = {"kind": "norms_test", "name": "harvest_norms_pilot_test", "output_root": str(tmp_path / "runs"),
              "training_experiment": training["folder"], "purpose": "norms_pilot", "societies": ["maximin", "baseline"],
              "seeds": [2, 5], "test_seed": 6000, "test_episodes": 200, "norms": "y", "norms_module": "rule_based",
              "norms_config": None, "log_steps": "y", "num_threads": 1,
              "tests": [{"scenario": "allotment", "seasons": "y", "season_length": 25, "groups": 2}]}
    values.update(changes)
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    return str(path)


def test_the_runs_test_the_training_experiments_networks_with_the_step_logs_on(tmp_path):
    training, _ = verified_final(tmp_path)
    experiment = nt.load(pilot_file(tmp_path, training))
    runs = nt.plan(experiment)
    assert [r["id"] for r in runs] == [f"test/allotment_seasons25_2groups/{s}/train_seed_{n}" for s in ["maximin", "baseline"] for n in [2, 5]]
    command = runs[0]["command"]
    #the training experiment is a sibling folder, reached relative to this one
    assert command[command.index("--checkpoint") + 1] == "{experiment}/../harvest_final_test/train/maximin/seed_2"
    assert command[command.index("--training-config") + 1] == "{experiment}/../harvest_final_test/training_config.yaml"
    for flag, value in [("--purpose", "norms_pilot"), ("--test-seed", "6000"), ("--test-episodes", "200"), ("--log-steps", "y"),
                        ("--norms", "y"), ("--agent-type", "maximin"), ("--seed", "2"), ("--season-length", "25")]:
        assert command[command.index(flag) + 1] == value, flag
    assert "--yes" in command


@pytest.mark.parametrize("changes, refused", [
    ({"test_seed": 4000}, "test seed 4000"),
    ({"test_seed": 1234}, "isn't norms_pilot's"),
    ({"purpose": "sweeps"}, "purpose sweeps"),
    ({"seeds": [6]}, r"seeds \[6\]"),
    ({"societies": ["maximin", "maximin"]}, "societies"),
    ({"tests": [{"scenario": "basic", "seasons": "y", "season_length": 10}]}, "not one of the training experiment's"),
    ({"norms_config": "configs/norms/x.yaml"}, "norms_config"),
    ({"extra": 1}, "unknown settings"),
])
def test_bad_experiment_files_are_refused(tmp_path, changes, refused):
    training, _ = verified_final(tmp_path)
    with pytest.raises(nt.NormsTestError, match=refused):
        nt.load(pilot_file(tmp_path, training, **changes))


def test_a_training_experiment_not_yet_verified_is_refused(tmp_path):
    training, _ = frozen_final(tmp_path)
    with pytest.raises(nt.NormsTestError, match="isn't verified"):
        nt.load(pilot_file(tmp_path, training))


def test_freezing_records_the_training_experiment_and_running_refuses_once_it_changes(tmp_path):
    training, repo = verified_final(tmp_path)
    experiment = nt.load(pilot_file(tmp_path, training))
    manifest = nt.freeze(experiment, repo=repo, log=lambda *a: None)
    assert manifest["kind"] == nt.KIND and manifest["training_experiment"]["folder"] == "../harvest_final_test"
    assert len(manifest["runs"]) == 4 and os.path.exists(os.path.join(experiment["folder"], "README.md"))
    with pytest.raises(nt.NormsTestError, match="already frozen"):
        nt.freeze(experiment, repo=repo, log=lambda *a: None)
    launched = []

    def launch(folder, run, log_path):
        launched.append(run["id"])
        os.makedirs(os.path.join(folder, run["id"]))
        write_status(os.path.join(folder, run["id"]), "complete")
        return "complete"

    outcomes = nt.run(experiment, repo=repo, launch=launch, log=lambda *a: None)
    assert sorted(outcomes) == sorted(launched) and set(outcomes.values()) == {"complete"}
    assert set(nt.run(experiment, repo=repo, launch=launch, log=lambda *a: None).values()) == {"complete (skipped)"}
    #a changed checkpoint: refused
    weights = os.path.join(training["folder"], "train", "maximin", "seed_2", "checkpoint", "4_agents", "weights.bin")
    with open(weights, "wb") as file:
        file.write(b"other weights")
    with pytest.raises(nt.NormsTestError, match="checkpoint files differ"):
        nt.run(experiment, repo=repo, launch=launch, log=lambda *a: None)
    #a changed training manifest: refused
    with open(os.path.join(training["folder"], fr.MANIFEST), "a") as file:
        file.write("\n")
    with pytest.raises(nt.NormsTestError, match="training experiment .* has changed"):
        nt.check_frozen(experiment, repo=repo)


def test_one_job_script_per_society_runs_each_seed_in_every_condition_as_a_step(tmp_path):
    training, repo = verified_final(tmp_path)
    experiment = nt.load(pilot_file(tmp_path, training, tests=[{"scenario": "allotment", "seasons": "y", "season_length": 25, "groups": 2},
                                                                {"scenario": "colours", "seasons": "n"}]))
    with pytest.raises(nt.NormsTestError, match="isn't frozen"):
        nt.job_scripts(experiment)
    nt.freeze(experiment, repo=repo, log=lambda *a: None)
    scripts = nt.job_scripts(experiment, "01:00:00", 1, "acct", "grace", ["module load cray-python"], mem_per_cpu="8G")
    assert sorted(os.path.basename(s) for s in scripts) == ["baseline.sh", "maximin.sh"]
    text = open(os.path.join(experiment["folder"], "jobs", "maximin.sh")).read()
    for line in ["#SBATCH --ntasks=2", "#SBATCH --time=01:00:00", "#SBATCH --job-name=harvest_norms_pilot_test_maximin",
                 "#SBATCH --account=acct", "#SBATCH --partition=grace", "#SBATCH --mem-per-cpu=8G", "#SBATCH --signal=B:USR1@600",
                 "module load cray-python"]:
        assert line in text.splitlines()
    steps = [line for line in text.splitlines() if line.startswith("srun ")]
    assert [line.split("--only ")[1].rstrip(" &").split() for line in steps] == [
        [f"test/allotment_seasons25_2groups/maximin/train_seed_{s}", f"test/colours_noseasons/maximin/train_seed_{s}"] for s in [2, 5]]
    assert f"EXPERIMENT_FILE={experiment['folder']}/run.yaml" in text.splitlines() and text.rstrip().endswith("wait")
    subprocess.run(["bash", "-n", scripts[0]], check=True)
    with pytest.raises(nt.NormsTestError, match="over 24"):
        nt.job_scripts(experiment, "25:00:00")


def test_the_shipped_pilot_file_tests_every_network_in_every_final_condition():
    with open(os.path.join(REPO, "configs", "experiments", "harvest_norms_pilot.yaml")) as file:
        pilot = yaml.safe_load(file)
    with open(os.path.join(REPO, "configs", "experiments", "harvest_final.yaml")) as file:
        final = yaml.safe_load(file)
    assert pilot["kind"] == nt.KIND and set(pilot) == nt.KEYS
    assert pilot["societies"] == final["societies"] == SOCIETIES and pilot["seeds"] == final["seeds"]
    assert pilot["tests"] == final["tests"]
    assert (pilot["purpose"], pilot["test_seed"], pilot["test_episodes"], pilot["log_steps"]) == ("norms_pilot", 6000, 200, "y")
    assert pilot["training_experiment"] == "runs/harvest/harvest_final"


def test_every_planned_condition_is_one_run_py_accepts_for_a_homogeneous_society(tmp_path):
    """
    The runs are launched with --yes, where run.py refuses a condition that doesn't apply. The pilot's 80 allotment runs failed on
    final_runs' --layout split, a mixed society's condition (15 Dec 2026): every condition of the shipped files must now resolve
    """
    from src.run_interface import resolve as rs
    checkpoint = tmp_path / "trained"
    (checkpoint / "4_agents").mkdir(parents=True)
    (checkpoint / "4_agents" / "settings.json").write_text(json.dumps({"max_days": 200}))
    for name in ["harvest_norms_pilot", "harvest_norms_final"]:
        with open(os.path.join(REPO, "configs", "experiments", f"{name}.yaml")) as file:
            tests = yaml.safe_load(file)["tests"]
        for test in tests:
            flags = nt.scenario_flags(test, 4)
            assert "--layout" not in flags
            given = {flag[2:].replace("-", "_"): value for flag, value in zip(flags[::2], flags[1::2])}
            r = rs.resolve("test", flags={**given, "checkpoint": str(checkpoint), "society_mix": "homogeneous", "agent_types": "maximin"})
            assert not [p for p in r.problems if "not a condition" in p], (test, r.problems)
