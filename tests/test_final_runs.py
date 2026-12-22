"""The final experiments (src/final_runs.py): the experiment file, freezing, runs' folders, job scripts, running, status and verifying"""
import json
import os
import subprocess
import sys

import pytest
import yaml

from src import final_runs as fr
from src import output_paths
from src import training_config as tc
from src.run_record import read_status, write_status, STATUS_FILE

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOCIETIES = ["baseline", "utilitarian", "maximin", "egalitarian", "average", "majoritarian", "optimist", "veto"]


def final_config(tmp_path, **values):
    """A training config marked final, as python run.py sweep --harvest --write-final writes one"""
    path = str(tmp_path / "final_config.yaml")
    tc.save(tc.load(os.path.join(REPO, "configs", "training", "harvest.yaml")).with_values(values), path)
    tc.mark_final(path)
    return path


def experiment_file(tmp_path, config=None, **changes):
    values = {"kind": "final_training", "name": "harvest_final_test", "output_root": str(tmp_path / "runs"),
              "training_config": config or final_config(tmp_path),
              "train": {"scenario": "basic", "seasons": "n", "days": 200, "num_agents": 4, "society_mix": "homogeneous"},
              "societies": SOCIETIES, "seeds": [1, 2, 3, 4, 5], "until_converged": True, "convergence_max_episodes": 10000,
              "checkpoint_every": 10, "num_threads": 1, "test_seed": 4000, "test_episodes": 1000, "norms": "y", "norms_module": "rule_based",
              "tests": [{"scenario": "colours", "seasons": "n"}, {"scenario": "allotment", "seasons": "y", "season_length": 25, "groups": 2}]}
    values.update(changes)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    return str(path)


def git_repo(tmp_path):
    """A repository with code in it, committed"""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "code.py").write_text("x = 1\n")
    for command in (["init", "-q"], ["add", "."], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "code"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True, capture_output=True)
    return str(repo)


def frozen(tmp_path, **changes):
    repo = git_repo(tmp_path)
    experiment = fr.load(experiment_file(tmp_path, **changes))
    fr.freeze(experiment, repo=repo, log=lambda *a: None)
    return experiment, repo


# --- the experiment file ---

def test_the_experiment_file_gives_every_society_trained_with_seeds_1_to_5_and_tested_in_each_condition(tmp_path):
    experiment = fr.load(experiment_file(tmp_path))
    runs = fr.plan(experiment)
    train = [r for r in runs if r["mode"] == "train"]
    assert len(train) == 40 and {(r["society"], r["seed"]) for r in train} == {(s, n) for s in SOCIETIES for n in range(1, 6)}
    assert len(runs) == 40 + 2 * 40
    assert {r["id"] for r in train} >= {"train/baseline/seed_1", "train/veto/seed_5"}
    assert "test/allotment_seasons25_2groups/maximin/train_seed_3" in {r["id"] for r in runs}
    command = train[0]["command"]
    for flag in ["--until-converged", "--convergence-max-episodes", "10000", "--checkpoint-every", "10", "--num-threads", "1"]:
        assert flag in command
    assert command[command.index("--training-config") + 1] == "{experiment}/training_config.yaml"
    test = [r for r in runs if r["mode"] == "test"][0]
    assert test["command"][test["command"].index("--test-seed") + 1] == "4000"
    assert test["command"][test["command"].index("--checkpoint") + 1] == "{experiment}/" + test["trained"]


def test_the_shipped_final_harvest_experiment_file_is_valid():
    experiment = fr.load(os.path.join(REPO, "configs", "experiments", "harvest_final.yaml"))
    assert experiment["seeds"] == [1, 2, 3, 4, 5] and experiment["test_seed"] == 4000
    assert len(fr.plan(experiment)) == 40 + 40 * 8


@pytest.mark.parametrize("seeds, named", [([201, 202, 203], "[201, 202, 203]"), ([101, 2, 3, 4, 5], "[101]"), ([1, 2, 3], None),
                                         ([1, 2, 3, 4, 6], None)])
def test_seeds_other_than_1_to_5_are_refused_and_tuning_seeds_named(tmp_path, seeds, named):
    with pytest.raises(fr.FinalRunError, match="seeds") as error:
        fr.load(experiment_file(tmp_path, seeds=seeds))
    if named:
        assert named in str(error.value) and "tuning" in str(error.value)


@pytest.mark.parametrize("changes, message", [
    ({"societies": ["baseline", "kantian"]}, "societies"),
    ({"test_seed": 3000}, "tuning"),
    ({"tests": [{"scenario": "colours", "seasons": "n", "groups": 2}]}, "groups is only for"),
    ({"tests": [{"scenario": "basic", "seasons": "n", "season_length": 25}]}, "season_length is only for seasons"),
    ({"tests": [{"scenario": "commons", "seasons": "n"}]}, "scenario must be one of"),
    ({"train": {"scenario": "colours", "seasons": "n", "days": 200, "num_agents": 4}}, "train in basic"),
    ({"train": {"scenario": "basic", "seasons": "n", "days": 200, "num_agents": 4, "society_mix": "heterogeneous"}}, "homogeneous"),
    ({"until_converged": False}, "until_converged"),
    ({"extra": 1}, "unknown settings"),
])
def test_settings_that_dont_apply_are_refused(tmp_path, changes, message):
    with pytest.raises(fr.FinalRunError, match=message):
        fr.load(experiment_file(tmp_path, **changes))


def test_a_training_config_not_marked_final_or_edited_since_is_refused(tmp_path):
    unmarked = str(tmp_path / "unmarked.yaml")
    tc.save(tc.load(os.path.join(REPO, "configs", "training", "harvest.yaml")), unmarked)
    with pytest.raises(fr.FinalRunError, match="isn't marked final"):
        fr.load(experiment_file(tmp_path, config=unmarked))
    config = final_config(tmp_path)
    assert tc.final_problem(config) is None
    with open(config) as file:
        text = file.read()
    with open(config, "w") as file:
        file.write(text.replace("gamma: 0.95", "gamma: 0.9"))
    with pytest.raises(fr.FinalRunError, match="edited since"):
        fr.load(experiment_file(tmp_path, config=config))


# --- freezing ---

def test_freezing_copies_the_files_once_with_their_hashes_and_records_the_commit_and_machine(tmp_path):
    experiment, repo = frozen(tmp_path)
    folder = experiment["folder"]
    manifest = json.loads(open(os.path.join(folder, "manifest.json")).read())
    for name in ["run.yaml", "training_config.yaml"]:
        assert manifest["files"][name]["sha256"] == fr.sha256(os.path.join(folder, name))
    assert open(os.path.join(folder, "run.yaml")).read() == open(experiment["path"]).read()
    assert manifest["git_commit"] == subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert manifest["allow_dirty"] is False and manifest["dirty_files"] == []
    assert {"hostname", "cpu", "architecture"} <= set(manifest["machine"]) and manifest["packages"]["python"]
    assert len(manifest["runs"]) == 120 and all(not os.path.isabs(r["id"]) for r in manifest["runs"])
    for sub in ["train", "test", "analysis", "jobs", "README.md"]:
        assert os.path.exists(os.path.join(folder, sub))
    with pytest.raises(fr.FinalRunError, match="already frozen"):
        fr.freeze(experiment, repo=repo, log=lambda *a: None)


def test_freezing_refuses_uncommitted_code_unless_allowed_and_then_records_it(tmp_path):
    repo = git_repo(tmp_path)
    open(os.path.join(repo, "src", "code.py"), "a").write("y = 2\n")
    experiment = fr.load(experiment_file(tmp_path))
    with pytest.raises(fr.FinalRunError, match="uncommitted changes"):
        fr.freeze(experiment, repo=repo, log=lambda *a: None)
    assert not os.path.exists(os.path.join(experiment["folder"], "manifest.json"))
    manifest = fr.freeze(experiment, allow_dirty=True, repo=repo, log=lambda *a: None)
    assert manifest["allow_dirty"] is True and manifest["dirty_files"] == ["src/code.py"]


@pytest.mark.parametrize("change", ["frozen config", "experiment file", "code commit", "uncommitted code"])
def test_after_freezing_a_changed_file_or_commit_refuses_to_run(tmp_path, change):
    experiment, repo = frozen(tmp_path)
    fr.check_frozen(experiment, repo)
    if change == "frozen config":
        open(os.path.join(experiment["folder"], "training_config.yaml"), "a").write("# edited\n")
    elif change == "experiment file":
        open(experiment["path"], "a").write("# edited\n")
    elif change == "code commit":
        open(os.path.join(repo, "src", "code.py"), "a").write("y = 2\n")
        subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "more"], check=True)
    else:
        open(os.path.join(repo, "src", "code.py"), "a").write("y = 2\n")
    with pytest.raises(fr.FinalRunError, match="refusing to run"):
        fr.check_frozen(experiment, repo)
    with pytest.raises(fr.FinalRunError, match="refusing to run"):
        fr.run(experiment, repo=repo, launch=lambda *a: pytest.fail("launched"), log=lambda *a: None)


def test_after_freezing_other_packages_or_other_uncommitted_code_refuse_to_run(tmp_path, monkeypatch):
    """The package versions frozen are compared, and with --allow-dirty the uncommitted code frozen"""
    from src import freezing
    repo = git_repo(tmp_path)
    open(os.path.join(repo, "src", "code.py"), "a").write("y = 2\n")
    experiment = fr.load(experiment_file(tmp_path))
    manifest = fr.freeze(experiment, allow_dirty=True, repo=repo, log=lambda *a: None)
    assert set(manifest["dirty_sha256"]) == {"src/code.py"}
    fr.check_frozen(experiment, repo)
    #other uncommitted changes than those frozen
    open(os.path.join(repo, "src", "code.py"), "a").write("z = 3\n")
    with pytest.raises(fr.FinalRunError, match="uncommitted changes differ"):
        fr.check_frozen(experiment, repo)
    open(os.path.join(repo, "src", "code.py"), "w").write("x = 1\ny = 2\n")
    fr.check_frozen(experiment, repo)
    #another TensorFlow than the one frozen
    versions = freezing.package_versions()
    monkeypatch.setattr(freezing, "package_versions", lambda: {**versions, "tensorflow": "9.9.9"})
    with pytest.raises(fr.FinalRunError, match="tensorflow is 9.9.9, not the frozen"):
        fr.check_frozen(experiment, repo)


def commit_code(repo, line="y = 2\n"):
    open(os.path.join(repo, "src", "code.py"), "a").write(line)
    subprocess.run(["git", "-C", repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "more"], check=True)
    return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def test_refreezing_moves_the_experiment_to_the_new_commit_and_verify_accepts_runs_from_either(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    first = fr.read_manifest(experiment)["git_commit"]
    second = commit_code(repo)
    with pytest.raises(fr.FinalRunError, match="refusing to run"):
        fr.check_frozen(experiment, repo)
    fr.refreeze(experiment, "a restructure: moves only", repo=repo, log=lambda *a: None)
    manifest = fr.check_frozen(experiment, repo)
    assert manifest["git_commit"] == second and [h["git_commit"] for h in manifest["code_history"]] == [first]
    assert manifest["code_history"][0]["reason"] == "a restructure: moves only"
    assert first[:10] in open(os.path.join(experiment["folder"], "README.md")).read()
    config = tc.load(os.path.join(experiment["folder"], "training_config.yaml")).to_dict()
    train = [r for r in manifest["runs"] if r["mode"] == "train"]
    for i, run in enumerate(train):
        fake_trained(experiment, run, first if i < 2 else second, config)
    assert fr.verify(experiment, repo=repo, loader=lambda path: None, log=lambda *a: None) == []


@pytest.mark.parametrize("change", ["uncommitted code", "same commit", "frozen config", "experiment file"])
def test_refreezing_refuses_uncommitted_code_the_same_commit_and_changed_files(tmp_path, change):
    experiment, repo = frozen(tmp_path)
    if change != "same commit":
        commit_code(repo)
    if change == "uncommitted code":
        open(os.path.join(repo, "src", "code.py"), "a").write("z = 3\n")
    elif change == "frozen config":
        open(os.path.join(experiment["folder"], "training_config.yaml"), "a").write("# edited\n")
    elif change == "experiment file":
        open(experiment["path"], "a").write("# edited\n")
    before = fr.read_manifest(experiment)
    with pytest.raises(fr.FinalRunError, match="not refrozen"):
        fr.refreeze(experiment, "reason", repo=repo, log=lambda *a: None)
    assert fr.read_manifest(experiment) == before


def renamed_file(experiment, name, **changes):
    with open(experiment["path"]) as file:
        values = yaml.safe_load(file)
    path = os.path.join(os.path.dirname(experiment["path"]), f"{name}.yaml")
    with open(path, "w") as file:
        yaml.safe_dump({**values, "name": name, **changes}, file, sort_keys=False)
    return path


def test_relocating_moves_the_frozen_experiment_and_its_runs_to_its_new_name(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    old_folder = experiment["folder"]
    run_folder = os.path.join(old_folder, "train", "baseline", "seed_1")
    fake_training(run_folder, "complete")
    moved = fr.load(renamed_file(experiment, "harvest_moved"))
    fr.relocate(moved, old_folder, "renamed", repo=repo, log=lambda *a: None)
    assert not os.path.exists(old_folder) and os.path.exists(os.path.join(moved["folder"], "train", "baseline", "seed_1", "status.json"))
    manifest = fr.check_frozen(moved, repo)
    assert manifest["experiment"] == "harvest_moved" and manifest["relocations"][0]["from_name"] == experiment["name"]
    assert all(r["command"][r["command"].index("--experiment") + 1] == "harvest_moved" for r in manifest["runs"])
    assert fr.run_state(moved["folder"], next(r for r in manifest["runs"] if r["id"] == "train/baseline/seed_1")) == "complete"


@pytest.mark.parametrize("change", [{"checkpoint_every": 20}, {"test_episodes": 5}])
def test_relocating_refuses_any_other_change_to_the_experiment(tmp_path, change):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    moved = fr.load(renamed_file(experiment, "harvest_moved", **change))
    with pytest.raises(fr.FinalRunError, match="not relocated"):
        fr.relocate(moved, experiment["folder"], "renamed", repo=repo, log=lambda *a: None)
    assert os.path.exists(os.path.join(experiment["folder"], "manifest.json"))


def edited_file(experiment, **changes):
    with open(experiment["path"]) as file:
        values = yaml.safe_load(file)
    with open(experiment["path"], "w") as file:
        yaml.safe_dump({**values, **changes}, file, sort_keys=False)
    return fr.load(experiment["path"])


def test_amending_the_tests_before_any_has_started_keeps_the_training_runs(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    before = fr.read_manifest(experiment)
    fake_training(os.path.join(experiment["folder"], "train", "baseline", "seed_1"), "complete")
    amended = edited_file(experiment, test_episodes=500)
    with pytest.raises(fr.FinalRunError, match="refusing to run"):
        fr.check_frozen(amended, repo)
    fr.amend_tests(amended, "fewer test episodes", repo=repo, log=lambda *a: None)
    manifest = fr.check_frozen(amended, repo)
    tests = [r for r in manifest["runs"] if r["mode"] == "test"]
    assert tests and all(r["command"][r["command"].index("--test-episodes") + 1] == "500" for r in tests)
    assert [r for r in manifest["runs"] if r["mode"] == "train"] == [r for r in before["runs"] if r["mode"] == "train"]
    assert manifest["git_commit"] == before["git_commit"]
    assert manifest["test_amendments"][0]["changed"] == {"test_episodes": [1000, 500]}
    assert manifest["test_amendments"][0]["reason"] == "fewer test episodes"
    with open(os.path.join(experiment["folder"], "run.yaml")) as file:
        assert yaml.safe_load(file)["test_episodes"] == 500
    assert "500 episodes" in open(os.path.join(experiment["folder"], "README.md")).read()
    assert fr.run_state(experiment["folder"], next(r for r in manifest["runs"] if r["id"] == "train/baseline/seed_1")) == "complete"


@pytest.mark.parametrize("change", ["training setting", "a test started", "other commit", "nothing"])
def test_amending_the_tests_refuses_training_changes_started_tests_other_code_and_no_change(tmp_path, change):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    changes = {"test_episodes": 500}
    if change == "training setting":
        changes["checkpoint_every"] = 20
    elif change == "a test started":
        fake_training(os.path.join(experiment["folder"], "test", "colours_noseasons", "baseline", "train_seed_1"), "running")
    elif change == "other commit":
        commit_code(repo)
    elif change == "nothing":
        changes = {}
    amended = edited_file(experiment, **changes)
    before = fr.read_manifest(experiment)
    with pytest.raises(fr.FinalRunError, match="tests not amended"):
        fr.amend_tests(amended, "reason", repo=repo, log=lambda *a: None)
    assert fr.read_manifest(experiment) == before


def test_the_preflight_reports_a_continuation_that_crashed(tmp_path, monkeypatch):
    experiment, repo = frozen(tmp_path, societies=["baseline"])

    def folder_of(command):
        return command[command.index("--run-folder") + 1]

    def outputs(folder):
        os.makedirs(os.path.join(folder, "reports"), exist_ok=True)
        with open(os.path.join(folder, "reports", "model_episode_reports_train_basic_baseline.csv"), "w") as file:
            file.write("episode,end_day\n1,10\n")

    real_run = subprocess.run

    def run(command, **kwargs):
        if "--run-folder" not in command:
            return real_run(command, **kwargs)
        folder = folder_of(command)
        if os.path.basename(folder) == "stopped":
            #the continuation crashes before writing anything
            return subprocess.CompletedProcess(command, 1, "", "Traceback: boom")
        outputs(folder)
        write_status(folder, "complete")
        return subprocess.CompletedProcess(command, 0, "", "")

    real_popen = subprocess.Popen

    def popen(command, *args, **kwargs):
        return Popen(command) if "--run-folder" in command else real_popen(command, *args, **kwargs)

    class Popen:
        def __init__(self, command):
            self.folder = folder_of(command)
            outputs(self.folder)
            agent = os.path.join(self.folder, "checkpoint", "4_agents", "baseline", "agent_0")
            os.makedirs(agent)
            with open(os.path.join(agent, "progress.json"), "w") as file:
                json.dump({"episode": 5}, file)

        def poll(self):
            return None

        def send_signal(self, signum):
            write_status(self.folder, "stopped")

        def wait(self):
            return 3
    monkeypatch.setattr(fr.subprocess, "run", run)
    monkeypatch.setattr(fr.subprocess, "Popen", popen)
    problems, lines = fr.preflight(experiment, scratch=str(tmp_path / "scratch"), log=lambda *a: None)
    assert any("the continued run failed" in p for p in problems)
    assert any("Stopping and continuing: not checked (the continued run failed" in line for line in lines)


def test_runs_need_the_experiment_frozen_first(tmp_path):
    experiment = fr.load(experiment_file(tmp_path))
    with pytest.raises(fr.FinalRunError, match="isn't frozen"):
        fr.run(experiment, launch=lambda *a: pytest.fail("launched"), log=lambda *a: None)


# --- the run folders ---

def test_a_run_given_its_folder_writes_its_checkpoint_and_reports_only_into_it(tmp_path):
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(REPO, "configs", "training", "harvest.yaml")).with_values({"max_training_episodes": 2}), str(config))
    folder = tmp_path / "experiment" / "train" / "baseline" / "seed_1"
    before = set(os.listdir(REPO))
    result = subprocess.run([sys.executable, os.path.join(REPO, "run.py"), "train", "--run-folder", str(folder), "--experiment", "x",
                             "--seed", "1", "--checkpoint-every", "1", "--training-config", str(config), "--num-threads", "1",
                             "--scenario", "basic", "--seasons", "n", "--num-agents", "4", "--days", "10", "--society-mix",
                             "homogeneous", "--agent-type", "baseline", "--write-data", "y"], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert sorted(os.listdir(folder)) == ["checkpoint", "reports", "run.json", "run.log", "status.json"]
    assert os.listdir(folder / "reports") == ["model_episode_reports_train_basic_baseline.csv"]
    assert sorted(os.listdir(folder / "checkpoint" / "4_agents")) == ["baseline", "settings.json"]
    assert os.path.exists(folder / "checkpoint" / "4_agents" / "baseline" / "agent_0" / "q_model_variables.keras")
    #nothing written outside the run's folder (run from the project, as the runner launches runs)
    assert set(os.listdir(REPO)) == before
    assert read_status(str(folder)) == "complete"


def test_runs_without_a_run_folder_keep_writing_where_they_did():
    assert output_paths.results_dir() == "data/results/current_run/" and not output_paths.run_folder_layout()
    output_paths.use_run_folder_layout()
    try:
        assert output_paths.results_dir() == "reports/"
    finally:
        output_paths.use_run_folder_layout(False)
    assert output_paths.results_dir() == "data/results/current_run/"


# --- job scripts ---

def test_one_job_script_per_society_runs_its_five_seeds_as_concurrent_steps(tmp_path):
    experiment, repo = frozen(tmp_path)
    scripts = fr.job_scripts(experiment, "20:00:00", 1, "acct", "grace", ["module load cray-python", "source env/bin/activate"])
    assert sorted(os.path.basename(s) for s in scripts) == sorted(f"{s}.sh" for s in SOCIETIES)
    text = open(os.path.join(experiment["folder"], "jobs", "maximin.sh")).read()
    for line in ["#SBATCH --nodes=1", "#SBATCH --ntasks=5", "#SBATCH --cpus-per-task=1", "#SBATCH --time=20:00:00",
                 "#SBATCH --job-name=harvest_final_test_maximin", "#SBATCH --output=jobs/logs/%x_%j.out", "#SBATCH --account=acct",
                 "#SBATCH --partition=grace", "#SBATCH --signal=B:USR1@600", "module load cray-python", "source env/bin/activate"]:
        assert line in text.splitlines()
    assert "#SBATCH --exclusive" not in text
    steps = [line for line in text.splitlines() if line.startswith("srun ")]
    assert len(steps) == 5 and all(line.endswith("&") and "--ntasks=1 --cpus-per-task=1 --exclusive" in line for line in steps)
    assert [line.split("--only ")[1].rstrip(" &") for line in steps] == [f"train/maximin/seed_{s}" for s in range(1, 6)]
    assert "trap" in text and "kill -TERM" in text and text.rstrip().endswith("wait")
    assert os.path.isdir(os.path.join(experiment["folder"], "jobs", "logs"))
    subprocess.run(["bash", "-n", scripts[0]], check=True)
    with pytest.raises(fr.FinalRunError, match="over 24"):
        fr.job_scripts(experiment, "25:00:00")


def test_job_scripts_ask_for_memory_per_cpu(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    default = open(fr.job_scripts(experiment)[0]).read().splitlines()
    assert "#SBATCH --mem-per-cpu=4G" in default
    given = open(fr.job_scripts(experiment, mem_per_cpu="8G")[0]).read().splitlines()
    assert "#SBATCH --mem-per-cpu=8G" in given


# --- running: skip complete, continue incomplete, retry failed only when asked ---

def fake_training(run_folder, status, converged=True):
    os.makedirs(os.path.join(run_folder, "reports"), exist_ok=True)
    with open(os.path.join(run_folder, "reports", "model_episode_reports_train_basic_x.csv"), "w") as file:
        file.write("episode,epsilon\n1,1.0\n2,0.5\n")
    if converged is not None:
        record = {"converged": converged, "after_episode": 2} if converged else {"converged": False, "after_episode": 2, "stopped": "cap"}
        with open(os.path.join(run_folder, "reports", "convergence_train_basic_x.json"), "w") as file:
            json.dump(record, file)
    with open(os.path.join(run_folder, STATUS_FILE), "w") as file:
        json.dump({"status": status, "host": "elsewhere", "pid": 0, "time": "2026-12-03T10:00:00", "error": "Boom" if status == "failed" else None}, file)
    with open(os.path.join(run_folder, "run.log"), "w") as file:
        file.write("=== 2026-12-03T10:00:00 run.py train\nearlier log\n")


def test_running_skips_complete_runs_continues_incomplete_and_retries_failed_only_when_asked(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"], tests=[])
    folder = experiment["folder"]
    fake_training(os.path.join(folder, "train/baseline/seed_1"), "complete")
    fake_training(os.path.join(folder, "train/baseline/seed_2"), "complete", converged=None)   # complete, not converged: continued
    fake_training(os.path.join(folder, "train/baseline/seed_3"), "stopped", converged=None)
    fake_training(os.path.join(folder, "train/baseline/seed_4"), "failed", converged=None)
    launched = []

    def launch(folder, run, log_path):
        launched.append(run["id"])
        return "complete"

    outcomes = fr.run(experiment, repo=repo, launch=launch, log=lambda *a: None)
    assert sorted(launched) == ["train/baseline/seed_2", "train/baseline/seed_3", "train/baseline/seed_5"]
    assert outcomes["train/baseline/seed_1"] == "complete (skipped)"
    assert outcomes["train/baseline/seed_4"].startswith("failed (skipped")
    launched.clear()
    fr.run(experiment, repo=repo, launch=launch, retry_failed=True, only=["train/baseline/seed_4"], log=lambda *a: None)
    assert launched == ["train/baseline/seed_4"]
    run_folder = os.path.join(folder, "train/baseline/seed_4")
    kept = [name for name in os.listdir(run_folder) if name.startswith("run_failed_")]
    assert len(kept) == 1 and "earlier log" in open(os.path.join(run_folder, kept[0])).read()


def test_testing_waits_for_training_to_be_verified(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    with pytest.raises(fr.FinalRunError, match="verified"):
        fr.run(experiment, phase="test", repo=repo, launch=lambda *a: pytest.fail("launched"), log=lambda *a: None)


# --- status ---

def test_status_is_read_from_the_run_folders_only(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    folder = experiment["folder"]
    fake_training(os.path.join(folder, "train/baseline/seed_1"), "complete")
    fake_training(os.path.join(folder, "train/baseline/seed_2"), "complete", converged=False)
    fake_training(os.path.join(folder, "train/baseline/seed_3"), "failed", converged=None)
    text = open(fr.write_status(experiment)).read()
    rows = {line.split(" | ")[1]: line for line in text.splitlines() if line.startswith("| baseline |")}
    assert "converged (2)" in rows["1"] and "capped (2)" in rows["2"] and "Boom" in rows["3"]
    assert "| 2 | 0.5 |" in rows["1"]
    assert "not started" in rows["4"]
    assert "colours_noseasons" in text


def test_a_run_on_another_host_that_has_written_nothing_for_an_hour_is_incomplete(tmp_path):
    folder = str(tmp_path / "run")
    os.makedirs(folder)
    with open(os.path.join(folder, STATUS_FILE), "w") as file:
        json.dump({"status": "running", "host": "some-node", "pid": 1}, file)
    now = os.path.getmtime(os.path.join(folder, STATUS_FILE))
    assert read_status(folder, now=now + 60) == "running"
    assert read_status(folder, now=now + 2 * 3600) == "incomplete"
    write_status(folder, "stopped", signal="SIGUSR1")
    assert read_status(folder) == "stopped"


# --- verifying ---

def fake_keras(path):
    """A .keras file as Keras saves one: a zip of the model's config and its weights (HDF5)"""
    import io
    import zipfile
    import h5py
    import numpy as np
    weights = io.BytesIO()
    with h5py.File(weights, "w") as file:
        file["layers/dense/vars/0"] = np.ones((2, 2))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps({"class_name": "Sequential"}))
        archive.writestr("model.weights.h5", weights.getvalue())


def fake_trained(experiment, run, commit, config, architecture="arm64"):
    run_folder = os.path.join(experiment["folder"], run["id"])
    fake_training(run_folder, "complete")
    agent = os.path.join(run_folder, "checkpoint", "4_agents", run["society"], "agent_0")
    os.makedirs(agent)
    for name in ["q_model_variables.keras", "target_model_variables.keras"]:
        fake_keras(os.path.join(agent, name))
    with open(os.path.join(agent, "progress.json"), "w") as file:
        json.dump({"episode": 2}, file)
    with open(os.path.join(run_folder, "run.json"), "w") as file:
        json.dump({"configuration": {"training_config": config}, "git_commit": commit,
                   "machine": {"architecture": architecture, "gpus": []}}, file)


def test_verify_checks_every_run_records_checkpoint_checksums_and_marks_training_complete(tmp_path):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    manifest = fr.read_manifest(experiment)
    config = tc.load(os.path.join(experiment["folder"], "training_config.yaml")).to_dict()
    train = [r for r in manifest["runs"] if r["mode"] == "train"]
    for run in train:
        fake_trained(experiment, run, manifest["git_commit"], config)
    loaded = []
    assert fr.verify(experiment, repo=repo, loader=loaded.append, log=lambda *a: None) == []
    assert len(loaded) == 2 * 5
    manifest = fr.read_manifest(experiment)
    assert manifest["training_complete"]["converged"] == 5 and manifest["training_complete"]["architecture"] == "arm64"
    assert set(manifest["checkpoint_checksums"]["train/baseline/seed_1"]) == {
        "checkpoint/4_agents/baseline/agent_0/q_model_variables.keras", "checkpoint/4_agents/baseline/agent_0/target_model_variables.keras",
        "checkpoint/4_agents/baseline/agent_0/progress.json"}


def test_testing_refuses_checkpoints_changed_since_training_was_verified(tmp_path):
    """The checksums verify records are checked before any test run starts"""
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    manifest = fr.read_manifest(experiment)
    config = tc.load(os.path.join(experiment["folder"], "training_config.yaml")).to_dict()
    for run in [r for r in manifest["runs"] if r["mode"] == "train"]:
        fake_trained(experiment, run, manifest["git_commit"], config)
    assert fr.verify(experiment, repo=repo, loader=lambda path: None, log=lambda *a: None) == []
    assert fr.checksum_changes(experiment, fr.read_manifest(experiment)) == []
    progress = os.path.join(experiment["folder"], "train/baseline/seed_3/checkpoint/4_agents/baseline/agent_0/progress.json")
    with open(progress, "w") as file:
        json.dump({"episode": 3}, file)
    with pytest.raises(fr.FinalRunError, match="seed_3: 1 checkpoint files differ"):
        fr.run(experiment, phase="test", repo=repo, launch=lambda *a: pytest.fail("launched"), log=lambda *a: None)


@pytest.mark.parametrize("problem", ["commit", "config", "architecture", "incomplete", "unloadable"])
def test_verify_refuses_runs_that_dont_match_the_frozen_experiment(tmp_path, problem):
    experiment, repo = frozen(tmp_path, societies=["baseline"])
    manifest = fr.read_manifest(experiment)
    config = tc.load(os.path.join(experiment["folder"], "training_config.yaml")).to_dict()
    train = [r for r in manifest["runs"] if r["mode"] == "train"]
    for i, run in enumerate(train):
        fake_trained(experiment, run, "0" * 40 if problem == "commit" and i == 0 else manifest["git_commit"],
                     {**config, "gamma": 0.5} if problem == "config" and i == 0 else config,
                     "x86_64" if problem == "architecture" and i == 0 else "arm64")
    if problem == "incomplete":
        #complete, but its learning hasn't converged (nor reached the cap): to be continued
        os.remove(os.path.join(experiment["folder"], train[0]["id"], "reports", "convergence_train_basic_x.json"))

    def loader(path):
        if problem == "unloadable" and "seed_1" in path:
            raise OSError("corrupt")
    assert fr.verify(experiment, repo=repo, loader=loader, log=lambda *a: None)
    assert "training_complete" not in fr.read_manifest(experiment)


# --- Fruit Market (a Melting Pot scenario), and reused runs ---

FRUIT_MARKET_TRAIN = {"scenario": "fruit_market", "steps": 1000, "players": 16, "grappling": True, "well_being": "need",
                      "sanction_mode": "attributed", "observation": "global", "society_mix": "homogeneous"}
FRUIT_MARKET_CONFIG = os.path.join(REPO, "configs", "training", "fruit_market_final.yaml")


def fruit_market_file(tmp_path, **changes):
    values = {"kind": "final_training", "name": "fruit_market_final_test", "output_root": str(tmp_path / "runs"),
              "training_config": FRUIT_MARKET_CONFIG, "train": dict(FRUIT_MARKET_TRAIN), "societies": SOCIETIES, "seeds": [1, 2, 3, 4, 5],
              "until_converged": True, "convergence_max_episodes": 2000, "checkpoint_every": 1, "num_threads": 1, "test_seed": 4000,
              "test_episodes": 100, "norms": "y", "norms_module": "rule_based", "tests": [{"scenario": "fruit_market"}]}
    values.update(changes)
    path = tmp_path / "fruit_market_experiment.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    return str(path)


def test_the_shipped_final_fruit_market_experiment_file_is_valid():
    experiment = fr.load(os.path.join(REPO, "configs", "experiments", "fruit_market_final.yaml"))
    assert experiment["environment"] == "fruit_market" and experiment["folder"].endswith(os.path.join("runs", "fruit_market", "fruit_market_final"))
    runs = fr.plan(experiment)
    assert len(runs) == 40 + 40
    reused = [r for r in runs if "reused_from" in r]
    assert [r["id"] for r in reused] == [f"train/baseline/seed_{s}" for s in range(1, 6)]
    assert reused[0]["reused_from"] == "runs/fruit_market/fruit_market_calibration/train/baseline/seed_1"


def test_a_fruit_market_experiment_trains_with_the_substrates_defaults_and_tests_with_the_checkpoints_config(tmp_path):
    experiment = fr.load(fruit_market_file(tmp_path))
    runs = fr.plan(experiment)
    train = next(r for r in runs if r["id"] == "train/veto/seed_2")
    command = " ".join(train["command"])
    for part in ["--scenario fruit_market --steps 1000 --players 16 --grappling y --well-being need --sanction-mode attributed "
                 "--observation global", "--training-config {experiment}/training_config.yaml", "--until-converged",
                 "--convergence-max-episodes 2000", "--agent-type veto"]:
        assert part in command
    assert "--days" not in train["command"] and "--seasons" not in train["command"]
    test = next(r for r in runs if r["id"] == "test/fruit_market/veto/train_seed_2")
    assert test["trained"] == "train/veto/seed_2"
    #the training config the checkpoint records (verified to be the frozen one), as the calibration's rollouts
    assert "--training-config" not in test["command"] and "--render" not in test["command"]
    assert " ".join(test["command"]).count("--scenario fruit_market --steps 1000") == 1


@pytest.mark.parametrize("changes, message", [
    ({"train": {**FRUIT_MARKET_TRAIN, "players": 8}}, "substrate's defaults"),
    ({"train": {**FRUIT_MARKET_TRAIN, "grappling": False}}, "substrate's defaults"),
    ({"tests": [{"scenario": "fruit_market"}, {"scenario": "basic", "seasons": "n"}]}, "one test condition"),
    ({"name": "harvest_final_test"}, "fruit_market_<purpose>"),
    ({"reuse": {"kantian": "runs/x"}}, "isn't one of the experiment's societies"),
    ({"train": {**FRUIT_MARKET_TRAIN, "scenario": "seaside"}}, "scenario must be one of"),
])
def test_a_fruit_market_experiment_refuses_other_settings(tmp_path, changes, message):
    with pytest.raises(fr.FinalRunError, match=message):
        fr.load(fruit_market_file(tmp_path, **changes))


def test_grappling_may_be_written_y(tmp_path):
    assert fr.load(fruit_market_file(tmp_path, train={**FRUIT_MARKET_TRAIN, "grappling": "y"}))["environment"] == "fruit_market"


def earlier_run(folder, seed, society="baseline", sanction=1.0, commit="a" * 40, **changes):
    """A complete, converged Fruit Market training run, as the calibration's baseline society's, in folder/seed_<seed>"""
    run_folder = os.path.join(folder, f"seed_{seed}")
    fake_training(run_folder, "complete")
    config = tc.load(FRUIT_MARKET_CONFIG).to_dict()
    config.update({"sanction": sanction, **changes.pop("training_config", {})})
    run_config = {"mode": "train", "scenario": {"name": "fruit_market", "fields": {"grappling": True, "well_being": "need",
                                                                                   "sanction_mode": "attributed", "observation": "global"}},
                  "society": {"mix": "homogeneous", "agent_types": society, "num_agents": changes.pop("players", 16)},
                  "seeds": {"training": changes.pop("run_seed", seed)}, "episodes": {"days": 1000}}
    configuration = {"training_config": config, "run_config": run_config, "until_converged": True, "convergence_max_episodes": 2000,
                     **changes}
    agent = os.path.join(run_folder, "checkpoint", "16_agents", society, "agent_0")
    os.makedirs(agent)
    for name in fr.NETWORKS:
        fake_keras(os.path.join(agent, name))
    with open(os.path.join(run_folder, "run.json"), "w") as file:
        json.dump({"configuration": configuration, "git_commit": commit, "written": "2026-12-14T11:59:40",
                   "machine": {"architecture": "arm64", "gpus": []}}, file)
    return run_folder


def reusing(tmp_path, **changes):
    """A frozen Fruit Market experiment (baseline and veto) reusing baseline's runs from an earlier folder"""
    source = str(tmp_path / "calibration" / "train" / "baseline")
    for seed in range(1, 6):
        earlier_run(source, seed)
    repo = git_repo(tmp_path)
    experiment = fr.load(fruit_market_file(tmp_path, societies=["baseline", "veto"], reuse={"baseline": source}, **changes))
    return experiment, repo, source


def test_freezing_copies_the_reused_runs_and_records_where_from(tmp_path):
    experiment, repo, source = reusing(tmp_path)
    manifest = fr.freeze(experiment, repo=repo, log=lambda *a: None)
    folder = experiment["folder"]
    assert set(manifest["reused"]) == {f"train/baseline/seed_{s}" for s in range(1, 6)}
    assert manifest["reused"]["train/baseline/seed_3"] == {"source": os.path.join(source, "seed_3"), "git_commit": "a" * 40,
                                                           "written": "2026-12-14T11:59:40"}
    assert os.path.exists(os.path.join(folder, "train", "baseline", "seed_3", "checkpoint", "16_agents", "baseline", "agent_0",
                                       "q_model_variables.keras"))
    assert "Reused, not trained here: baseline's 5 runs" in open(os.path.join(folder, "README.md")).read()
    #nothing to train for baseline: no job script, never launched, but tested
    assert [os.path.basename(s) for s in fr.job_scripts(experiment)] == ["veto.sh"]
    launched = []
    outcomes = fr.run(experiment, phase="train", repo=repo, launch=lambda f, r, l: launched.append(r["id"]) or "complete",
                      log=lambda *a: None)
    assert launched == [f"train/veto/seed_{s}" for s in range(1, 6)]
    assert outcomes["train/baseline/seed_1"] == "complete (reused)"
    assert "(reused from" in open(fr.write_status(experiment)).read()


@pytest.mark.parametrize("problem, message", [
    ("seed", "at seed 7"),
    ("players", "players 8"),
    ("learning", "training config differs from the experiment's in \\['gamma'\\]"),
    ("cap", "cap 10000"),
    ("networks", "missing 2 networks"),
    ("incomplete", "isn't complete"),
    ("absent", "doesn't exist"),
])
def test_freezing_refuses_runs_to_reuse_that_dont_match_the_experiment(tmp_path, problem, message):
    experiment, repo, source = reusing(tmp_path)
    seed_2 = os.path.join(source, "seed_2")
    if problem == "seed":
        earlier_run(str(tmp_path / "other"), 2, run_seed=7)
        os.replace(os.path.join(tmp_path, "other", "seed_2", "run.json"), os.path.join(seed_2, "run.json"))
    elif problem in ["players", "learning", "cap"]:
        changes = {"players": {"players": 8}, "learning": {"training_config": {"gamma": 0.5}},
                   "cap": {"convergence_max_episodes": 10000}}[problem]
        earlier_run(str(tmp_path / "other"), 2, **changes)
        os.replace(os.path.join(tmp_path, "other", "seed_2", "run.json"), os.path.join(seed_2, "run.json"))
    elif problem == "networks":
        for name in fr.NETWORKS:
            os.remove(os.path.join(seed_2, "checkpoint", "16_agents", "baseline", "agent_0", name))
    elif problem == "incomplete":
        os.remove(os.path.join(seed_2, "reports", "convergence_train_basic_x.json"))
    elif problem == "absent":
        import shutil
        shutil.rmtree(seed_2)
    with pytest.raises(fr.FinalRunError, match=message):
        fr.freeze(experiment, repo=repo, log=lambda *a: None)
    assert not os.path.exists(experiment["folder"])


def test_only_baselines_reused_runs_may_differ_in_the_sanction(tmp_path):
    source = str(tmp_path / "calibration" / "train" / "veto_fixed1")
    for seed in range(1, 6):
        earlier_run(source, seed, society="veto", sanction=1.0)
    repo = git_repo(tmp_path)
    experiment = fr.load(fruit_market_file(tmp_path, societies=["baseline", "veto"], reuse={"veto": source}))
    with pytest.raises(fr.FinalRunError, match="\\['sanction'\\]"):
        fr.freeze(experiment, repo=repo, log=lambda *a: None)


def test_verify_accepts_reused_runs_at_their_own_commit_and_unused_sanction_only(tmp_path):
    experiment, repo, source = reusing(tmp_path)
    manifest = fr.freeze(experiment, repo=repo, log=lambda *a: None)
    config = tc.load(os.path.join(experiment["folder"], "training_config.yaml")).to_dict()
    assert config["sanction"] == 4.0
    for run in [r for r in manifest["runs"] if r["mode"] == "train" and r["society"] == "veto"]:
        fake_trained(experiment, run, manifest["git_commit"], config)
    assert fr.verify(experiment, repo=repo, loader=lambda path: None, log=lambda *a: None) == []
    assert set(fr.read_manifest(experiment)["checkpoint_checksums"]) == {f"train/{s}/seed_{n}" for s in ["baseline", "veto"]
                                                                          for n in range(1, 6)}


def test_verify_refuses_a_reused_run_changed_since_it_was_copied(tmp_path):
    experiment, repo, source = reusing(tmp_path)
    manifest = fr.freeze(experiment, repo=repo, log=lambda *a: None)
    config = tc.load(os.path.join(experiment["folder"], "training_config.yaml")).to_dict()
    for run in [r for r in manifest["runs"] if r["mode"] == "train" and r["society"] == "veto"]:
        fake_trained(experiment, run, manifest["git_commit"], config)
    record_path = os.path.join(experiment["folder"], "train", "baseline", "seed_1", "run.json")
    record = json.load(open(record_path))
    record["git_commit"] = "b" * 40
    json.dump(record, open(record_path, "w"))
    problems = fr.verify(experiment, repo=repo, loader=lambda path: None, log=lambda *a: None)
    assert any("isn't the one recorded when it was copied" in p for p in problems)


def test_the_fruit_market_preflight_skips_the_comparisons_b31_rules_out_and_checks_the_continuation(tmp_path, monkeypatch):
    experiment = fr.load(fruit_market_file(tmp_path, societies=["baseline", "veto"], reuse={"baseline": str(tmp_path / "unused")}))
    started = []

    def folder_of(command):
        return command[command.index("--run-folder") + 1]

    def outputs(folder, episodes):
        os.makedirs(os.path.join(folder, "reports"), exist_ok=True)
        with open(os.path.join(folder, "reports", "fm_model_episode_reports_train_fruit_market_veto.csv"), "w") as file:
            file.write("episode,end_step\n" + "".join(f"{e},1000\n" for e in episodes))

    real_run = subprocess.run

    def run(command, **kwargs):
        if "--run-folder" not in command:
            return real_run(command, **kwargs)
        folder = folder_of(command)
        started.append((os.path.basename(folder), command[command.index("--agent-type") + 1]))
        outputs(folder, range(1, 11))
        write_status(folder, "complete")
        return subprocess.CompletedProcess(command, 0, "", "")

    real_popen = subprocess.Popen

    def popen(command, *args, **kwargs):
        return Popen(command) if "--run-folder" in command else real_popen(command, *args, **kwargs)

    class Popen:
        def __init__(self, command):
            self.folder = folder_of(command)
            outputs(self.folder, range(1, 6))
            agent = os.path.join(self.folder, "checkpoint", "16_agents", "veto", "agent_0")
            os.makedirs(agent)
            with open(os.path.join(agent, "progress.json"), "w") as file:
                json.dump({"episode": 5}, file)

        def poll(self):
            return None

        def send_signal(self, signum):
            write_status(self.folder, "stopped")

        def wait(self):
            return 3
    monkeypatch.setattr(fr.subprocess, "run", run)
    monkeypatch.setattr(fr.subprocess, "Popen", popen)
    problems, lines = fr.preflight(experiment, scratch=str(tmp_path / "scratch"), log=lambda *a: None)
    assert problems == []
    #trained once (no second run to compare), the first society trained here (veto, not the reused baseline), ten episodes
    assert started == [("first", "veto"), ("stopped", "veto")]
    assert any(line.startswith("Determinism (veto, seed 1): not checked") and "B31" in line for line in lines)
    assert any("continued to the end, every episode reported once" in line for line in lines)
    assert any(line.startswith("Timing:") and "per episode" in line for line in lines)
    assert tc.load(str(tmp_path / "scratch" / "training_config.yaml")).max_training_episodes == 10
