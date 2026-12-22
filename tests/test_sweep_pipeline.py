"""The learning-parameter sweep's pipeline (src/sweep/engine/pipeline.py), with run.py stood in for by a fake process"""
import json
import os
import subprocess

import pandas as pd
import pytest
import yaml

from src import training_config as tc
from src.run_record import write_status
from src.sweep.engine import SweepError, exploration, pipeline, spec as sweep_spec
from src.sweep.engine.states import SHORT_OF_BUDGET
from tests.test_sweep_engine import fake_validation

#a configuration with a learning rate above this "collapses" (too many deaths): stopped early at its check
COLLAPSING_RATE = 2.0e-3


def option(command, name):
    return command[command.index(name) + 1]


class FakeRun:
    """run.py stood in for: a training run writes its report and convergence record, a validation its reports; days lived (M5) rise with
    the learning rate, so the configurations rank by it. A collapsing run keeps running until it is stopped"""
    launched = []

    def __init__(self, command, cwd=None, stdin=None, stdout=None, stderr=None, env=None):
        FakeRun.launched.append(command)
        self.mode, self.folder = command[2], option(command, "--run-folder")
        config = tc.load(option(command, "--training-config"))
        self.rate = config.learning_rate
        self.returncode = None
        self.terminated = False
        if self.mode == "train":
            episodes = exploration.exploration_episodes(config) + 700
            collapsing = self.rate > COLLAPSING_RATE
            reports = os.path.join(self.folder, "reports")
            os.makedirs(reports, exist_ok=True)
            pd.DataFrame({"episode": range(1, episodes + 1), "mean_reward": -2.0, "mean_loss": 0.1,
                          "deceased": 3.0 if collapsing else 1.0}).to_csv(
                os.path.join(reports, "model_episode_reports_train_basic_baseline.csv"), index=False)
            if not collapsing:
                with open(os.path.join(reports, "convergence_train_basic_baseline.json"), "w") as file:
                    json.dump({"converged": True, "after_episode": episodes}, file)
                write_status(self.folder, "complete")
                self.returncode = 0
            else:
                write_status(self.folder, "running")
        else:
            fake_validation(self.folder, days=min(199, 100 + int(self.rate * 3e4)), episodes=3)
            self.returncode = 0

    def poll(self):
        return -15 if self.terminated else self.returncode

    def wait(self):
        return self.poll()

    def terminate(self):
        self.terminated = True

    def send_signal(self, signum):
        self.terminate()


def git_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "code.py").write_text("x = 1\n")
    for command in (["init", "-q"], ["add", "."], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "code"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True, capture_output=True)
    return str(repo)


def sweep_file(tmp_path, **changes):
    values = {"environment": "harvest", "name": "test", "output_root": str(tmp_path / "sweeps"),
              "search": {"method": "latin_hypercube", "configurations": 4, "sampling_seed": 3}, "seeds": [201, 202],
              "validation_base_seed": 3000}
    values.update(changes)
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(values))
    return str(path)


def run(spec, repo, **options):
    return pipeline.run(spec, poll_seconds=0, popen=FakeRun, repo=repo, plots=False, log=lambda *a: None, **options)


@pytest.fixture(autouse=True)
def fresh():
    FakeRun.launched = []


# --- the sweep file ---

@pytest.mark.parametrize("changes, message", [
    ({"rewards": {"eat": 2}}, "can't set"),
    ({"sanction": 0.5}, "can't set"),
    ({"num_agents": 6}, "can't set"),
    ({"societies": ["utilitarian"]}, "can't set"),
    ({"seeds": [1, 2, 3]}, "kept for the final experiments"),
    ({"seeds": [101, 201]}, "kept for the final experiments"),
    ({"validation_base_seed": 4000}, "another test's"),
    ({"validation_base_seed": 1000}, "another test's"),
    ({"environment": "clean_up"}, "environment must be one of"),
    ({"parameters": {"gamma": [0.9]}}, "unknown settings"),
])
def test_a_sweep_file_refuses_rewards_the_sanction_scenario_parameters_other_societies_and_kept_seeds(tmp_path, changes, message):
    with pytest.raises(SweepError, match=message):
        sweep_spec.load(sweep_file(tmp_path, **changes))


def test_a_configurations_values_are_learning_parameters_only():
    sweep_spec.check_values({"learning_rate": 1e-3, "exploration_episodes": 1000}, "c01")
    for values in ({"sanction": 1.0}, {"rewards": {}}, {"num_agents": 4}, {"epsilon_decay": 0.002}, {"max_training_episodes": 10}):
        with pytest.raises(SweepError):
            sweep_spec.check_values(values, "c01")


# --- the pipeline, end to end ---

def test_the_pipeline_runs_a1_then_a2_from_its_winner_then_writes_the_learning_parameters(tmp_path):
    repo = git_repo(tmp_path)
    spec = sweep_spec.load(sweep_file(tmp_path))
    state = run(spec, repo)
    folder = spec["folder"]
    assert state["steps"]["A1"]["finished"] and state["steps"]["A2"]["finished"]
    a1 = json.load(open(os.path.join(folder, "A1", "configurations.json")))
    assert [c["id"] for c in a1] == ["c00", "c01", "c02", "c03"] and a1[0]["values"] == {}
    ranking = pd.read_csv(os.path.join(folder, "A1", "ranking.csv"))
    #the best is the configuration with the highest learning rate that didn't collapse; a collapsing one ranks last, stopped early
    rates = {c["id"]: pipeline.describe(spec["environment"], c["values"])["learning_rate"] for c in a1}
    fine = {cid: rate for cid, rate in rates.items() if rate <= COLLAPSING_RATE}
    assert state["steps"]["A1"]["winner"] == max(fine, key=fine.get)
    for cid in set(rates) - set(fine):
        assert "stopped early" in ranking.set_index("label").at[cid, "excluded"]
    #A2: around A1's winner, with A1's c00 and winner carried in (their runs reused, not rerun)
    a2 = json.load(open(os.path.join(folder, "A2", "configurations.json")))
    winner_values = next(c["values"] for c in a1 if c["id"] == state["steps"]["A1"]["winner"])
    assert [c.get("label") for c in a2[:2] if c.get("label")][0] == "A1:c00"
    changed = [{k: v for k, v in c["values"].items() if winner_values.get(k) != v} for c in a2 if not c.get("label")]
    assert {name for change in changed for name in change} == {"learning_rate", "gamma", "hidden_units", "batch_size"}
    assert not os.path.exists(os.path.join(folder, "A2", "config_A1_c00"))
    a2_ranking = pd.read_csv(os.path.join(folder, "A2", "ranking.csv"))
    assert "A1:c00" in set(a2_ranking["label"])
    #write-final: the learning parameters only, marked final, which compose with the environment's rewards and sanction to the winner's config
    out = pipeline.write_final(spec, out=str(tmp_path / "harvest_learning.yaml"), repo=repo)
    assert tc.final_problem(out) is None
    written = yaml.safe_load(open(out))
    assert set(written) == set(tc.LEARNING_PARAMETERS)
    label, values = pipeline.chosen_values(spec)
    composed = tc.load(str(tmp_path / "composed.yaml")) if (tmp_path / "composed.yaml").write_text(yaml.safe_dump({"compose": {
        "learning": out, "rewards": spec["environment"].rewards_config, "sanction": spec["environment"].sanction_config}})) else None
    assert composed == pipeline.training_config(spec["environment"], values)
    with pytest.raises(SweepError, match="exists"):
        pipeline.write_final(spec, out=out, repo=repo)
    assert json.load(open(os.path.join(folder, "pipeline_state.json")))["final"]["label"] == label


def test_a_configuration_carried_into_a2_can_be_chosen_by_its_label_in_a2s_ranking(tmp_path):
    repo = git_repo(tmp_path)
    spec = sweep_spec.load(sweep_file(tmp_path))
    run(spec, repo)
    a1 = {c["id"]: c["values"] for c in json.load(open(os.path.join(spec["folder"], "A1", "configurations.json")))}
    assert pipeline.chosen_values(spec, "A2:A1:c00") == ("A1:c00", a1["c00"])
    assert pipeline.chosen_values(spec, "A1:c00")[1] == a1["c00"]
    for label in ["A3:c01", "A2:A1:c99", "A2:c99"]:
        with pytest.raises(SweepError, match="no such"):
            pipeline.chosen_values(spec, label)


def test_running_again_launches_nothing_that_is_done(tmp_path):
    repo = git_repo(tmp_path)
    spec = sweep_spec.load(sweep_file(tmp_path))
    run(spec, repo)
    launched = len(FakeRun.launched)
    run(spec, repo)
    assert len(FakeRun.launched) == launched


def test_a_run_stopped_early_has_nothing_left_to_do_and_the_dry_run_agrees(tmp_path):
    repo = git_repo(tmp_path)
    spec = sweep_spec.load(sweep_file(tmp_path))
    run(spec, repo)
    runs = pipeline.runs_of(spec, "A1", pipeline.step_configurations(spec, "A1", pipeline.read_state(spec)))
    #one run stopped early, so never validated
    write_status(runs[0].train_folder, pipeline.STOPPED_EARLY, reason="test")
    os.remove(os.path.join(runs[0].validate_folder, "status.json"))
    assert not any(pipeline.pending(r) for r in runs)
    out = []
    from src.sweep.engine import cli
    assert cli.main(cli_args(sweep_file=spec["path"], dry_run=True), log=out.append) == 0
    assert "A1: 0 runs to do" in out


def test_a_plugins_ranges_and_episode_table_are_checked(tmp_path, monkeypatch):
    from src.sweep.engine import metrics
    spec = sweep_spec.load(sweep_file(tmp_path))
    monkeypatch.setattr(spec["environment"], "ranges", {"sanction": [0.5, 1.0]})
    with pytest.raises(SweepError, match="can't set"):
        pipeline.a1_configurations(spec)
    with pytest.raises(SweepError, match="doesn't give"):
        metrics.check_episode_table(pd.DataFrame({"episode": [1], "M4_total": [3.0]}), ["M4_total", "M5_robustness"])


def test_commands_name_paths_relative_to_the_sweep_folder(tmp_path):
    spec = sweep_spec.load(sweep_file(tmp_path))
    r = pipeline.Run(spec, "A1", "c02", {}, 201)
    train, validate = r.train_command(), r.validate_command()
    assert train[:2] == ["{python}", "{repo}/run.py"] and option(train, "--run-folder") == "{sweep}/A1/config_c02/seed_201/train"
    assert option(train, "--training-config") == "{sweep}/A1/config_c02/training_config.yaml" and "--until-converged" in train
    assert option(validate, "--checkpoint") == "{sweep}/A1/config_c02/seed_201/train"
    assert option(validate, "--test-seed") == "3000" and option(validate, "--test-episodes") == "500"
    assert option(train, "--agent-type") == "baseline" and option(validate, "--agent-type") == "baseline"


# --- a new environment needs only its plug-in ---

class DummyRun:
    """A stand-in for a toy environment's runs: training writes a report, validation one row per episode with a score that rises with
    the learning rate"""
    def __init__(self, command, cwd=None, stdin=None, stdout=None, stderr=None, env=None):
        folder = option(command, "--run-folder")
        rate = tc.load(option(command, "--training-config")).learning_rate
        reports = os.path.join(folder, "reports")
        os.makedirs(reports, exist_ok=True)
        if command[2] == "train":
            pd.DataFrame({"episode": range(1, 41), "mean_reward": 1.0, "mean_loss": 0.1}).to_csv(
                os.path.join(reports, "model_episode_reports_train_toy.csv"), index=False)
            if "--until-converged" in command:
                with open(os.path.join(reports, "convergence_train_toy.json"), "w") as file:
                    json.dump({"converged": True, "after_episode": 40}, file)
        else:
            pd.DataFrame({"episode": range(1, 6), "score": 1000 * rate}).to_csv(os.path.join(reports, "toy_validation.csv"), index=False)
        write_status(folder, "complete")
        self.returncode = 0

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode


def toy_sweep(tmp_path, monkeypatch, confirmation=None):
    """A sweep of a toy environment (budgeted, 40 episodes; with confirmation, an A3) added through its plugin alone: (its spec, the
    repository)"""
    from src.sweep import environments
    from src.sweep.environments.base import Environment
    learning, _, _ = tc.split(tc.load(os.path.join(tc.CONFIG_DIR, "fruit_market.yaml")))
    (tmp_path / "toy_learning.yaml").write_text(yaml.safe_dump(learning))
    (tmp_path / "toy_sanction.yaml").write_text("sanction: 1.0\n")

    class Toy(Environment):
        name, flag = "toy", "--toy"
        learning_config, sanction_config = str(tmp_path / "toy_learning.yaml"), str(tmp_path / "toy_sanction.yaml")
        ranges = {"learning_rate": {"log_uniform": [1e-4, 1e-3]}, "gamma": [0.9, 0.95], "exploration_episodes": [10, 20]}
        fine = {"batch_size": [32, 64]}
        budget = {"episodes": 40}
        validation_episodes = 5
        primary_metrics = ["score"]

        def train_flags(self):
            return ["--scenario", "toy"]

        def validate_flags(self):
            return ["--scenario", "toy"]

        def episode_table(self, validate_folder):
            return pd.read_csv(os.path.join(validate_folder, "reports", "toy_validation.csv"))

        def measures(self, validate_folder):
            return {"max_action_share": 0.5}

    Toy.confirmation = confirmation
    monkeypatch.setitem(environments.ENVIRONMENTS, "toy", Toy())
    repo = git_repo(tmp_path)
    return sweep_spec.load(sweep_file(tmp_path, environment="toy")), repo


def test_a_new_environment_needs_only_its_plugin(tmp_path, monkeypatch):
    spec, repo = toy_sweep(tmp_path, monkeypatch)
    state = pipeline.run(spec, poll_seconds=0, popen=DummyRun, repo=repo, plots=False, log=lambda *a: None)
    assert state["steps"]["A1"]["finished"] and state["steps"]["A2"]["finished"]
    out = pipeline.write_final(spec, out=str(tmp_path / "toy_learning_chosen.yaml"), repo=repo)
    label, values = pipeline.chosen_values(spec)
    #the highest learning rate wins (the toy's score rises with it), through the engine's selection alone
    a2 = pd.read_csv(os.path.join(spec["folder"], "A2", "ranking.csv"))
    assert a2.iloc[0]["learning_rate"] == a2["learning_rate"].max()
    assert yaml.safe_load(open(out))["learning_rate"] == pytest.approx(pipeline.describe(spec["environment"], values)["learning_rate"])


def test_only_an_environment_with_a_confirmation_has_a3():
    from src.sweep.environments import ENVIRONMENTS
    assert pipeline.environment_steps(ENVIRONMENTS["harvest"]) == ["A1", "A2"]
    assert pipeline.environment_steps(ENVIRONMENTS["fruit_market"]) == ["A1", "A2", "A3"]


def test_a3_trains_a2s_winner_and_runner_up_again_until_converged_and_its_winner_is_chosen(tmp_path, monkeypatch):
    spec, repo = toy_sweep(tmp_path, monkeypatch, confirmation={"configurations": 2, "budget": {"until_converged": True, "cap": 100}})
    state = pipeline.run(spec, poll_seconds=0, popen=DummyRun, repo=repo, plots=False, log=lambda *a: None)
    assert all(state["steps"][step]["finished"] for step in ["A1", "A2", "A3"])
    #A3's configurations are A2's two best, by A2's ranking, trained again in A3's own folders
    a2 = pd.read_csv(os.path.join(spec["folder"], "A2", "ranking.csv"))
    best = list(a2[a2["rank"].notna()].sort_values("rank")["label"])[:2]
    with open(os.path.join(spec["folder"], "A3", "configurations.json")) as file:
        records = json.load(file)
    assert [r["id"] for r in records] == ["c01", "c02"] and [r["from"] for r in records] == [f"A2:{label}" for label in best]
    #until converged, capped: no episode budget in their training configs, and run.py told to train until converged
    a3 = pipeline.step_configurations(spec, "A3", pipeline.read_state(spec))
    for run in pipeline.runs_of(spec, "A3", a3):
        assert run.folder.startswith(os.path.join(spec["folder"], "A3"))
        assert tc.load(run.config_path()).max_training_episodes is None
        command = run.train_command()
        assert "--until-converged" in command and option(command, "--convergence-max-episodes") == "100"
    #A1's and A2's runs had the plug-in's budget
    assert tc.load(os.path.join(spec["folder"], "A1", "config_c00", "training_config.yaml")).max_training_episodes == 40
    #the chosen configuration is A3's winner, and its summary says where each came from
    label, _ = pipeline.chosen_values(spec)
    assert label.startswith("A3:")
    with open(os.path.join(spec["folder"], "A3", "summary.md")) as file:
        assert f"c01 = A2:{best[0]}" in file.read()


class ShortRun(DummyRun):
    """A toy training run stopped at its exploration floor, at episode 20 of its 40-episode budget, as budgeted runs did until 9 Dec 2026"""
    def __init__(self, command, **kwargs):
        super().__init__(command, **kwargs)
        if command[2] == "train":
            report = os.path.join(option(command, "--run-folder"), "reports", "model_episode_reports_train_toy.csv")
            pd.read_csv(report).head(20).to_csv(report, index=False)


def test_a_budgeted_run_short_of_its_budget_trains_on_to_it_and_is_validated_again(tmp_path, monkeypatch):
    spec, repo = toy_sweep(tmp_path, monkeypatch)
    quiet = {"poll_seconds": 0, "repo": repo, "plots": False, "log": lambda *a: None}
    pipeline.run(spec, steps=["A1"], popen=ShortRun, **quiet)
    configurations = pipeline.step_configurations(spec, "A1", pipeline.read_state(spec))
    runs = pipeline.runs_of(spec, "A1", configurations)
    assert {pipeline.train_state(r) for r in runs} == {SHORT_OF_BUDGET}
    #validated, as such runs were: a validation of training short of its budget doesn't count, so A1 isn't finished
    for r in runs:
        DummyRun(pipeline.expand(r.validate_command(), spec))
    results = pipeline.collect(spec, "A1", configurations)
    assert not results["validated"].any() and not pipeline.finished(results)
    #run again, each trains on to its budget and is validated again, its earlier validation set aside
    state = pipeline.run(spec, steps=["A1"], popen=DummyRun, **quiet)
    assert state["steps"]["A1"]["finished"]
    assert all(pipeline.train_state(r) == pipeline.DONE and pipeline.validation_state(r) == pipeline.DONE for r in runs)
    assert all(os.path.isdir(r.validate_folder + "_short_of_budget") for r in runs)


# --- the command line (python run.py sweep) ---

def cli_args(**given):
    from argparse import Namespace
    values = {"harvest": True, "fruit_market": False, "sweep_file": None, "step": None, "workers": None, "dry_run": False, "status": False,
              "summarise": False, "list": False, "write_final": False, "config": None, "force": False, "smoke": False,
              "measure_random": False, "run": None, "allow_dirty": False, "allow_changed": False, "time": "24:00:00", "account": None,
              "partition": None, "setup": None}
    values.update(given)
    return Namespace(**values)


def test_the_command_line_says_what_would_run_without_starting_or_freezing_anything(tmp_path):
    from src.sweep.engine import cli
    path = sweep_file(tmp_path)
    lines = []
    assert cli.main(cli_args(sweep_file=path, dry_run=True), log=lines.append) == 0
    assert lines[0] == "A1: 8 runs to do" and not os.path.exists(os.path.join(sweep_spec.load(path)["folder"], "manifest.json"))
    assert cli.main(cli_args(sweep_file=path, harvest=False), log=lines.append) == 1


def test_the_command_line_writes_one_job_script_per_configuration_with_its_seeds_as_steps(tmp_path):
    from src.sweep.engine import cli
    path = sweep_file(tmp_path)
    lines = []
    cli.main(cli_args(sweep_file=path, list=True, account="acct"), log=lines.append, repo=git_repo(tmp_path))
    jobs = os.path.join(sweep_spec.load(path)["folder"], "jobs")
    scripts = sorted(os.listdir(jobs))
    assert scripts == ["A1_config_c00.sh", "A1_config_c01.sh", "A1_config_c02.sh", "A1_config_c03.sh", "logs"]
    text = open(os.path.join(jobs, "A1_config_c01.sh")).read()
    steps = [line for line in text.splitlines() if line.startswith("srun ")]
    assert len(steps) == 2 and all("--run A1/config_c01/seed_" in line and line.endswith("&") for line in steps)
    assert "#SBATCH --account=acct" in text and "#SBATCH --exclusive" not in text
    subprocess.run(["bash", "-n", os.path.join(jobs, "A1_config_c01.sh")], check=True)
    assert sum(line.startswith("# A1 ") for line in lines) == 4


def test_a_validation_already_running_isnt_launched_again(tmp_path):
    import types
    from src.sweep.engine import runs

    def popen(*args, **kwargs):
        raise AssertionError("launched a validation that is running")
    environment = types.SimpleNamespace(name="harvest", validation_episodes=10, validate_flags=lambda: [], report_prefix="")
    spec = {"folder": str(tmp_path), "environment": environment, "name": "x", "validation_base_seed": 3000}
    run = runs.Run(spec, "A1", "c00", {}, 201)
    os.makedirs(run.validate_folder)
    write_status(run.validate_folder, "running")
    assert runs.validate(run, log=lambda message: None, popen=popen) == "running"


def test_the_job_scripts_ask_for_memory_per_cpu_and_refuse_over_24_hours(tmp_path):
    from src.sweep.engine import cli
    path, repo = sweep_file(tmp_path), git_repo(tmp_path)
    cli.main(cli_args(sweep_file=path, list=True, time="12:00:00", mem_per_cpu="8G"), log=lambda *a: None, repo=repo)
    text = open(os.path.join(sweep_spec.load(path)["folder"], "jobs", "A1_config_c01.sh")).read().splitlines()
    assert "#SBATCH --mem-per-cpu=8G" in text and "#SBATCH --time=12:00:00" in text
    assert cli.main(cli_args(sweep_file=path, list=True, time="25:00:00"), log=lambda *a: None, repo=repo) == 1


def test_the_job_script_route_freezes_the_sweep_writes_its_configs_and_lists_a2_once_a1_is_summarised(tmp_path):
    from src.sweep.engine import cli
    path, repo = sweep_file(tmp_path), git_repo(tmp_path)
    spec = sweep_spec.load(path)
    assert cli.main(cli_args(sweep_file=path, list=True), log=lambda *a: None, repo=repo) == 0
    assert os.path.exists(os.path.join(spec["folder"], "manifest.json"))
    #every command's training config is there before any job starts
    for c in pipeline.step_configurations(spec, "A1", pipeline.read_state(spec)):
        for r in pipeline.runs_of(spec, "A1", [c]):
            assert os.path.exists(r.config_path())
    #the jobs' runs (as --run runs them), then --summarise records A1's winner, so --list can write A2's scripts
    pipeline.run_runs(spec, "A1", pipeline.runs_of(spec, "A1", pipeline.step_configurations(spec, "A1", pipeline.read_state(spec))),
                      log=lambda *a: None, poll_seconds=0, popen=FakeRun)
    assert cli.main(cli_args(sweep_file=path, summarise=True), log=lambda *a: None, repo=repo) == 0
    assert pipeline.read_state(spec)["steps"]["A1"]["winner"]
    assert cli.main(cli_args(sweep_file=path, list=True), log=lambda *a: None, repo=repo) == 0
    assert any(name.startswith("A2_config_") for name in os.listdir(os.path.join(spec["folder"], "jobs")))
    #a changed sweep file stops the job-script route as it stops the pipeline
    with open(path, "a") as file:
        file.write("# edited\n")
    assert cli.main(cli_args(sweep_file=path, list=True), log=lambda *a: None, repo=repo) == 1
    assert cli.main(cli_args(sweep_file=path, run="A1/config_c00/seed_201"), log=lambda *a: None, repo=repo) == 1


def test_the_command_line_status_reads_the_run_folders(tmp_path):
    from src.sweep.engine import cli
    repo = git_repo(tmp_path)
    path = sweep_file(tmp_path)
    run(sweep_spec.load(path), repo, steps=["A1"])
    lines = []
    cli.main(cli_args(sweep_file=path, status=True), log=lines.append)
    assert lines[0] == "A1:" and any("c00/seed_201: training done" in line and "validation done" in line for line in lines)
    assert any("training stopped_early" in line for line in lines) or all("training done" in line for line in lines[1:9])


# --- step S, the screen (docs/learning_sweep.md §16) ---

#S's ethics validations by candidate: (days lived, berries carried) in each cell, default (150, 2). good lives longer everywhere; broken's
#egalitarian societies at f = 2 collapse (both seeds); weak's veto at f = 1 lives a little shorter and carries nothing, so it scores low
#without failing
SCREEN_DAYS = {"ref": {}, "good": {"*": (160, 2)}, "broken": {"egalitarian_f2": (60, 2)}, "weak": {"veto_f1": (125, 0)}}


class ScreenRun(FakeRun):
    """run.py stood in for in step S: training as FakeRun's; a baseline validation lives as FakeRun's do, by the learning rate, with one
    death an episode; an ethics society's as SCREEN_DAYS says"""
    def __init__(self, command, **kwargs):
        if command[2] == "train":
            super().__init__(command, **kwargs)
            return
        FakeRun.launched.append(command)
        self.folder, self.terminated, self.returncode = option(command, "--run-folder"), False, 0
        rate = tc.load(option(command, "--training-config")).learning_rate
        society = option(command, "--agent-type")
        if society == "baseline":
            fake_validation(self.folder, days=min(199, 100 + int(rate * 3e4)), episodes=3, deceased=1)
            return
        parts = self.folder.split(os.sep)
        candidate, cell = parts[parts.index("S") + 1].removeprefix("config_"), parts[parts.index("S") + 2]
        cells = SCREEN_DAYS[candidate]
        days, carried = cells.get(cell, cells.get("*", (150, 2)))
        fake_validation(self.folder, days=days, carried=carried, episodes=3, deceased=1)


def screen_file(tmp_path, final, **changes):
    screen = {"societies": ["egalitarian", "veto"], "sanctions": [1, 2], "reference": "ref", "final": final,
              "candidates": {"ref": {"from": "A1:c00"}, "good": {"from": "A1:c00", "learning_rate": 2e-4},
                             "broken": {"from": "A1:c00", "learning_rate": 3e-4}, "weak": {"from": "A1:c00", "learning_rate": 4e-4}}}
    screen.update(changes)
    return sweep_file(tmp_path, screen=screen)


def test_step_s_screens_the_candidates_on_every_society_at_every_f_and_chooses_a_balanced_one(tmp_path):
    repo = git_repo(tmp_path)
    final = str(tmp_path / "harvest_isambard_S.yaml")
    spec = sweep_spec.load(screen_file(tmp_path, final))
    assert pipeline.sweep_steps(spec) == ["A1", "A2", "S"]
    state = pipeline.run(spec, poll_seconds=0, popen=ScreenRun, repo=repo, plots=False, log=lambda *a: None)
    folder = os.path.join(spec["folder"], "S")
    assert state["steps"]["S"]["finished"] and state["steps"]["S"]["winner_label"] == "good"
    #runs: each ethics society at each f; a candidate the same as an earlier configuration reuses its baseline runs, the others train their own
    assert os.path.isdir(os.path.join(folder, "config_good", "egalitarian_f2", "seed_201", "train"))
    assert os.path.isdir(os.path.join(folder, "config_good", "baseline", "seed_202", "validate"))
    assert not os.path.exists(os.path.join(folder, "config_ref", "baseline"))
    config = tc.load(os.path.join(folder, "config_good", "training_config_f2.yaml"))
    assert config.sanction == 2.0 and config.learning_rate == 2e-4
    trained = [c for c in FakeRun.launched if c[2] == "train" and "/S/config_good/veto_f1/" in option(c, "--run-folder")]
    assert len(trained) == 2 and all(option(c, "--agent-type") == "veto" for c in trained)
    assert all(option(c, "--training-config").endswith("config_good/training_config_f1.yaml") for c in trained)
    #the late collapses fail; hoarding (the berries carried at death) doesn't; balance excludes broken and weak, whatever their mean score
    results = pd.read_csv(os.path.join(folder, "sweep_results.csv"))
    failed = results[results["failure"].fillna("") != ""]
    assert set(zip(failed["label"], failed["cell"])) == {("broken", "egalitarian_f2")}
    assert failed["failure"].str.contains("collapsed late").all()
    ranking = pd.read_csv(os.path.join(folder, "ranking.csv")).set_index("label")
    assert "egalitarian_f2 lost 2 seeds" in ranking.at["broken", "excluded"]
    assert "veto_f1 scored 0.833" in ranking.at["weak", "excluded"] and ranking.at["weak", "worst"] == "veto_f1"
    assert ranking.at["good", "rank"] == 1 and ranking.at["ref", "rank"] == 2
    assert ranking.at["good", "score"] == pytest.approx((1 + 160 / 150) / 2)
    cells = pd.read_csv(os.path.join(folder, "cells.csv"))
    assert len(cells) == 4 * 4 and set(cells["cell"]) == {"egalitarian_f1", "egalitarian_f2", "veto_f1", "veto_f2"}
    assert "collapsed late" in open(os.path.join(folder, "summary.md")).read()
    #write-final: S's winner, to the screen's final
    assert pipeline.write_final(spec, repo=repo) == final
    assert yaml.safe_load(open(final))["learning_rate"] == 2e-4 and pipeline.chosen_values(spec)[0] == "S:good"


def test_step_s_fails_a_candidate_whose_baseline_fails_and_stops_when_even_the_best_fails_too_often(tmp_path):
    from src.sweep.engine import selection
    rules = dict(sweep_spec.SCREEN_SELECTION)
    settings = {"survival": "M5_robustness", "deaths": "validation_deceased", "not_failures": ["hoards"]}
    rows = []
    for label, failing in [("ref", 5), ("a", 5), ("b", 6)]:
        for seed in (1, 2, 3):
            rows.append({"label": label, "seed": seed, "society": "baseline", "sanction": None, "cell": "baseline", "stopped": False,
                         "validated": True, "converged": label != "ref" or seed != 1, "degenerate": "", "M4_total": 40.0,
                         "M5_robustness": 150.0, "validation_deceased": 1.0, "episodes": 100})
            for k, cell in enumerate(["egalitarian_f1", "veto_f1", "average_f1"]):
                fails = (seed - 1) * 3 + k < failing
                rows.append({"label": label, "seed": seed, "society": cell.split("_")[0], "sanction": 1, "cell": cell, "stopped": False,
                             "validated": True, "converged": not fails, "degenerate": "", "M4_total": 40.0, "M5_robustness": 150.0,
                             "validation_deceased": 1.0, "episodes": 100})
    _, _, ranking = selection.screen(pd.DataFrame(rows), "ref", ["M4_total", "M5_robustness"], settings, rules)
    ranking = ranking.set_index("label")
    #ref's baseline stopped at its cap; every candidate fails 5 or 6 ethics runs, more than 4 for even the best: nothing is chosen
    assert "baseline: 1 failed" in ranking.at["ref", "excluded"]
    assert "nothing chosen" in ranking.at["a", "excluded"] and ranking["rank"].isna().all()


@pytest.mark.parametrize("changes, message", [
    ({"societies": ["baseline"]}, "ethics types"),
    ({"sanctions": [0]}, "positive"),
    ({"reference": "other"}, "isn't one of the candidates"),
    ({"candidates": {"ref": {"from": "A1:c00", "sanction": 2}}}, "can't set"),
    ({"candidates": {"Ref": {"from": "A1:c00"}}}, "lower-case"),
    ({"selection": {"collapse": 0.5}}, "selection can only change"),
])
def test_a_screen_block_refuses_other_societies_sanctions_and_parameters(tmp_path, changes, message):
    with pytest.raises(SweepError, match=message):
        sweep_spec.load(screen_file(tmp_path, "final.yaml", **changes))


def test_step_s_job_scripts_are_by_candidate_and_society_without_the_runs_it_reuses(tmp_path):
    from src.sweep.engine import cli
    repo = git_repo(tmp_path)
    path = screen_file(tmp_path, str(tmp_path / "final.yaml"))
    spec = sweep_spec.load(path)
    pipeline.run(spec, steps=["A1", "A2"], poll_seconds=0, popen=ScreenRun, repo=repo, plots=False, log=lambda *a: None)
    assert cli.main(cli_args(sweep_file=path, list=True), log=lambda *a: None, repo=repo) == 0
    jobs = os.listdir(os.path.join(spec["folder"], "jobs"))
    assert "S_config_good_egalitarian.sh" in jobs and "S_config_good_baseline.sh" in jobs and "S_config_ref_baseline.sh" not in jobs
    text = open(os.path.join(spec["folder"], "jobs", "S_config_good_egalitarian.sh")).read()
    steps = [line for line in text.splitlines() if line.startswith("srun ")]
    assert len(steps) == 4 and all("--run S/config_good/egalitarian_f" in line for line in steps)
    subprocess.run(["bash", "-n", os.path.join(spec["folder"], "jobs", "S_config_good_egalitarian.sh")], check=True)


# --- freezing ---

def test_a_started_sweep_refuses_to_go_on_with_a_changed_sweep_file_unless_allowed_and_recorded(tmp_path):
    repo = git_repo(tmp_path)
    path = sweep_file(tmp_path)
    spec = sweep_spec.load(path)
    run(spec, repo, steps=["A1"])
    manifest = json.load(open(os.path.join(spec["folder"], "manifest.json")))
    assert manifest["git_commit"] and "sweep.yaml" in manifest["files"]
    with open(path, "a") as file:
        file.write("# edited\n")
    with pytest.raises(SweepError, match="refusing to go on"):
        run(sweep_spec.load(path), repo, steps=["A1"])
    run(sweep_spec.load(path), repo, steps=["A1"], allow_changed=True)
    assert json.load(open(os.path.join(spec["folder"], "manifest.json")))["changes_allowed"]


def test_a_change_once_allowed_and_recorded_is_allowed_after_without_the_flag_but_a_new_one_is_refused(tmp_path):
    #a job script's runs (run.py sweep --run) don't pass --allow-changed: they go on with the changes --list --allow-changed recorded
    repo = git_repo(tmp_path)
    path = sweep_file(tmp_path)
    spec = sweep_spec.load(path)
    run(spec, repo, steps=["A1"])
    with open(path, "a") as file:
        file.write("# edited\n")
    run(sweep_spec.load(path), repo, steps=["A1"], allow_changed=True)
    manifest_path = os.path.join(spec["folder"], "manifest.json")
    recorded = json.load(open(manifest_path))["changes_allowed"]
    run(sweep_spec.load(path), repo, steps=["A1"])
    assert json.load(open(manifest_path))["changes_allowed"] == recorded
    with open(path, "a") as file:
        file.write("# edited again\n")
    with pytest.raises(SweepError, match="refusing to go on"):
        run(sweep_spec.load(path), repo, steps=["A1"])


def test_a_sweep_refuses_to_start_with_uncommitted_code(tmp_path):
    repo = git_repo(tmp_path)
    open(os.path.join(repo, "src", "code.py"), "a").write("y = 2\n")
    with pytest.raises(Exception, match="uncommitted"):
        run(sweep_spec.load(sweep_file(tmp_path)), repo, steps=["A1"])
