"""
A sweep's runs: one per configuration and seed, each a training run (with early stopping at the plug-in's check episode) and its
validation (run.py test at the validation seed, no learning, no exploration), launched through the process pool (src/process_pool.py).

    <step>/config_<id>/seed_<s>/train/     the training run's own folder (run.py --run-folder: run.json, status.json, checkpoint/, reports/)
    <step>/config_<id>/seed_<s>/validate/  its validation
Commands are kept with {python}, {repo} and {sweep} for the machine running them, so a sweep folder can be copied and resumed elsewhere.
"""
import os
import sys
from ... import process_pool
from ...run_record import read_status, write_status
from . import metrics
from .configurations import REPO, describe, step_budget
from .states import DONE, NOT_CONVERGED, SHORT_OF_BUDGET, STOPPED_EARLY

CHECKPOINT_EVERY = 10
POLL_SECONDS = 60


class Run:
    def __init__(self, spec, step, config_id, values, seed, label=None):
        self.spec, self.step, self.config_id, self.values, self.seed = spec, step, config_id, values, seed
        self.label = label or config_id
        self.folder = os.path.join(spec["folder"], step, f"config_{config_id}", f"seed_{seed}")
        self.train_folder = os.path.join(self.folder, "train")
        self.validate_folder = os.path.join(self.folder, "validate")

    @property
    def name(self):
        return f"{self.step}/config_{self.config_id}/seed_{self.seed}"

    def training_report(self):
        """Its training run's episode report so far (None before it has one)"""
        return metrics.training_report(self.train_folder, self.spec["environment"].report_prefix)

    def config_path(self):
        return os.path.join(self.spec["folder"], self.step, f"config_{self.config_id}", "training_config.yaml")

    @property
    def budget(self):
        """Its training length: its step's (step_budget; A3's is the confirmation's)"""
        return step_budget(self.spec["environment"], self.step)

    def _relative(self, path):
        return "{sweep}/" + os.path.relpath(path, self.spec["folder"])

    def train_command(self):
        environment = self.spec["environment"]
        budget = self.budget
        converging = (["--until-converged", "--convergence-max-episodes", str(budget["cap"])] if budget.get("until_converged") else [])
        return ["{python}", "{repo}/run.py", "train", "--run-folder", self._relative(self.train_folder), "--experiment",
                f"{environment.name}_{self.spec['name']}", "--seed", str(self.seed), "--checkpoint-every", str(CHECKPOINT_EVERY),
                "--num-threads", "1", "--training-config", self._relative(self.config_path()), *converging, *environment.train_flags()]

    def validate_command(self):
        environment = self.spec["environment"]
        return ["{python}", "{repo}/run.py", "test", "--run-folder", self._relative(self.validate_folder), "--experiment",
                f"{environment.name}_{self.spec['name']}", "--seed", str(self.seed), "--test-seed", str(self.spec["validation_base_seed"]),
                "--test-episodes", str(environment.validation_episodes), "--checkpoint", self._relative(self.train_folder),
                "--num-threads", "1", "--training-config", self._relative(self.config_path()), *environment.validate_flags()]


def runs_of(spec, step, configurations):
    """A step's runs: its own configurations', and those carried from an earlier step (their runs reused, under their earlier folder)"""
    return [Run(spec, c.carried_from or step, c.id, c.values, seed, label=c.label) for c in configurations for seed in spec["seeds"]]


def expand(command, spec, python=None):
    """A run's command for this machine"""
    return process_pool.expand(command, {"python": python or sys.executable, "repo": REPO, "sweep": spec["folder"]})


def train_state(run):
    status = read_status(run.train_folder)
    if status == STOPPED_EARLY:
        return STOPPED_EARLY
    if status == "complete":
        budget = run.budget
        if not budget.get("until_converged"):
            report = run.training_report()
            return DONE if report is not None and report["episode"].max() >= budget["episodes"] else SHORT_OF_BUDGET
        return DONE if metrics.learning(run.train_folder) in (metrics.CONVERGED, metrics.CAPPED) else NOT_CONVERGED
    return status


def set_validation_aside(run, log=print):
    """A run trained on (short of its budget) is validated again: its earlier validation moved to validate_short_of_budget[_<k>]/"""
    if not os.path.isdir(run.validate_folder):
        return
    aside, k = run.validate_folder + "_short_of_budget", 1
    while os.path.exists(aside):
        k += 1
        aside = f"{run.validate_folder}_short_of_budget_{k}"
    os.replace(run.validate_folder, aside)
    log(f"{run.name}: its validation (of training short of its budget) moved to {os.path.basename(aside)}/")


def validation_state(run):
    return DONE if read_status(run.validate_folder) == "complete" else read_status(run.validate_folder)


def pending(run):
    """Whether a run has something left to do: training not yet done (nor stopped early), or done and not yet validated"""
    state = train_state(run)
    return state not in (DONE, STOPPED_EARLY) or (state == DONE and validation_state(run) != DONE)


def early_stop_reason(run):
    """Why a training run should stop now, at the environment's check episode (or None)"""
    environment = run.spec["environment"]
    report = run.training_report()
    if report is None:
        return None
    check = environment.check_episode(describe(environment, run.values)["exploration_episodes"])
    if report["episode"].max() < check:
        return None
    return environment.failure(report[report["episode"] <= check], check)


def train(run, poll_seconds=POLL_SECONDS, log=print, popen=None):
    state = train_state(run)
    if state in (DONE, STOPPED_EARLY, "running"):
        return state
    log(f"training {run.name}" + (f" ({state})" if state != "not started" else ""))
    if state == SHORT_OF_BUDGET:
        set_validation_aside(run, log)
    launch = {"popen": popen} if popen else {}
    _, reason = process_pool.launch(expand(run.train_command(), run.spec), os.path.join(run.folder, "train_runner.log"),
                                    watch=lambda: early_stop_reason(run), poll_seconds=poll_seconds, **launch)
    if reason is not None:
        write_status(run.train_folder, STOPPED_EARLY, reason=reason)
        log(f"{run.name}: stopped early: {reason}")
        return STOPPED_EARLY
    return train_state(run)


def validate(run, log=print, popen=None):
    state = validation_state(run)
    #a validation running elsewhere (e.g. a job script's --run beside the pipeline) isn't launched again, as train() does
    if state in (DONE, "running"):
        return state
    log(f"validating {run.name}")
    launch = {"popen": popen} if popen else {}
    process_pool.launch(expand(run.validate_command(), run.spec), os.path.join(run.folder, "validate_runner.log"), **launch)
    return validation_state(run)


def run_runs(spec, step, runs, workers=1, log=print, poll_seconds=POLL_SECONDS, popen=None):
    """Train (with early stopping) and validate every run not yet done, at most workers at a time"""
    def go(run):
        state = train(run, poll_seconds, log, popen)
        validated = validate(run, log, popen) if state == DONE else validation_state(run)
        return run.name, (state, validated)
    to_do = [r for r in runs if pending(r)]
    log(f"{spec['environment'].name} {spec['name']} {step}: {len(runs)} runs, {len(to_do)} with something to do")
    return dict(process_pool.in_pool(to_do, go, workers))
