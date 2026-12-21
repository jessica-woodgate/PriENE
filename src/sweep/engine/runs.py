"""
A sweep's runs: one per configuration and seed, each a training run (with early stopping at the plug-in's check episode) and its
validation (run.py test at the validation seed, no learning, no exploration), launched through the process pool (src/process_pool.py).

    <step>/config_<id>/seed_<s>/train/     the training run's own folder (run.py --run-folder: run.json, status.json, checkpoint/, reports/)
    <step>/config_<id>/seed_<s>/validate/  its validation
    S/config_<id>/<society>_f<f>/seed_<s>/ step S's runs of an ethics society at f; S/config_<id>/baseline/seed_<s>/ its baseline runs
                                           (or, for a candidate the same as an earlier configuration, that configuration's runs)
Commands are kept with {python}, {repo} and {sweep} for the machine running them, so a sweep folder can be copied and resumed elsewhere.
"""
import os
import sys
from ... import process_pool
from ...run_record import read_status, write_status
from . import metrics
from .configurations import REPO, SCREEN, describe, sanction_name, step_budget
from .states import DONE, NOT_CONVERGED, SHORT_OF_BUDGET, STOPPED_EARLY

BASELINE = "baseline"

CHECKPOINT_EVERY = 10
POLL_SECONDS = 60


class Run:
    """
    One configuration's run with one seed: of a baseline society, or in step S of society (an ethics type, or baseline) at sanction f.
    society None is a plain run of the baseline society (every run of A1-A3, and the earlier runs an S candidate reuses)
    """
    def __init__(self, spec, step, config_id, values, seed, label=None, society=None, sanction=None):
        self.spec, self.step, self.config_id, self.values, self.seed = spec, step, config_id, values, seed
        self.label = label or config_id
        self.society, self.sanction = society, sanction
        self.folder = os.path.join(spec["folder"], step, f"config_{config_id}", *([self.cell] if society else []), f"seed_{seed}")
        self.train_folder = os.path.join(self.folder, "train")
        self.validate_folder = os.path.join(self.folder, "validate")

    @property
    def cell(self):
        """Its society and f, as step S's folders and tables name them (egalitarian_f2, baseline)"""
        society = self.society or BASELINE
        return society if self.sanction is None else f"{society}_{sanction_name(self.sanction)}"

    @property
    def agent_type(self):
        return self.society or BASELINE

    @property
    def name(self):
        return os.path.relpath(self.folder, self.spec["folder"]).replace(os.sep, "/")

    def training_report(self):
        """Its training run's episode report so far (None before it has one)"""
        return metrics.training_report(self.train_folder, self.spec["environment"].report_prefix)

    def config_path(self):
        name = "training_config.yaml" if self.sanction is None else f"training_config_{sanction_name(self.sanction)}.yaml"
        return os.path.join(self.spec["folder"], self.step, f"config_{self.config_id}", name)

    def _flags(self, flags):
        """The plug-in's run.py flags (flags: its train_flags or validate_flags), for this run's society if it isn't baseline"""
        return flags() if self.agent_type == BASELINE else flags(self.agent_type)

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
                "--num-threads", "1", "--training-config", self._relative(self.config_path()), *converging,
                *self._flags(environment.train_flags)]

    def validate_command(self):
        environment = self.spec["environment"]
        return ["{python}", "{repo}/run.py", "test", "--run-folder", self._relative(self.validate_folder), "--experiment",
                f"{environment.name}_{self.spec['name']}", "--seed", str(self.seed), "--test-seed", str(self.spec["validation_base_seed"]),
                "--test-episodes", str(environment.validation_episodes), "--checkpoint", self._relative(self.train_folder),
                "--num-threads", "1", "--training-config", self._relative(self.config_path()), *self._flags(environment.validate_flags)]


def runs_of(spec, step, configurations):
    """A step's runs: its own configurations', and those carried from an earlier step (their runs reused, under their earlier folder)"""
    if step == SCREEN:
        return [run for c in configurations for run in screen_runs(spec, c)]
    return [Run(spec, c.carried_from or step, c.id, c.values, seed, label=c.label) for c in configurations for seed in spec["seeds"]]


def screen_runs(spec, c):
    """An S candidate's runs: of the baseline society (an earlier configuration's, if it is the same: baseline_from), then of every
    screened society at every f, each with every seed"""
    seeds = spec["seeds"]
    if c.baseline_from:
        step, oid = c.baseline_from.split(":")
        baseline = [Run(spec, step, oid, c.values, seed, label=c.label) for seed in seeds]
    else:
        baseline = [Run(spec, SCREEN, c.id, c.values, seed, label=c.label, society=BASELINE) for seed in seeds]
    return baseline + [Run(spec, SCREEN, c.id, c.values, seed, label=c.label, society=society, sanction=value)
                       for society in spec["screen"]["societies"] for value in spec["screen"]["sanctions"] for seed in seeds]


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
