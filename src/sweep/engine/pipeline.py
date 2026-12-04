"""
The learning-parameter sweep's pipeline (docs/learning_sweep.md): A1 (a Latin hypercube over the coarse parameters, c00 today's values),
then A2 (made from A1's winner), then the chosen learning parameters written to configs/training/<environment>_learning.yaml. The same
for every environment; its plug-in (src/sweep/environments/) gives the rest.

Folders (relative to the sweep folder, runs/<environment>/<environment>_sweep_<name>/):
    manifest.json, sweep.yaml, plugin_data.json, pipeline_state.json, summary.md, jobs/
    <step>/configurations.json            the step's configurations (written before anything runs)
    <step>/config_<id>/training_config.yaml
    <step>/config_<id>/seed_<s>/train/     the training run's own folder (run.py --run-folder: run.json, status.json, checkpoint/, reports/)
    <step>/config_<id>/seed_<s>/validate/  its validation (run.py test at the validation seed, no learning, no exploration)
    <step>/sweep_results.csv, ranking.csv, summary.md, curves/
Commands are kept with {python}, {repo} and {sweep} for the machine running them, so a sweep folder can be copied and resumed elsewhere.
"""
import copy
import datetime
import functools
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass, field
import pandas as pd
import yaml
from ... import freezing, process_pool
from ... import training_config as tc
from ...run_record import _read_json, _write_json, read_status, write_status
from . import SweepError, degeneracy, metrics, sampling, selection
from . import refine as refinement
from . import spec as sweep_spec
from .report import markdown_table
from .states import DONE, NOT_CONVERGED, STOPPED_EARLY
from .exploration import exploration_decay, exploration_episodes

REPO = tc.REPO
STEPS = ["A1", "A2"]
#the parameters a configuration is described by (exploration_episodes stands for epsilon_decay)
PARAMETERS = ["learning_rate", "gamma", "exploration_episodes", "target_update_interval", "max_experiences", "hidden_units", "batch_size"]
CHECKPOINT_EVERY = 10
#training's final loss: over its last FINAL_EPISODES episodes (or the last fifth of a budgeted run, if shorter)
FINAL_EPISODES = 500
POLL_SECONDS = 60


# --- configurations ---

@dataclass(frozen=True)
class Configuration:
    """
    One configuration of a step: its id (c00, c01, ...) and its values (what it changes from c00's). A configuration carried in from an
    earlier step (A2 carries A1's c00 and winner) keeps that step's id and runs, under its folder: carried_from names the step
    """
    id: str
    values: dict = field(default_factory=dict)
    carried_from: str = None

    @property
    def carried(self):
        return self.carried_from is not None

    @property
    def label(self):
        """How rankings and summaries name it: its id, or <step>:<id> if carried (A1:c00)"""
        return f"{self.carried_from}:{self.id}" if self.carried else self.id

    @property
    def key(self):
        """Its id in its step's configurations.json: its id, or <step>_<id> if carried (A1_c00)"""
        return f"{self.carried_from}_{self.id}" if self.carried else self.id


def reference(step):
    """The configuration a step's scores are relative to: c00, A1's (carried into later steps as A1:c00)"""
    return "c00" if step == STEPS[0] else f"{STEPS[0]}:c00"


def config_id(label):
    """A configuration's id from its label (A1:c03 -> c03)"""
    return None if label is None else label.split(":")[-1]


def base_parts(environment):
    """c00's three parts: the environment's learning parameters today (a learning part, or the learning part of a whole training config),
    its fixed rewards (if any) and sanction. Read once (they are frozen with the sweep), and given as copies"""
    return copy.deepcopy(_read_parts(environment.learning_config, environment.rewards_config, environment.sanction_config))


@functools.lru_cache(maxsize=None)
def _read_parts(learning_config, rewards_config, sanction_config):
    path = _repo(learning_config)
    with open(path) as file:
        given = yaml.safe_load(file) or {}
    learning = tc.read_part("learning", path) if set(given) <= set(tc.LEARNING_PARAMETERS) else tc.split(tc.load(path))[0]
    rewards = tc.read_part("rewards", rewards_config) if rewards_config else None
    sanction = tc.read_part("sanction", sanction_config) if sanction_config else None
    return learning, rewards, sanction


def _repo(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def training_config(environment, values):
    """A configuration's full training config: c00's learning parameters with values (exploration_episodes sets epsilon_decay), the
    environment's budget, and its fixed rewards and sanction"""
    learning, rewards, sanction = base_parts(environment)
    learning = dict(learning)
    for name, value in values.items():
        if name == "exploration_episodes":
            learning["epsilon_decay"] = exploration_decay(tc.compose(learning, rewards, sanction), value)
        else:
            learning[name] = value
    learning["max_training_episodes"] = environment.budget.get("episodes")
    return tc.compose(learning, rewards, sanction)


def describe(environment, values):
    """A configuration's parameters, as the ranking shows them"""
    config = training_config(environment, values)
    return {name: values.get(name, exploration_episodes(config)) if name == "exploration_episodes" else getattr(config, name)
            for name in PARAMETERS}


def changes(environment, values):
    """How many parameters a configuration changes from c00"""
    base = describe(environment, {})
    return sum(1 for name, value in describe(environment, values).items() if base[name] != value)


def a1_configurations(spec):
    environment = spec["environment"]
    #a plug-in's ranges may only sweep learning parameters (never rewards, the sanction or scenario parameters)
    sweep_spec.check_values(environment.ranges, f"{environment.name}'s ranges")
    return [Configuration(c["id"], c["values"]) for c in sampling.expand(spec["search"], environment.ranges, [])]


def refine(environment, winner_values):
    """A2 (docs/learning_sweep.md §1): around A1's winner, learning rate x0.5 and x2, gamma one value either side (two on one side at the
    edge of its range), and the fine parameters' values either side"""
    described = describe(environment, winner_values)
    gammas = environment.ranges.get("gamma", [])
    candidates = refinement.changes(described["learning_rate"], described["gamma"], gammas if isinstance(gammas, list) else [],
                                    environment.fine, described)
    return [Configuration(f"c{i:02d}", {**winner_values, **change}) for i, change in enumerate(candidates, start=1)]


# --- runs ---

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

    def _relative(self, path):
        return "{sweep}/" + os.path.relpath(path, self.spec["folder"])

    def train_command(self):
        environment = self.spec["environment"]
        budget = environment.budget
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


def expand(command, spec, python=None):
    """A run's command for this machine"""
    return process_pool.expand(command, {"python": python or sys.executable, "repo": REPO, "sweep": spec["folder"]})


def train_state(run):
    status = read_status(run.train_folder)
    if status == STOPPED_EARLY:
        return STOPPED_EARLY
    if status == "complete":
        budgeted = not run.spec["environment"].budget.get("until_converged")
        return DONE if budgeted or metrics.learning(run.train_folder) in (metrics.CONVERGED, metrics.CAPPED) else NOT_CONVERGED
    return status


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
    check =environment.check_episode(describe(environment, run.values)["exploration_episodes"])
    if report["episode"].max() < check:
        return None
    return environment.failure(report[report["episode"] <= check], check)


def train(run, poll_seconds=POLL_SECONDS, log=print, popen=None):
    state = train_state(run)
    if state in (DONE, STOPPED_EARLY, "running"):
        return state
    log(f"training {run.name}" + (f" ({state})" if state != "not started" else ""))
    launch = {"popen": popen} if popen else {}
    _, reason = process_pool.launch(expand(run.train_command(), run.spec), os.path.join(run.folder, "train_runner.log"),
                              watch=lambda: early_stop_reason(run), poll_seconds=poll_seconds, **launch)
    if reason is not None:
        write_status(run.train_folder, STOPPED_EARLY, reason=reason)
        log(f"{run.name}: stopped early: {reason}")
        return STOPPED_EARLY
    return train_state(run)


def validate(run, log=print, popen=None):
    if validation_state(run) == DONE:
        return DONE
    log(f"validating {run.name}")
    launch = {"popen": popen} if popen else {}
    process_pool.launch(expand(run.validate_command(), run.spec), os.path.join(run.folder, "validate_runner.log"), **launch)
    return validation_state(run)


# --- a step ---

def step_folder(spec, step):
    return os.path.join(spec["folder"], step)


def write_configurations(spec, step, configurations):
    """The step's configurations, once: a later run must have the same ones"""
    for c in configurations:
        sweep_spec.check_values(c.values, f"{step} {c.label}")
    os.makedirs(step_folder(spec, step), exist_ok=True)
    path = os.path.join(step_folder(spec, step), "configurations.json")
    records = [{"id": c.key, "values": c.values, **({"label": c.label} if c.carried else {}),
                "training_config": training_config(spec["environment"], c.values).to_dict()} for c in configurations]
    existing = _read_json(path)
    if existing is not None and existing != json.loads(json.dumps(records)):
        raise SweepError(f"{path} lists other configurations: the sweep changed after this step started")
    if existing is None:
        _write_json(path, records)
    for c in configurations:
        if c.carried:
            continue
        config_path = os.path.join(step_folder(spec, step), f"config_{c.id}", "training_config.yaml")
        if not os.path.exists(config_path):
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            tc.save(training_config(spec["environment"], c.values), config_path)
    return records


def runs_of(spec, step, configurations):
    """A step's runs: its own configurations', and those carried from an earlier step (their runs reused, under their earlier folder)"""
    return [Run(spec, c.carried_from or step, c.id, c.values, seed, label=c.label) for c in configurations for seed in spec["seeds"]]


def run_step(spec, step, configurations, workers=1, log=print, poll_seconds=POLL_SECONDS, popen=None):
    """Train (with early stopping) and validate every run of the step not yet done, at most workers at a time"""
    write_configurations(spec, step, configurations)
    runs = [r for r in runs_of(spec, step, configurations)]

    def go(run):
        state = train(run, poll_seconds, log, popen)
        validated = validate(run, log, popen) if state == DONE else validation_state(run)
        return run.name, (state, validated)
    to_do = [r for r in runs if pending(r)]
    log(f"{spec['environment'].name} {spec['name']} {step}: {len(runs)} runs, {len(to_do)} with something to do")
    return dict(process_pool.in_pool(to_do, go, workers))


def collect(spec, step, configurations):
    """One row per run: its configuration, training, validation measures and metrics; with each run's degenerate reasons"""
    environment = spec["environment"]
    budget = environment.budget
    rows = []
    for run in runs_of(spec, step, configurations):
        state = train_state(run)
        status = _read_json(os.path.join(run.train_folder, "status.json")) or {}
        final = FINAL_EPISODES if budget.get("until_converged") else max(1, budget["episodes"] // 5)
        #a budgeted run stops at its budget, never by converging
        converged = metrics.learning(run.train_folder) == metrics.CONVERGED if budget.get("until_converged") else False
        row = {"label": run.label, "config_id": run.config_id, "step": run.step, "seed": run.seed, "training": state,
               "reason": status.get("reason") if state == STOPPED_EARLY else None, **describe(environment, run.values),
               "changes": changes(environment, run.values), "stopped": state == STOPPED_EARLY,
               **metrics.training_measures(run.train_folder, final, converged, environment.report_prefix)}
        row["episodes"] = row.pop("training_episodes")
        row["validation"] = validation_state(run)
        row["validated"] = row["validation"] == DONE
        if row["validated"]:
            table = environment.episode_table(run.validate_folder)
            if table is not None:
                #every primary metric must be there, or the score would quietly be NaN
                row.update(metrics.check_episode_table(table, environment.primary_metrics).drop(columns="episode").mean().to_dict())
            row.update(environment.measures(run.validate_folder))
        rows.append(row)
    results = pd.DataFrame(rows)
    median_loss = results["final_loss"].median() if "final_loss" in results else math.nan
    results["degenerate"] = ["; ".join(degeneracy.reasons(environment, row, median_loss)) if row["validated"] or row.get("loss_nonfinite")
                             else "" for row in results.to_dict("records")]
    return results


def rank_step(spec, results, reference):
    environment = spec["environment"]
    scored = selection.scores(results, environment.primary_metrics, reference)
    return scored, selection.rank(scored, carried=PARAMETERS, means=environment.primary_metrics)


def summarise_step(spec, step, configurations, reference, plots=True):
    results = collect(spec, step, configurations)
    scored, ranking = rank_step(spec, results, reference)
    folder = step_folder(spec, step)
    scored.to_csv(os.path.join(folder, "sweep_results.csv"), index=False)
    ranking.to_csv(os.path.join(folder, "ranking.csv"), index=False)
    write_step_summary(spec, step, scored, ranking, reference)
    if plots:
        plot_curves(spec, step, configurations)
    return scored, ranking


def finished(results):
    return bool(len(results)) and all(results["stopped"] | results["validated"])


def winner(ranking):
    eligible = ranking[ranking["rank"].notna()]
    return None if eligible.empty else eligible.iloc[0]["label"]


# --- summaries ---

def write_step_summary(spec, step, results, ranking, reference):
    environment = spec["environment"]
    best = winner(ranking)
    lines = [f"# {environment.name} learning-parameter sweep {spec['name']}, step {step}", "",
             f"{len(results)} runs: {int((results['training'] == DONE).sum())} trained, {int(results['stopped'].sum())} stopped early, "
             f"{int(results['validated'].sum())} validated ({environment.validation_episodes} episodes at validation seed "
             f"{spec['validation_base_seed']}).", "",
             f"Score: the mean of {', '.join(environment.primary_metrics)}, each relative to {reference}'s mean over its seeds; a "
             "configuration's score is the mean over its seeds (docs/learning_sweep.md §1).", "",
             f"**{'Best: ' + best if best else 'No configuration can be ranked yet'}.**", "", "## Ranking", "", markdown_table(ranking)]
    degenerate = results[results["degenerate"] != ""]
    if len(degenerate):
        lines += ["", "## Degenerate or diverged runs", ""] + [f"- {r['label']}/seed_{r['seed']}: {r['degenerate']}" for _, r in degenerate.iterrows()]
    stopped = results[results["stopped"]]
    if len(stopped):
        lines += ["", "## Stopped early", ""] + [f"- {r['label']}/seed_{r['seed']}: {r['reason']}" for _, r in stopped.iterrows()]
    with open(os.path.join(step_folder(spec, step), "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")


def plot_curves(spec, step, configurations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = os.path.join(step_folder(spec, step), "curves")
    os.makedirs(folder, exist_ok=True)
    for c in configurations:
        curves = []
        for run in runs_of(spec, step, [c]):
            report = run.training_report()
            if report is not None:
                curves.append(report.set_index("episode")["mean_reward"].rolling(100, min_periods=1).mean())
        if not curves:
            continue
        figure, axis = plt.subplots(figsize=(6, 3.5))
        for curve in curves:
            axis.plot(curve.index, curve.values, linewidth=0.8)
        axis.set_xlabel("episode")
        axis.set_ylabel("mean reward (100-episode average)")
        axis.set_title(c.label)
        figure.tight_layout()
        figure.savefig(os.path.join(folder, f"{c.label.replace(':', '_')}.png"), dpi=100)
        plt.close(figure)


# --- the pipeline ---

def state_path(spec):
    return os.path.join(spec["folder"], "pipeline_state.json")


def read_state(spec):
    return _read_json(state_path(spec)) or {"steps": {}}


def write_state(spec, state):
    _write_json(state_path(spec), state)


def frozen_files(spec):
    files = {"sweep.yaml": os.path.join(spec["folder"], "sweep.yaml")}
    if spec["environment"].data_file and os.path.exists(spec["environment"].data_file):
        files["plugin_data.json"] = os.path.join(spec["folder"], "plugin_data.json")
    return files


def freeze_or_check(spec, allow_dirty=False, allow_changed=False, repo=REPO):
    """Freeze the sweep when it starts (docs/learning_sweep.md §6.2); afterwards, refuse to go on with changed code or files"""
    manifest_path = os.path.join(spec["folder"], "manifest.json")
    manifest = _read_json(manifest_path)
    if manifest is None:
        os.makedirs(spec["folder"], exist_ok=True)
        shutil.copyfile(spec["path"], os.path.join(spec["folder"], "sweep.yaml"))
        if spec["environment"].data_file and os.path.exists(spec["environment"].data_file):
            shutil.copyfile(spec["environment"].data_file, os.path.join(spec["folder"], "plugin_data.json"))
        state = freezing.frozen_state(frozen_files(spec), repo, allow_dirty)
        manifest = {"sweep": spec["name"], "environment": spec["environment"].name, "frozen": _now(), **state,
                    "paths": "relative to the sweep folder; in commands {python}, {repo} and {sweep} are the running machine's",
                    "changes_allowed": []}
        _write_json(manifest_path, manifest)
        return manifest
    #the frozen copies, and the files they were copied from (the sweep file, the plug-in's data)
    sources = {"sweep.yaml": spec["path"]}
    if "plugin_data.json" in manifest["files"]:
        sources["plugin_data.json"] = spec["environment"].data_file
    problems = freezing.changes(manifest, frozen_files(spec), repo) + freezing.file_changes(manifest, sources)
    if problems and not allow_changed:
        raise SweepError("refusing to go on: " + "; ".join(sorted(set(problems))) + " (pass --allow-changed to go on anyway, which is "
                         "recorded)")
    if problems:
        manifest["changes_allowed"].append({"time": _now(), "changes": sorted(set(problems))})
        _write_json(manifest_path, manifest)
    return manifest


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def step_configurations(spec, step, state):
    """A step's configurations: A1's sampled; A2's from A1's winner, with A1's c00 and winner carried in (their runs reused)"""
    if step == "A1":
        return a1_configurations(spec)
    a1 = state["steps"].get("A1", {})
    if not a1.get("winner"):
        raise SweepError("A2 is made from A1's winner: A1 isn't finished")
    a1_configs = {c["id"]: c for c in _read_json(os.path.join(step_folder(spec, "A1"), "configurations.json"))}
    winner_id = a1["winner"]
    carried = [Configuration(cid, a1_configs[cid]["values"], carried_from="A1") for cid in dict.fromkeys(["c00", winner_id])]
    return carried + refine(spec["environment"], a1_configs[winner_id]["values"])


def run(spec, workers=1, steps=STEPS, log=print, poll_seconds=POLL_SECONDS, popen=None, allow_dirty=False, allow_changed=False,
        repo=REPO, plots=True):
    """Run or resume the pipeline: each step's runs, its summary and winner; A2 from A1's winner. Returns the pipeline state"""
    freeze_or_check(spec, allow_dirty, allow_changed, repo)
    state = read_state(spec)
    for step in steps:
        configurations = step_configurations(spec, step, state)
        run_step(spec, step, configurations, workers, log, poll_seconds, popen)
        results, ranking = summarise_step(spec, step, configurations, reference(step), plots)
        best = winner(ranking) if finished(results) else None
        state["steps"][step] = {"finished": finished(results), "winner": config_id(best), "winner_label": best, "summarised": _now()}
        write_state(spec, state)
        if not finished(results):
            log(f"{step} isn't finished: its runs are still to do (run the sweep again to go on)")
            break
        if best is None:
            log(f"{step}: no configuration can be ranked (see {step}/summary.md)")
            break
        log(f"{step}: best {best}")
    write_pipeline_summary(spec, state)
    return state


def write_pipeline_summary(spec, state):
    lines = [f"# {spec['environment'].name} learning-parameter sweep {spec['name']}", ""]
    for step in STEPS:
        info = state["steps"].get(step)
        lines.append(f"- {step}: " + ("not started" if info is None else
                                      f"{'finished' if info['finished'] else 'in progress'}; best {info.get('winner_label') or '-'} "
                                      f"(see {step}/summary.md)"))
    if state.get("final"):
        lines += ["", f"Chosen: {state['final']['label']}, written to {state['final']['path']} ({state['final']['written']})."]
    with open(os.path.join(spec["folder"], "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")


def chosen_values(spec, label=None):
    """A configuration's values from its label (A1:c03, A2:c05, or c05 for the last step summarised); default: the last step's winner"""
    state = read_state(spec)
    if label is None:
        for step in reversed(STEPS):
            info = state["steps"].get(step)
            if info and info.get("finished") and info.get("winner_label"):
                label = info["winner_label"] if ":" in info["winner_label"] else f"{step}:{info['winner_label']}"
                break
        if label is None:
            raise SweepError("no step has a winner yet")
    step, config_id = label.split(":") if ":" in label else (max(state["steps"]), label)
    configs = {c["id"]: c for c in _read_json(os.path.join(step_folder(spec, step), "configurations.json")) or []}
    if config_id not in configs:
        raise SweepError(f"{label}: no such configuration in {step}")
    values = configs[config_id]["values"]
    return (f"{step}:{config_id}" if not configs[config_id].get("label") else configs[config_id]["label"]), values


def write_final(spec, label=None, out=None, force=False, repo=REPO):
    """The chosen learning parameters (only those) to configs/training/<environment>_learning.yaml, with where they came from"""
    environment = spec["environment"]
    out = out or os.path.join(tc.CONFIG_DIR, f"{environment.name}_learning.yaml")
    if os.path.exists(out) and not force:
        raise SweepError(f"{out} exists: pass --force to replace it")
    label, values = chosen_values(spec, label)
    learning, _, _ = tc.split(training_config(environment, values))
    learning["max_training_episodes"] = None
    commit = freezing.git_state(repo)[0]
    header = [f"# The learning parameters chosen by the learning-parameter sweep (docs/learning_sweep.md): {environment.name}, sweep "
              f"{spec['name']}, configuration {label}", f"# ({', '.join(f'{k}={v}' for k, v in describe(environment, values).items())}).",
              f"# Ranking: {os.path.relpath(spec['folder'], REPO)}/{label.split(':')[0]}/ranking.csv; commit {commit[:10]}; written {_now()} by "
              f"python run.py sweep {environment.flag} --write-final.",
              "# A learning part (src/training_config.py compose): combined with the environment's rewards and sanction parts."]
    with open(out, "w") as file:
        file.write("\n".join(header) + "\n" + yaml.safe_dump(learning, sort_keys=False))
    tc.mark_final(out)
    state = read_state(spec)
    state["final"] = {"label": label, "path": os.path.relpath(out, REPO), "written": _now(), "commit": commit}
    write_state(spec, state)
    write_pipeline_summary(spec, state)
    return out
