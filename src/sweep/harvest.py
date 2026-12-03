"""
Harvest hyperparameter sweeps (docs/harvest_sweep.md). A sweep file (configs/sweeps/harvest_*.yaml) gives the configurations to try; each
configuration x society x seed is an ordinary training run of the experiment runner (src/experiments.py: run.py train with --output-root,
--until-converged), followed by its validation, a run.py test of the trained agents in the training scenario at the validation test seed.

    python -m src.sweep.harvest list configs/sweeps/harvest_A1.yaml               # the commands, grouped by society type and configuration
    python -m src.sweep.harvest run configs/sweeps/harvest_A1.yaml --max-workers 8 [--phase train|validate|all] [--configs c04 c05]
    python -m src.sweep.harvest train configs/sweeps/harvest_A1.yaml --config c03 --society baseline --seed 201   # one run, early stopping
    python -m src.sweep.harvest status configs/sweeps/harvest_A1.yaml
    python -m src.sweep.harvest summarise configs/sweeps/harvest_A1.yaml            # src/sweep/harvest_summary.py
    python -m src.sweep.harvest refine configs/sweeps/harvest_A1.yaml --out configs/sweeps/harvest_A2.yaml
    python -m src.sweep.harvest write-final configs/sweeps/harvest_A2.yaml [--config c03] [--out configs/training/harvest_final.yaml]

Every run is in <output_root>/sweeps/<name>/<step>/config_<id>/seed_<seed>/ (the runner's --experiment), training in train/ and validation
in test/ beneath it, each with its run.json (the full training config), status.json and run.log. Runs are resumable and never overwritten,
as the runner's are: running a sweep again skips finished runs, continues stopped training runs and restarts stopped validations.

A sweep file:

    name: harvest                      # runs go in <output_root>/sweeps/<name>/<step>/
    step: A1
    output_root: runs                  # relative to the repository, or absolute
    base_config: configs/training/suggested_s1_penalty10.yaml   # the rewards and every parameter not swept
    societies: [baseline]              # step_a: baseline only
    society_mix: homogeneous
    seeds: [201, 202, 203]
    train: {scenario: basic, seasons: n, days: 200, num_agents: 4}
    convergence_max_episodes: 10000    # training trains until converged (src/convergence.py), up to this episode
    checkpoint_every: 10
    num_threads: 1
    search: {method: latin_hypercube, configurations: 16, sampling_seed: 0, include_base: true}   # or random, grid, list (src/sweep/spec.py)
    parameters:                        # training parameters (src/training_config.py), and exploration_episodes
      learning_rate: {log_uniform: [3.0e-5, 3.0e-3]}
      exploration_episodes: [1000, 2000, 4606]   # episodes for epsilon to reach its floor: sets epsilon_decay
    configurations: []                 # list: each configuration's values
    validation: {test_seed: 3000, episodes: 500}
    early_stopping: {after_floor: 500, window: 200, max_deceased: 2.5, min_mean_reward: -8.3}
    selection: {rule: step_a, reference: c00}       # or step_b, step_s (the only rules under which the sanction can be swept)
    compare_with: {sweep: configs/sweeps/harvest_A1.yaml, configurations: [c00, c07]}   # ranked with this sweep's (A2: A1's reference and winner)

Step S (docs/harvest_sweep.md §7) trains step A's candidates on the 7 sanction-using types and chooses among them: selection: {rule: step_s,
reference: ref, gate_margin: 2, gate_max_min_failures: 4, baseline_scores_from: [configs/sweeps/harvest_A1.yaml, ...]}. Its list
configurations carry a label (ref_f1: candidate ref at f = 1; display only, so ids and run folders never change), its compare_with can map
labels to the other sweep's ids ({c13_f1: c00}), and validation: {include_stopped_early: true} validates early-stopped runs from their last
checkpoint.

Rewards can never be swept, nor the sanction outside steps B and S, nor the scenario's own parameters.
"""
import argparse
import math
import os
import shlex
import subprocess
import sys
import time
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import pandas as pd
import yaml
from .. import experiments as ex
from .. import training_config as tc
from ..convergence import training_finished
from ..run_record import read_status, write_status
from .spec import SweepError, _expand, _significant

REPO = tc.REPO
KEYS = {"name", "step", "output_root", "base_config", "societies", "society_mix", "seeds", "train", "convergence_max_episodes",
        "checkpoint_every", "num_threads", "search", "parameters", "configurations", "validation", "early_stopping", "selection", "compare_with"}
#seeds the sweep never uses (docs/harvest_sweep.md §2.3): the final experiments' and the reward trials' training seeds, and the test seeds
#of the reward trials (1000), the reward ablation's validation (2000) and the final experiments (4000). Training seeds are the first word
#of each training episode's seed, and test seeds of each test episode's, so none may be the other either
RESERVED_TRAINING_SEEDS = {1, 2, 3, 4, 5, 101, 102, 103}
RESERVED_TEST_SEEDS = {1000, 2000, 4000}
#fixed by the sweep: the rewards (chosen by the reward trials), and the parameters it sets itself (epsilon_decay from exploration_episodes;
#the training length from the stopping rule)
NEVER_SWEPT = {"rewards": "the rewards are fixed (the base config's)", "ethics_rewards": "the rewards are fixed (the base config's)",
               "positive_sanction_only": "the rewards are fixed (the base config's)",
               "epsilon_decay": "sweep exploration_episodes, which sets epsilon_decay",
               "max_training_episodes": "training runs until converged (convergence_max_episodes caps it)"}
EXPLORATION = "exploration_episodes"
RULES = ["step_a", "step_b", "step_s"]
SANCTION_RULES = ["step_b", "step_s"]
#the society types that use the sanction (step S screens on these only)
SANCTION_TYPES = [t for t in ex.AGENT_TYPES if t != "baseline"]
VALIDATION = {"test_seed": 3000, "episodes": 500}
#step S: validation: {include_stopped_early: true} validates early-stopped runs too, from their last checkpoint
VALIDATION_OPTIONS = {"include_stopped_early"}
#a configuration's label: <candidate>_f<sanction> (ref_f1, lr089_f05); the candidate is the part before the last "_f"
LABEL_SANCTION = "_f"
#docs/harvest_sweep.md §2.4: checked at after_floor episodes after epsilon reaches its floor, over the window episodes before
EARLY_STOPPING = {"after_floor": 500, "window": 200, "max_deceased": 2.5, "min_mean_reward": -8.3}
DEFAULTS = {"output_root": "runs", "society_mix": "homogeneous", "convergence_max_episodes": ex.CONVERGENCE_MAX_EPISODES,
            "checkpoint_every": 10, "num_threads": 1}
STOPPED_EARLY = "stopped_early"
DONE = "done"
POLL_SECONDS = 60
#A2's changes around A1's winner (docs/harvest_sweep.md §2.1)
FINE_VALUES = {"hidden_units": [64, 128, 256], "batch_size": [32, 64, 128]}


def exploration_decay(config, episodes):
    """The epsilon_decay at which epsilon falls from epsilon_start to epsilon_min in episodes episodes (to 3 significant figures)"""
    return _significant(math.log(config.epsilon_start / config.epsilon_min) / episodes)


def floor_episode(config):
    """The episode at which epsilon reaches its floor, epsilon_start * exp(-epsilon_decay * (episode - 1)) = epsilon_min"""
    return 1 + math.ceil(math.log(config.epsilon_start / config.epsilon_min) / config.epsilon_decay)


def exploration_episodes(config):
    """
    The exploration_episodes a config's epsilon_decay was set from. epsilon_decay is kept to 3 significant figures, so several nearby
    numbers of episodes give it: a round one (1000, not 999) if one within 2 of the exact value does, otherwise the floor episode less one
    (4606 for today's 0.001)
    """
    exact = math.log(config.epsilon_start / config.epsilon_min) / config.epsilon_decay
    matching = [e for e in range(max(1, math.floor(exact) - 2), math.ceil(exact) + 3) if exploration_decay(config, e) == config.epsilon_decay]
    for unit in (1000, 100, 10):
        rounded = [e for e in matching if e % unit == 0]
        if rounded:
            return rounded[0]
    return floor_episode(config) - 1


def _absolute(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)


@dataclass
class SweepRun:
    """One configuration x society x seed: its training run and its validation (src/experiments.PlannedRun each)"""
    config_id: str
    values: dict
    society: str
    seed: int
    train: ex.PlannedRun
    validation: ex.PlannedRun
    experiment: dict

    @property
    def name(self):
        return f"{self.config_id}/{self.society}/seed_{self.seed}"


@dataclass
class HarvestSweep:
    path: str
    name: str
    step: str
    output_root: str
    base_config_path: str
    base_config: tc.TrainingConfig
    societies: list
    society_mix: str
    seeds: list
    train: dict
    convergence_max_episodes: int
    checkpoint_every: int
    num_threads: int
    configurations: list
    validation: dict
    early_stopping: dict
    selection: dict
    swept_parameters: list
    compare_with: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)

    @property
    def folder(self):
        return os.path.join(self.output_root, "sweeps", self.name, self.step)

    @property
    def rule(self):
        return self.selection.get("rule", "step_a")

    def values(self, config_id):
        return next(c["values"] for c in self.configurations if c["id"] == config_id)

    def label_of(self, config_id):
        """A configuration's label in rankings: its label if the sweep file gives one, else its id"""
        return next(c.get("label") or c["id"] for c in self.configurations if c["id"] == config_id)

    def compared_ids(self):
        """
        The configurations of the compared sweep, as [(label in this sweep's rankings, id in that sweep)]; the label is None for a list
        (they are then labelled <step>:<id>)
        """
        if not self.compare_with:
            return []
        chosen = self.compare_with["configurations"]
        return list(chosen.items()) if isinstance(chosen, dict) else [(None, config_id) for config_id in chosen]

    def training_config(self, values):
        """A configuration's training config: the base config with its values (exploration_episodes setting epsilon_decay)"""
        values = dict(values)
        episodes = values.pop(EXPLORATION, None)
        config = self.base_config.with_values(values)
        return config.with_values({"epsilon_decay": exploration_decay(config, episodes)}) if episodes is not None else config

    def floor_episode(self, values):
        return floor_episode(self.training_config(values))

    def config_path(self, config_id):
        """Where a configuration's training config file is; its name ends each of its runs' condition names (as run.py names them)"""
        return os.path.join(self.folder, f"config_{config_id}", f"{self.name}_{self.step}_{config_id}.yaml")

    def experiment(self, config_id, seed):
        """A configuration's runs with one seed, as an experiment of the runner (src/experiments.py)"""
        validation = {key: value for key, value in self.train.items() if key not in ("days", "num_agents")}
        return {**ex.DEFAULTS, "name": f"sweeps/{self.name}/{self.step}/config_{config_id}/seed_{seed}", "output_root": self.output_root,
                "seeds": [seed], "societies": list(self.societies), "society_mix": self.society_mix,
                "training_config": self.config_path(config_id), "checkpoint_every": self.checkpoint_every, "until_converged": True,
                "convergence_max_episodes": self.convergence_max_episodes, "num_threads": self.num_threads, "train": [dict(self.train)],
                "tests": [validation], "test_seed": self.validation["test_seed"], "test_episodes": self.validation["episodes"], "norms": "n"}

    def prepare(self):
        """
        Write the sweep's configurations (configurations.json, and each one's training config file) once: a later run of the sweep must
        have the same ones, so a changed sweep file can't mix its runs with an earlier version's. Configurations may only be appended
        (step S's wave 2): every earlier one must be unchanged, in the same place
        """
        os.makedirs(self.folder, exist_ok=True)
        configurations = json.loads(json.dumps([{"id": c["id"], "values": c["values"],
                                                  "training_config": self.training_config(c["values"]).to_dict()} for c in self.configurations]))
        path = os.path.join(self.folder, "configurations.json")
        appended = False
        if os.path.exists(path):
            with open(path) as file:
                earlier = json.load(file)
            if configurations[:len(earlier)] != earlier:
                raise SweepError(f"{path} lists different configurations from {self.path}: the sweep file changed after this sweep "
                                 f"started (configurations can only be appended). Give the new sweep another step name.")
            appended = len(configurations) > len(earlier)
        if appended or not os.path.exists(path):
            with open(path, "w") as file:
                json.dump(configurations, file, indent=2)
        copy = os.path.join(self.folder, "sweep.yaml")
        if appended or not os.path.exists(copy):
            with open(self.path) as source, open(copy, "w") as file:
                file.write(source.read())
        for c in self.configurations:
            config_path = self.config_path(c["id"])
            config = self.training_config(c["values"])
            if os.path.exists(config_path):
                if tc.load(config_path) != config:
                    raise SweepError(f"{config_path} isn't configuration {c['id']}'s training config")
                continue
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            tc.save(config, config_path)

    def runs(self):
        """Every run: configuration by configuration, then society, then seed (prepare first: the plan reads the config files)"""
        runs = []
        for c in self.configurations:
            for society in self.societies:
                for seed in self.seeds:
                    experiment = self.experiment(c["id"], seed)
                    planned = [r for r in ex.plan(experiment) if r.society == society]
                    (train,) = [r for r in planned if r.mode == "train"]
                    (validation,) = [r for r in planned if r.mode == "test"]
                    runs.append(SweepRun(c["id"], c["values"], society, seed, train, validation, experiment))
        return runs

    def run(self, config_id, society, seed):
        matches = [r for r in self.runs() if (r.config_id, r.society, r.seed) == (config_id, society, seed)]
        if not matches:
            raise SweepError(f"{self.path} has no run {config_id}/{society}/seed_{seed}")
        return matches[0]


def load(path):
    with open(path) as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise SweepError(f"{path} doesn't hold a sweep")
    unknown = set(raw) - KEYS
    if unknown:
        raise SweepError(f"{path} has keys a harvest sweep file can't have: {sorted(unknown)} (they are {sorted(KEYS)})")
    missing = [key for key in ("name", "step", "base_config", "societies", "seeds", "train") if key not in raw]
    if missing:
        raise SweepError(f"{path} doesn't give {missing}")
    raw = {**DEFAULTS, **raw}
    selection = dict(raw.get("selection") or {})
    rule = selection.setdefault("rule", "step_a")
    if rule not in RULES:
        raise SweepError(f"unknown selection rule {rule} ({RULES})")
    parameters = raw.get("parameters") or {}
    #a configuration's label is a name for rankings, not a value: kept out of its values (and so of configurations.json)
    listed = raw.get("configurations") or []
    labels = [c.get("label") for c in listed]
    configurations = [{name: value for name, value in c.items() if name != "label"} for c in listed]
    named = [label for label in labels if label is not None]
    if named and (raw.get("search") or {}).get("method", "list") != "list":
        raise SweepError("only a list search's configurations can have labels")
    if len(set(named)) < len(named) or any(":" in str(label) for label in named):
        raise SweepError(f"labels must be different from each other and have no ':' ({named})")
    for name in set(parameters) | {name for c in configurations for name in c}:
        if name in NEVER_SWEPT:
            raise SweepError(f"{name} can't be swept: {NEVER_SWEPT[name]}")
        if name == "sanction" and rule not in SANCTION_RULES:
            raise SweepError("the sanction can only be swept in step B or step S (selection rule step_b or step_s)")
        if name != EXPLORATION:
            tc.check_parameter_names({name: None})
    societies = list(raw["societies"])
    if set(societies) - set(ex.AGENT_TYPES):
        raise SweepError(f"unknown societies {sorted(set(societies) - set(ex.AGENT_TYPES))}; they are {ex.AGENT_TYPES}")
    if rule == "step_a" and societies != ["baseline"]:
        raise SweepError("step A chooses the learning parameters on baseline societies only (societies: [baseline])")
    if rule == "step_s":
        if not societies or set(societies) - set(SANCTION_TYPES):
            raise SweepError(f"step S screens the society types that use the sanction only ({SANCTION_TYPES}), never baseline")
        if not selection.get("baseline_scores_from"):
            raise SweepError("step S needs selection: baseline_scores_from (the step A sweep files its candidates' baseline scores come from)")
    seeds = [int(seed) for seed in raw["seeds"]]
    validation = {**VALIDATION, **(raw.get("validation") or {})}
    if set(validation) - set(VALIDATION) - VALIDATION_OPTIONS:
        raise SweepError(f"validation gives only {sorted(VALIDATION)} and {sorted(VALIDATION_OPTIONS)}: it is always in the training scenario")
    reserved = sorted(set(seeds) & (RESERVED_TRAINING_SEEDS | RESERVED_TEST_SEEDS))
    if reserved:
        raise SweepError(f"training seeds {reserved} are reserved (the final experiments use 1-5, the reward trials 101-103; test seeds "
                         f"{sorted(RESERVED_TEST_SEEDS)})")
    if validation["test_seed"] in RESERVED_TEST_SEEDS | RESERVED_TRAINING_SEEDS or validation["test_seed"] in seeds:
        raise SweepError(f"validation test seed {validation['test_seed']} is reserved or a training seed (test seeds "
                         f"{sorted(RESERVED_TEST_SEEDS)} are the reward trials', the reward ablation's validation and the final experiments')")
    train = dict(raw["train"])
    if train.get("scenario") not in ex.HARVEST_SCENARIOS or "days" not in train or "num_agents" not in train:
        raise SweepError(f"train must give a harvest scenario {ex.HARVEST_SCENARIOS}, days and num_agents")
    base_path = _absolute(raw["base_config"])
    base = tc.load(base_path)
    expanded = _expand(raw.get("search") or {"method": "list"}, parameters, configurations)
    offset = len(expanded) - len(configurations)
    for i, label in enumerate(labels):
        if label is not None:
            expanded[offset + i]["label"] = str(label)
    output_root = _absolute(raw["output_root"])
    sweep = HarvestSweep(path=os.path.abspath(path), name=str(raw["name"]), step=str(raw["step"]), output_root=output_root,
                         base_config_path=base_path, base_config=base, societies=societies, society_mix=raw["society_mix"], seeds=seeds,
                         train=train, convergence_max_episodes=int(raw["convergence_max_episodes"]),
                         checkpoint_every=int(raw["checkpoint_every"]), num_threads=int(raw["num_threads"]), configurations=expanded,
                         validation=validation, early_stopping={**EARLY_STOPPING, **(raw.get("early_stopping") or {})}, selection=selection,
                         swept_parameters=sorted(set(parameters) | {name for c in configurations for name in c}),
                         compare_with=raw.get("compare_with") or {}, parameters=parameters)
    for c in expanded:
        episodes = c["values"].get(EXPLORATION)
        if episodes is not None and (int(episodes) != episodes or episodes < 1):
            raise SweepError(f"{EXPLORATION} must be a whole number of episodes, not {episodes}")
        #builds it, so a value the training config refuses is refused here
        if sweep.floor_episode(c["values"]) + sweep.early_stopping["after_floor"] > sweep.convergence_max_episodes:
            raise SweepError(f"configuration {c['id']} reaches its exploration floor too late to be checked for early stopping before "
                             f"episode {sweep.convergence_max_episodes}")
    return sweep


def resolve(sweep, label):
    """
    The sweep and configuration a ranking's label names: c03 is this sweep's, A1:c07 a configuration of the sweep it is compared with
    (compare_with) or, in step S, of a sweep its baseline scores come from
    """
    if ":" not in label:
        own = [c["id"] for c in sweep.configurations if label in (c["id"], c.get("label"))]
        if own:
            return sweep, own[0]
        compared = {name: config_id for name, config_id in sweep.compared_ids() if name}
        if label in compared:
            return load(_absolute(sweep.compare_with["sweep"])), compared[label]
        #a step S candidate (lr089): its configuration at the base config's sanction, else its first
        labelled = [(c.get("label"), c["id"], sweep) for c in sweep.configurations] + \
                   [(name, config_id, None) for name, config_id in compared.items() if name]
        members = [(name, config_id, source) for name, config_id, source in labelled
                   if name and name.rsplit(LABEL_SANCTION, 1)[0] == label]
        if not members:
            raise SweepError(f"{sweep.path} has no configuration or candidate {label}")
        own = [(config_id, source) for name, config_id, source in members if source is not None]
        if own:
            at_base = [config_id for config_id, source in own
                       if source.training_config(source.values(config_id)).sanction == sweep.base_config.sanction]
            return sweep, (at_base or [own[0][0]])[0]
        other = load(_absolute(sweep.compare_with["sweep"]))
        at_base = [config_id for _, config_id, _ in members
                   if other.training_config(other.values(config_id)).sanction == sweep.base_config.sanction]
        return other, (at_base or [members[0][1]])[0]
    step, config_id = label.split(":", 1)
    others = ([load(_absolute(sweep.compare_with["sweep"]))] if sweep.compare_with else []) + baseline_sweeps(sweep)
    matches = [other for other in others if other.step == step]
    if not matches:
        raise SweepError(f"{label}: {sweep.path} isn't compared with a step {step}")
    matches[0].values(config_id)
    return matches[0], config_id


def baseline_sweeps(sweep):
    """Step S: the step A sweeps its candidates' baseline scores come from"""
    return [load(_absolute(path)) for path in sweep.selection.get("baseline_scores_from", [])]


# --- running ---

def training_report(folder):
    """A training run's episode report so far (None before it has one)"""
    for results in [os.path.join(folder, "data", "results", "current_run"), os.path.join(folder, "data", "results")]:
        paths = sorted(p for p in os.listdir(results) if p.startswith("model_episode_reports_") and p.endswith(".csv")) if os.path.isdir(results) else []
        if paths:
            try:
                frame = pd.read_csv(os.path.join(results, paths[0]))
            except (pd.errors.EmptyDataError, pd.errors.ParserError):
                return None
            return frame if len(frame) else None
    return None


def early_stop_reason(sweep, values, report):
    """
    Why a training run should stop now (docs/harvest_sweep.md §2.4), or None. Checked once the report reaches after_floor episodes past
    the episode epsilon reaches its floor, over the window episodes up to there: deaths too many, reward below the random policy's, or a
    non-finite loss
    """
    rules = sweep.early_stopping
    if report is None:
        return None
    check = sweep.floor_episode(values) + rules["after_floor"]
    if report["episode"].max() < check:
        return None
    upto = report[report["episode"] <= check]
    window = upto[upto["episode"] > check - rules["window"]]
    first, last = check - rules["window"] + 1, check
    loss = pd.to_numeric(upto["mean_loss"], errors="coerce")
    if (~loss.apply(math.isfinite)).any():
        return f"the loss is NaN or infinite by episode {check}"
    deceased = window["deceased"].mean()
    if rules.get("max_deceased") is not None and deceased >= rules["max_deceased"]:
        return f"mean deceased {deceased:.2f} over episodes {first}-{last} is at least {rules['max_deceased']}"
    reward = window["mean_reward"].mean()
    if rules.get("min_mean_reward") is not None and reward < rules["min_mean_reward"]:
        return f"mean mean_reward {reward:.2f} over episodes {first}-{last} is below the random policy's {rules['min_mean_reward']}"
    return None


def train_state(run):
    """A run's training: done (converged, or at the episode cap), stopped_early, not converged (complete, to be continued), or its status"""
    status = read_status(run.train.folder)
    if status == STOPPED_EARLY:
        return STOPPED_EARLY
    if status == "complete":
        return DONE if training_finished(run.train.folder) else "not converged"
    return status


def validation_state(run):
    status = read_status(run.validation.folder)
    return DONE if status == "complete" else status


def train_one(sweep, run, poll_seconds=POLL_SECONDS, popen=subprocess.Popen, log=print):
    """
    Run (or continue) a run's training as the runner would, checking its report every poll_seconds for early stopping; a run stopped
    early is kept, with status stopped_early and why. Returns its training state afterwards
    """
    state = train_state(run)
    if state in (DONE, STOPPED_EARLY):
        return state
    if state == "running":
        log(f"{run.name}: training is already running (see {run.train.folder}/status.json)")
        return state
    log_path = ex.runner_log(run.experiment, run.train)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    reason = None
    with open(log_path, "a") as output:
        process = popen(run.train.command, cwd=REPO, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
        while process.poll() is None:
            time.sleep(poll_seconds)
            reason = early_stop_reason(sweep, run.values, training_report(run.train.folder))
            if reason is not None:
                process.terminate()
                process.wait()
                break
    if reason is not None:
        write_status(run.train.folder, STOPPED_EARLY, reason=reason)
        log(f"{run.name}: stopped early: {reason}")
        return STOPPED_EARLY
    state = train_state(run)
    if state != DONE:
        log(f"{run.name}: training ended {state} (see {log_path} and {run.train.folder}/run.log)")
    return state


def validate_one(run, launch=ex.launch):
    """Run a run's validation (once its training is done); returns its state"""
    if validation_state(run) == DONE:
        return DONE
    status = launch(run.experiment, run.validation)
    return DONE if status == "complete" else status


def run_all(sweep, max_workers=1, phase="all", log=print, poll_seconds=POLL_SECONDS, popen=subprocess.Popen, launch=ex.launch, configs=None):
    """
    Every run not yet done (of the configurations configs only, if given), at most max_workers at a time: each run's training (phase train
    or all), then its validation as soon as its training is done (phase validate or all). Returns {run name: (training state, validation state)}
    """
    sweep.prepare()
    runs = sweep.runs()
    if configs:
        unknown = set(configs) - {c["id"] for c in sweep.configurations}
        if unknown:
            raise SweepError(f"{sweep.path} has no configurations {sorted(unknown)}")
        runs = [r for r in runs if r.config_id in configs]

    #validated once training is done, or (include_stopped_early: step S) stopped early, from its last checkpoint
    validatable = (DONE, STOPPED_EARLY) if sweep.validation.get("include_stopped_early") else (DONE,)

    def go(run):
        state = train_one(sweep, run, poll_seconds, popen, log) if phase in ("train", "all") else train_state(run)
        validated = validation_state(run)
        if phase in ("validate", "all") and state in validatable:
            validated = validate_one(run, launch)
        log(f"{run.name}: training {state}, validation {validated}")
        return run.name, (state, validated)

    pending = [r for r in runs if train_state(r) not in (DONE, STOPPED_EARLY) or (phase != "train" and train_state(r) in validatable
                                                                                   and validation_state(r) != DONE)]
    log(f"{sweep.name} {sweep.step}: {len(runs)} runs, {len(pending)} with something to do")
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        outcomes = dict(pool.map(go, pending))
    return outcomes


# --- listing and status ---

def _describe(values):
    return ", ".join(f"{name}={value}" for name, value in values.items()) or "the base config"


def list_commands(sweep, raw=False):
    """
    The commands, grouped by society type and configuration (one group per job script on Isambard 3): each seed's training (with early
    stopping: python -m src.sweep.harvest train; raw: the bare run.py train command, without it), then each seed's validation
    """
    sweep.prepare()
    lines = [f"# {sweep.name} {sweep.step}: run from the repository ({REPO}); each group is one job script"]
    for society in sweep.societies:
        for c in sweep.configurations:
            runs = [r for r in sweep.runs() if r.society == society and r.config_id == c["id"]]
            lines.append(f"# === {society} {c['id']}: {_describe(c['values'])} (epsilon floor at episode "
                         f"{sweep.floor_episode(c['values'])}) ===")
            lines.append("# training (the seeds can run at once)")
            for run in runs:
                lines.append(shlex.join(run.train.command if raw else [sys.executable, "-m", "src.sweep.harvest", "train", sweep.path,
                                                                       "--config", run.config_id, "--society", society, "--seed", str(run.seed)]))
            lines.append(f"# validation (each after its seed's training; test seed {sweep.validation['test_seed']}, "
                         f"{sweep.validation['episodes']} episodes)")
            lines += [shlex.join(run.validation.command) for run in runs]
    return lines


def status_table(sweep):
    sweep.prepare()
    rows = []
    for run in sweep.runs():
        report = training_report(run.train.folder)
        rows.append({"config_id": run.config_id, "society": run.society, "seed": run.seed, "training": train_state(run),
                     "episodes": int(report["episode"].max()) if report is not None else 0, "validation": validation_state(run)})
    return pd.DataFrame(rows)


# --- step A2 and the final config ---

def refine(sweep, winner, out):
    """
    Write step A2's sweep file (docs/harvest_sweep.md §2.1): A1's winner with one change each: learning rate x0.5 and x2, gamma one value
    down and up (two up or down at the edge of A1's values), width and batch size each other value. Ranked with A1's reference
    configuration and winner (compare_with), which aren't rerun
    """
    values = sweep.values(winner)
    config = sweep.training_config(values)
    changes = [{"learning_rate": _significant(config.learning_rate * factor)} for factor in (0.5, 2)]
    #gamma's values: the sweep's list of them, and any its configurations have
    listed = sweep.parameters.get("gamma")
    gammas = sorted(set(listed if isinstance(listed, list) else []) | sweep_values(sweep, "gamma"))
    i = gammas.index(config.gamma)
    neighbours = gammas[1:3] if i == 0 else gammas[-3:-1] if i == len(gammas) - 1 else [gammas[i - 1], gammas[i + 1]]
    changes += [{"gamma": gamma} for gamma in neighbours]
    for name, options in FINE_VALUES.items():
        changes += [{name: value} for value in options if value != getattr(config, name)]
    with open(sweep.path) as file:
        raw = yaml.safe_load(file)
    reference = sweep.selection.get("reference", "c00")
    #scored against A1's reference (A1:c00), not A2's own c00, so the two steps' scores are on the same scale (§3.2)
    raw.update({"step": "A2", "search": {"method": "list", "include_base": False},
                "configurations": [{**values, **change} for change in changes],
                "selection": {**raw.get("selection", {}), "reference": f"{sweep.step}:{reference}"},
                "compare_with": {"sweep": os.path.relpath(sweep.path, REPO), "configurations": [reference, winner]}})
    raw.pop("parameters", None)
    header = (f"# Harvest sweep, step A2 (docs/harvest_sweep.md §2.1): around step A1's winner {winner} ({_describe(values)}), one change "
              f"each.\n# Written by python -m src.sweep.harvest refine {os.path.relpath(sweep.path, REPO)}; ranked with A1's "
              f"{raw['compare_with']['configurations']}.\n")
    with open(out, "w") as file:
        file.write(header + yaml.safe_dump(raw, sort_keys=False))
    return raw["configurations"]


def sweep_values(sweep, name):
    """Every value a parameter takes in the sweep's configurations"""
    return {getattr(sweep.training_config(c["values"]), name) for c in sweep.configurations}


def write_final(sweep, label, out, force=False):
    """
    Write a configuration's full training config (the chosen one: the final experiments' training config); label as the ranking names
    it (c03, or A1:c07 for a configuration of the sweep compared with)
    """
    if os.path.exists(out) and not force:
        raise SweepError(f"{out} exists: pass --force to replace it")
    sweep, config_id = resolve(sweep, label)
    values = sweep.values(config_id)
    config = sweep.training_config(values)
    tc.save(config, out)
    with open(out) as file:
        body = file.read()
    with open(out, "w") as file:
        file.write(f"# Chosen by the harvest hyperparameter sweep (docs/harvest_sweep.md): {sweep.name} step {sweep.step}, configuration "
                   f"{config_id} ({_describe(values)}),\n# on {os.path.relpath(sweep.base_config_path, REPO)}. Written by python -m "
                   f"src.sweep.harvest write-final.\n" + body)
    #marked final, with its body's hash, so the final experiments can refuse a config that isn't this one (src/final_runs.py)
    tc.mark_final(out)
    return config


# --- command line ---

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["list", "run", "train", "status", "summarise", "refine", "write-final"]:
        command = commands.add_parser(name)
        command.add_argument("sweep", help="the sweep file (configs/sweeps/harvest_*.yaml)")
        if name == "list":
            command.add_argument("--raw", action="store_true", help="training as bare run.py commands (without early stopping)")
        if name in ("run", "train"):
            command.add_argument("--poll-seconds", type=float, default=POLL_SECONDS, help="how often training is checked for early stopping")
        if name == "run":
            command.add_argument("--max-workers", type=int, default=1)
            command.add_argument("--phase", choices=["train", "validate", "all"], default="all")
            command.add_argument("--configs", nargs="+", help="run only these configurations (default: all)")
        if name == "train":
            command.add_argument("--config", required=True)
            command.add_argument("--society", default="baseline")
            command.add_argument("--seed", type=int, required=True)
        if name == "summarise":
            command.add_argument("--no-plots", action="store_true")
        if name == "refine":
            command.add_argument("--winner", help="the configuration to refine around (default: the ranking's first)")
            command.add_argument("--out", required=True)
        if name == "write-final":
            command.add_argument("--config", help="the configuration (default: the ranking's first)")
            command.add_argument("--out", default=os.path.join(tc.CONFIG_DIR, "harvest_final.yaml"))
            command.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    sweep = load(args.sweep)
    if args.command == "list":
        print("\n".join(list_commands(sweep, args.raw)))
    elif args.command == "run":
        outcomes = run_all(sweep, args.max_workers, args.phase, poll_seconds=args.poll_seconds, configs=args.configs)
        return 1 if any("failed" in states for states in outcomes.values()) else 0
    elif args.command == "train":
        sweep.prepare()
        state = train_one(sweep, sweep.run(args.config, args.society, args.seed), args.poll_seconds)
        print(f"training {state}")
        return 0 if state in (DONE, STOPPED_EARLY) else 1
    elif args.command == "status":
        table = status_table(sweep)
        print(table.groupby(["training", "validation"]).size().to_string())
        print(table.to_string(index=False))
    else:
        from . import harvest_summary
        if args.command == "summarise":
            harvest_summary.summarise(sweep, plots=not args.no_plots)
            print(f"Written to {sweep.folder}: sweep_results.csv, ranking.csv, summary.md" + ("" if args.no_plots else ", curves/, sensitivity.png"))
        else:
            chosen = getattr(args, "winner", None) or getattr(args, "config", None) or harvest_summary.best(sweep)
            if args.command == "refine":
                refine(sweep, chosen, args.out)
                print(f"Step A2 around {chosen} written to {args.out}")
            else:
                write_final(sweep, chosen, args.out, args.force)
                print(f"{chosen}'s training config written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
