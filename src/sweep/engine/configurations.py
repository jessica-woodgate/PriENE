"""
A sweep's configurations (docs/learning_sweep.md §1): A1's sampled from the plug-in's ranges (c00 today's values), A2's made around A1's
winner (with A1's c00 and winner carried in); each configuration's training config (c00's learning parameters with its values, the
environment's budget, and its fixed rewards and sanction), and how it is described in rankings.

    <step>/configurations.json            the step's configurations (written before anything runs)
    <step>/config_<id>/training_config.yaml
"""
import copy
import functools
import json
import os
from dataclasses import dataclass, field
import yaml
from ... import training_config as tc
from ...run_record import _read_json, _write_json
from . import SweepError, sampling
from . import refine as refinement
from . import spec as sweep_spec
from .exploration import exploration_decay, exploration_episodes

REPO = tc.REPO
STEPS = ["A1", "A2"]
#the parameters a configuration is described by (exploration_episodes stands for epsilon_decay)
PARAMETERS = ["learning_rate", "gamma", "exploration_episodes", "target_update_interval", "max_experiences", "hidden_units", "batch_size"]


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


def step_folder(spec, step):
    return os.path.join(spec["folder"], step)


def step_configurations(spec, step, state):
    """A step's configurations: A1's sampled; A2's from A1's winner (state: the pipeline's), with A1's c00 and winner carried in (their
    runs reused)"""
    if step == "A1":
        return a1_configurations(spec)
    a1 = state["steps"].get("A1", {})
    if not a1.get("winner"):
        raise SweepError("A2 is made from A1's winner: A1 isn't finished")
    a1_configs = {c["id"]: c for c in _read_json(os.path.join(step_folder(spec, "A1"), "configurations.json"))}
    winner_id = a1["winner"]
    carried = [Configuration(cid, a1_configs[cid]["values"], carried_from="A1") for cid in dict.fromkeys(["c00", winner_id])]
    return carried + refine(spec["environment"], a1_configs[winner_id]["values"])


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
