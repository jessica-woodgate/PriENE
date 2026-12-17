"""
A sweep's configurations (docs/learning_sweep.md §1): A1's sampled from the plug-in's ranges (c00 today's values), A2's made around A1's
winner (with A1's c00 and winner carried in), and, for an environment with a confirmation, A3's from A2's ranking; for a sweep file with
a screen block, step S's candidates, each an earlier step's configuration with any changes (§16). Each configuration's training config
(c00's learning parameters with its values, the environment's budget, and its fixed rewards and sanction; in step S, one per value of
f), and how it is described in rankings.

    <step>/configurations.json            the step's configurations (written before anything runs)
    <step>/config_<id>/training_config.yaml
    S/config_<id>/training_config_f<f>.yaml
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
#the confirmation step (docs/learning_sweep.md §13), for an environment whose plug-in sets confirmation: A2's best configurations trained
#again with the confirmation's budget (Fruit Market: until converged), so the chosen one is the best after full-length training
CONFIRMATION = "A3"
#the screen (docs/learning_sweep.md §16), for a sweep file with a screen block: candidates, each an earlier step's configuration, trained
#on every ethics society named at every f named (and on the baseline society), one set of learning parameters chosen for all of them
SCREEN = "S"


def steps(environment):
    """An environment's steps: A1 and A2, then A3 if its plug-in sets confirmation"""
    return STEPS + ([CONFIRMATION] if environment.confirmation else [])


def sweep_steps(spec):
    """A sweep's steps: its environment's, then S if its sweep file has a screen block"""
    return steps(spec["environment"]) + ([SCREEN] if spec.get("screen") else [])


def step_budget(environment, step):
    """A step's training length: the confirmation's budget in A3, otherwise the plug-in's"""
    return environment.confirmation["budget"] if step == CONFIRMATION else environment.budget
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
    #where an A3 configuration comes from: its label in A2's ranking, as A2:c03 or A2:A1:c04; an S candidate's: the configuration it
    #was made from, as A1:c04
    source: str = None
    #an S candidate the same as an earlier step's configuration: that configuration (A1:c04), whose baseline runs it reuses
    baseline_from: str = None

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


def reference(step, spec=None):
    """The configuration a step's scores are relative to: c00, A1's (carried into A2 as A1:c00); in A3, its c01 (A2's winner); in S, the
    screen's reference candidate"""
    if step == SCREEN:
        return spec["screen"]["reference"]
    if step == CONFIRMATION:
        return "c01"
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


def training_config(environment, values, budget=None, sanction_value=None):
    """A configuration's full training config: c00's learning parameters with values (exploration_episodes sets epsilon_decay), the
    budget's episodes (default: the environment's budget), and its fixed rewards and sanction (sanction_value instead, in step S)"""
    learning, rewards, sanction = base_parts(environment)
    if sanction_value is not None:
        sanction = {"sanction": sanction_value}
    learning = dict(learning)
    for name, value in values.items():
        if name == "exploration_episodes":
            learning["epsilon_decay"] = exploration_decay(tc.compose(learning, rewards, sanction), value)
        else:
            learning[name] = value
    learning["max_training_episodes"] = (budget or environment.budget).get("episodes")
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
    runs reused); A3's from A2's ranking"""
    if step == "A1":
        return a1_configurations(spec)
    if step == CONFIRMATION:
        return a3_configurations(spec, state)
    if step == SCREEN:
        return screen_configurations(spec)
    a1 = state["steps"].get("A1", {})
    if not a1.get("winner"):
        raise SweepError("A2 is made from A1's winner: A1 isn't finished")
    a1_configs = {c["id"]: c for c in _read_json(os.path.join(step_folder(spec, "A1"), "configurations.json"))}
    winner_id = a1["winner"]
    carried = [Configuration(cid, a1_configs[cid]["values"], carried_from="A1") for cid in dict.fromkeys(["c00", winner_id])]
    return carried + refine(spec["environment"], a1_configs[winner_id]["values"])


def a3_configurations(spec, state):
    """
    A3 (the confirmation): A2's best configurations (its plug-in's confirmation["configurations"], 2: the winner and the runner-up, by A2's
    ranking), trained again from scratch with the confirmation's budget as c01 (A2's winner), c02, ...; each records its A2 label
    """
    import pandas as pd
    if not state["steps"].get("A2", {}).get("winner"):
        raise SweepError("A3 is made from A2's ranking: A2 isn't finished")
    ranking = pd.read_csv(os.path.join(step_folder(spec, "A2"), "ranking.csv"))
    labels = list(ranking[ranking["rank"].notna()].sort_values("rank")["label"])[:spec["environment"].confirmation["configurations"]]
    records = _read_json(os.path.join(step_folder(spec, "A2"), "configurations.json"))
    values = {r.get("label", r["id"]): r["values"] for r in records}
    return [Configuration(f"c{i:02d}", values[label], source=f"A2:{label}") for i, label in enumerate(labels, start=1)]


def origin(spec, label):
    """An earlier step's configuration by its label (A1:c04, A2:c03, or A2:A1:c04 for one carried into A2): (the step it was made in, its
    id there, its values)"""
    step, _, name = label.partition(":")
    records = _read_json(os.path.join(step_folder(spec, step), "configurations.json")) if step in STEPS + [CONFIRMATION] else None
    if records is None:
        raise SweepError(f"{label}: step {step} has no configurations (yet)")
    found = [r for r in records if name in (r["id"], r.get("label"))]
    if not found:
        raise SweepError(f"{label}: no such configuration in {step}")
    record = found[0]
    #a configuration carried into this step is the earlier step's
    return origin(spec, record["label"]) if record.get("label") else (step, record["id"], record["values"])


def screen_configurations(spec):
    """
    S's candidates (the sweep file's screen block, in its order): each the earlier configuration it names (from) with its changes. One
    without changes is that configuration, and reuses its baseline runs (baseline_from)
    """
    configurations = []
    for cid, given in spec["screen"]["candidates"].items():
        changes = {name: value for name, value in given.items() if name != "from"}
        step, oid, values = origin(spec, given["from"])
        configurations.append(Configuration(cid, {**values, **changes}, source=given["from"],
                                            baseline_from=None if changes else f"{step}:{oid}"))
    return configurations


def sanction_name(value):
    """How a value of f is written in step S's file and folder names: f1, f2, f0.5"""
    return f"f{value:g}"


def write_configurations(spec, step, configurations):
    """The step's configurations, once: a later run must have the same ones"""
    for c in configurations:
        sweep_spec.check_values(c.values, f"{step} {c.label}")
    os.makedirs(step_folder(spec, step), exist_ok=True)
    path = os.path.join(step_folder(spec, step), "configurations.json")
    budget = step_budget(spec["environment"], step)
    records = [{"id": c.key, "values": c.values, **({"label": c.label} if c.carried else {}), **({"from": c.source} if c.source else {}),
                **({"baseline_from": c.baseline_from} if c.baseline_from else {}),
                "training_config": training_config(spec["environment"], c.values, budget).to_dict()} for c in configurations]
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
            tc.save(training_config(spec["environment"], c.values, budget), config_path)
        #step S's ethics societies: one training config per value of f
        for value in (spec["screen"]["sanctions"] if step == SCREEN else []):
            config_path = os.path.join(step_folder(spec, step), f"config_{c.id}", f"training_config_{sanction_name(value)}.yaml")
            if not os.path.exists(config_path):
                tc.save(training_config(spec["environment"], c.values, budget, value), config_path)
    return records
