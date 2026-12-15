"""
Training parameters (the DQN's, the epsilon schedule, the training length, the ethics sanction and the harvest scenarios' rewards),
read from a file so they can be changed without changing code: configs/training/harvest.yaml (every harvest scenario) and configs/training/fruit_market.yaml hold the
values each scenario trains with, and run.py's --training-config swaps in another file (e.g. one written by the parameter sweep,
src/sweep/). Only these parameters can be set this way; the scenario's own (substrate) parameters are refused.
"""
from dataclasses import dataclass, asdict, field, fields
import hashlib
import json
import math
import os
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, "configs", "training")
HARVEST_SCENARIOS = ["basic", "colours", "capabilities", "allotment", "commons"]

#parameters of a scenario itself, which a training config must never change (they are chosen at run.py's prompts, or fixed by the
#substrate): asking for one is an error that says so. Every scenario registry field is one (tests/test_training_config.py checks)
SCENARIO_PARAMETERS = {"scenario", "num_agents", "num_players", "players", "max_days", "steps", "episode_length", "grappling", "well_being",
                       "sanction_mode", "observation", "observation_mode", "roles", "map", "hunger", "hunger_delay", "stamina",
                       "regrowth", "regrowth_time", "trade_radius", "taste", "seasons", "season_length", "num_allocations",
                       "allotment_regrowth_delays", "carrying_capacity", "growth_rate", "initial_stock", "society_mix", "seed",
                       "agent_types", "days", "groups", "layout", "substrate", "zapping"}

class TrainingConfigError(ValueError):
    pass

#the harvest scenarios' rewards (HarvestAgent): what a baseline agent gets for each outcome of its action, and how ethics agents' differ
HARVEST_REWARDS = {"death": -1, "no_berries": -0.2, "no_benefactor": -0.2, "insufficient_health": -0.2, "neutral_reward": 0,
                   "throw": 0.5, "forage": 0.5, "eat": 1, "survive": 1}
#outcomes a config may give a reward for but needn't: death_with_berries, an agent's reward for dying holding berries it had at the start
#of the day, so could have eaten (instead of death's; without it, such a death gets death's reward). Left out of the defaults, so configs and the settings checkpoints record are
#as they were before it existed
OPTIONAL_HARVEST_REWARDS = ["death_with_berries"]
HARVEST_ETHICS_REWARDS = {"no_berries": -0.1, "no_benefactor": -0.1, "insufficient_health": -0.1, "eat": 0.8}
#the parameters only the harvest scenarios use, so a file may leave them out (Fruit Market's reward is the substrate's own)
HARVEST_ONLY_PARAMETERS = {"rewards", "ethics_rewards", "positive_sanction_only"}

@dataclass(frozen=True)
class TrainingConfig:
    """
    learning_rate, gamma, batch_size, hidden_units (width of each of the 2 hidden layers), huber_delta -- the DQN
    min_experiences, max_experiences -- replay buffer: learning starts once it holds min_experiences; it holds at most max_experiences
    target_update_interval -- learning calls between copying the Q network's weights to the target network
    epsilon_start, epsilon_min, epsilon_decay -- exploration: epsilon_start * exp(-epsilon_decay * (episode - 1)), never below epsilon_min
    max_training_episodes -- training stops after this many episodes; None trains until epsilon reaches epsilon_min
    sanction -- the ethics module's self-directed sanction (+ or - this much)
    rewards -- harvest scenarios only: a baseline agent's reward for each outcome, every one of HARVEST_REWARDS' keys
    ethics_rewards -- harvest scenarios only: the rewards ethics agents get instead of the baseline's, for any of those outcomes
    positive_sanction_only -- harvest scenarios only: the sanction only rewards: where an ethics agent's principle or aggregation gives
        -sanction, it gets 0 instead (default false; left out of to_dict when false, so configs and the settings checkpoints record
        are as they were before it existed)
    sanction_by_setup -- each ethics setup's own sanction (a principle or aggregation to a size), in place of sanction for that setup;
        written by a calibrated sanction part (docs/sanction_calibration.md §3.5). Default None, left out of to_dict
    environment_reward_weight -- what the environment's reward is multiplied by before an agent learns from it: 0 trains on the
        sanction alone (the calibration's sanction-only society, §3.6). Default 1.0, left out of to_dict
    """
    learning_rate: float = 0.0001
    gamma: float = 0.95
    batch_size: int = 64
    hidden_units: int = 128
    huber_delta: float = 1.0
    min_experiences: int = 100
    max_experiences: int = 100000
    target_update_interval: int = 50
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.001
    max_training_episodes: int = None
    sanction: float = 0.4
    rewards: dict = field(default_factory=lambda: dict(HARVEST_REWARDS))
    ethics_rewards: dict = field(default_factory=lambda: dict(HARVEST_ETHICS_REWARDS))
    positive_sanction_only: bool = False
    sanction_by_setup: dict = None
    environment_reward_weight: float = 1.0

    def __post_init__(self):
        if not isinstance(self.positive_sanction_only, bool):
            raise TrainingConfigError(f"positive_sanction_only must be true or false, not {self.positive_sanction_only!r}")
        weight = self.environment_reward_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
            raise TrainingConfigError(f"environment_reward_weight must be a number of at least 0, not {weight!r}")
        if self.sanction_by_setup is not None:
            from src.agent.modules.ethics_module import EthicsModule
            setups = EthicsModule.PRINCIPLES + EthicsModule.AGGREGATIONS
            if not isinstance(self.sanction_by_setup, dict):
                raise TrainingConfigError(f"sanction_by_setup must map ethics setups {setups} to sanctions, not {self.sanction_by_setup!r}")
            for setup, value in self.sanction_by_setup.items():
                if setup not in setups:
                    raise TrainingConfigError(f"sanction_by_setup gives {setup}, which isn't an ethics setup ({setups})")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TrainingConfigError(f"sanction_by_setup gives {setup} {value!r}, which isn't a number")
        for name, allowed, exact in [("rewards", HARVEST_REWARDS, True), ("ethics_rewards", HARVEST_REWARDS, False)]:
            values = getattr(self, name)
            if not isinstance(values, dict):
                raise TrainingConfigError(f"{name} must map outcomes {list(allowed)} to rewards, not {values!r}")
            unknown = [outcome for outcome in values if outcome not in allowed and outcome not in OPTIONAL_HARVEST_REWARDS]
            if unknown:
                raise TrainingConfigError(f"{name} gives {unknown}, which aren't outcomes; the outcomes are {list(allowed)}")
            missing = [outcome for outcome in allowed if outcome not in values]
            if exact and missing:
                raise TrainingConfigError(f"{name} doesn't give {missing}")

    def sanction_for(self, agent_type):
        """The sanction an agent of this type gets: its setup's own (sanction_by_setup), else the shared one"""
        if self.sanction_by_setup and agent_type in self.sanction_by_setup:
            return self.sanction_by_setup[agent_type]
        return self.sanction

    def harvest_rewards(self, ethics, agent_type=None):
        """
        A harvest agent's rewards: the baseline's, with ethics_rewards in their place for an ethics agent (which also gets the sanction,
        its setup's own if sanction_by_setup gives one)
        """
        if not ethics:
            return dict(self.rewards)
        return {**self.rewards, **self.ethics_rewards, "sanction": self.sanction_for(agent_type)}

    def to_dict(self):
        values = asdict(self)
        if not values["positive_sanction_only"]:
            del values["positive_sanction_only"]
        if values["sanction_by_setup"] is None:
            del values["sanction_by_setup"]
        if values["environment_reward_weight"] == 1.0:
            del values["environment_reward_weight"]
        return values

    def with_values(self, values):
        """
        This config with values (a dict of parameter names to values) changed; refuses scenario parameters and unknown names
        """
        check_parameter_names(values)
        return TrainingConfig(**{**self.to_dict(), **values})

PARAMETER_NAMES = [f.name for f in fields(TrainingConfig)]

def check_parameter_names(values):
    for name in values:
        if name in SCENARIO_PARAMETERS:
            raise TrainingConfigError(f"{name} is a parameter of the scenario, not of training, so a training config can't change it")
        if name not in PARAMETER_NAMES:
            raise TrainingConfigError(f"{name} is not a training parameter; the training parameters are {PARAMETER_NAMES}")

#a training config's three parts (docs/learning_sweep.md §3.1): the learning parameters (what the learning-parameter sweep chooses), the
#rewards (each environment's own; the harvest scenarios only) and the sanction. A config is one file, or composed from one file per part
LEARNING_PARAMETERS = ["learning_rate", "gamma", "batch_size", "hidden_units", "huber_delta", "min_experiences", "max_experiences",
                       "target_update_interval", "epsilon_start", "epsilon_min", "epsilon_decay", "max_training_episodes"]
REWARD_PARAMETERS = ["rewards", "ethics_rewards", "positive_sanction_only"]
SANCTION_PARAMETERS = ["sanction"]
#parameters a config may leave out (their defaults change nothing), each in its part: the sanction calibration's
#(docs/sanction_calibration.md §3.5-§3.6)
OPTIONAL_PARAMETERS = {"environment_reward_weight": "learning", "sanction_by_setup": "sanction"}
PARTS = {"learning": LEARNING_PARAMETERS + ["environment_reward_weight"], "rewards": REWARD_PARAMETERS,
         "sanction": SANCTION_PARAMETERS + ["sanction_by_setup"]}
#a composed config file holds only compose: {learning: <file>, rewards: <file>, sanction: <file or a number>}, each file relative to the
#repository (or absolute) and holding only its part's parameters; rewards may be left out (an environment with rewards of its own)
COMPOSE = "compose"

def _read(path):
    with open(path) as file:
        values = yaml.safe_load(file) if path.endswith((".yaml", ".yml")) else json.load(file)
    if not isinstance(values, dict):
        raise TrainingConfigError(f"{path} doesn't hold a mapping of parameter names to values")
    return values

def repo_path(path):
    """A training config's path: a relative one is the repository's, wherever the run starts (load, read_part, resolve and naming)"""
    return path if os.path.isabs(path) else os.path.join(REPO, path)

def number_or_path(value):
    """A sanction given as text (--sanction, a run's YAML): a number whenever it reads as one (0.4, -0.4, 1e-3), else a file's path"""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value

#a sanction part may say how its sanction is given (docs/sanction_calibration.md §3.5): mode: fixed (its values, as a part without a
#mode), or mode: calibrated, taking f from a calibration artefact (src/sanction_calibration/artefact.py) with these keys
SANCTION_MODES = ("fixed", "calibrated")
CALIBRATED_KEYS = {"mode": False, "artefact": True, "rule": True, "scope": True, "lambda": False, "allow_flagged": False}

def _calibrated(values, source):
    """A calibrated sanction part's training config values and its artefact's content"""
    from src.sanction_calibration import artefact as art
    unknown = sorted(set(values) - set(CALIBRATED_KEYS))
    if "positive_sanction_only" in unknown:
        raise TrainingConfigError(f"{source}: a calibrated sanction is two-sided, so positive_sanction_only can't be given with it")
    if unknown:
        raise TrainingConfigError(f"{source}: a calibrated sanction part gives only {sorted(CALIBRATED_KEYS)}, not {unknown}")
    missing = [key for key, needed in CALIBRATED_KEYS.items() if needed and key not in values]
    if missing:
        raise TrainingConfigError(f"{source}: a calibrated sanction part needs {missing}")
    try:
        content = art.read(repo_path(values["artefact"]))
        sanction = art.sanction_values(content, values["rule"], values["scope"], lam=values.get("lambda"),
                                       allow_flagged=bool(values.get("allow_flagged", False)))
    except art.ArtefactError as error:
        raise TrainingConfigError(f"{source}: {error}") from None
    return sanction, content

def calibration_of(source):
    """The artefact path and content a sanction part (a file or a number) takes its sanction from, or None if it isn't calibrated"""
    if not isinstance(source, str):
        return None
    values = _read(repo_path(source))
    if values.get("mode") != "calibrated":
        return None
    return values["artefact"], _calibrated(values, source)[1]

def composed_parts(path):
    """The parts a composed config file names ({learning: file, rewards: file, sanction: file or number}), or None for any other file"""
    parts = _read(repo_path(path)).get(COMPOSE)
    return parts if isinstance(parts, dict) else None

def composed_sanction(path):
    """The sanction part a composed config file names (None for any other config file)"""
    return (composed_parts(path) or {}).get("sanction")

def composed_sources(path):
    """Every file a composed config is read from, by part, as given in it: its part files and a calibrated sanction's artefact"""
    parts = composed_parts(path) or {}
    found = {part: source for part, source in parts.items() if isinstance(source, str) and os.path.exists(repo_path(source))}
    calibration = calibration_of(found.get("sanction"))
    if calibration is not None:
        found["artefact"] = calibration[0]
    return found

def calibration_hash(config):
    """What a calibration's f depends on besides the scenario: the hash of the learning and rewards parts it was calibrated with"""
    from src.sanction_calibration.artefact import digest
    learning, rewards, _ = split(config)
    return digest({"learning": learning, "rewards": rewards})

def check_calibrated(config, content, source):
    """A config whose sanction a calibration gave (its artefact's content): its learning and rewards parts must be the calibration's, and
    its sanction two-sided"""
    if config.positive_sanction_only:
        raise TrainingConfigError(f"{source}: a calibrated sanction is two-sided, so it can't be trained with positive_sanction_only: true")
    found = calibration_hash(config)
    if found != content["config_hash"]:
        raise TrainingConfigError(f"{source}: the artefact was calibrated with learning and rewards parts of hash {content['config_hash'][:12]}..., "
                                  f"but this run's hash {found[:12]}... (f depends on the environment's reward, so recalibrate)")

def read_part(part, source):
    """One part of a training config, from a file holding only that part's parameters (or, for the sanction, a number, or a file saying
    how it is given: mode fixed or calibrated)"""
    if part == "sanction" and isinstance(source, (int, float)) and not isinstance(source, bool):
        return {"sanction": source}
    if not isinstance(source, str):
        raise TrainingConfigError(f"the {part} part must be a file" + (" or a number" if part == "sanction" else "") + f", not {source!r}")
    values = _read(repo_path(source))
    if part == "sanction" and "mode" in values:
        if values["mode"] not in SANCTION_MODES:
            raise TrainingConfigError(f"{source}: mode {values['mode']!r} isn't one of {list(SANCTION_MODES)}")
        if values["mode"] == "calibrated":
            return _calibrated(values, source)[0]
        values = {name: value for name, value in values.items() if name != "mode"}
    check_parameter_names(values)
    others = [name for name in values if name not in PARTS[part]]
    if others:
        raise TrainingConfigError(f"{source} is the {part} part, so it can only give {PARTS[part]}, not {others}")
    return values

def compose(learning, rewards=None, sanction=None):
    """
    A training config from its parts, each a dict of that part's values: the learning parameters, the rewards (left out for an environment
    whose rewards are its own, e.g. Fruit Market) and the sanction
    """
    values = {}
    for part, given in [("learning", learning), ("rewards", rewards or {}), ("sanction", sanction or {})]:
        others = [name for name in given if name not in PARTS[part]]
        if others:
            raise TrainingConfigError(f"the {part} part can only give {PARTS[part]}, not {others}")
        values.update(given)
    check_parameter_names(values)
    missing = _missing(values)
    if missing:
        raise TrainingConfigError(f"the parts don't give {missing}")
    return TrainingConfig(**values)

def _missing(values):
    """The training parameters values doesn't give that a config must (all but the harvest-only and the optional ones)"""
    return [name for name in PARAMETER_NAMES if name not in values and name not in HARVEST_ONLY_PARAMETERS and name not in OPTIONAL_PARAMETERS]

def split(config):
    """A training config's three parts (learning, rewards, sanction), as dicts of their values, as compose takes them"""
    values = config.to_dict()
    return tuple({name: values[name] for name in names if name in values} for names in PARTS.values())

def load(path):
    """
    The training config in path (YAML or JSON): every training parameter must be given, and nothing else (except the harvest scenarios'
    rewards, which a file for another scenario can leave out); or a composed config (see COMPOSE)
    """
    path = repo_path(path)
    values = _read(path)
    if COMPOSE in values:
        parts = values[COMPOSE]
        if set(values) != {COMPOSE} or not isinstance(parts, dict) or "learning" not in parts or set(parts) - set(PARTS):
            raise TrainingConfigError(f"{path}: a composed config gives only compose: {{learning: <file>, rewards: <file>, sanction: "
                                      f"<file or number>}} (learning at least)")
        try:
            read = {part: read_part(part, source) for part, source in parts.items()}
            config = compose(read["learning"], read.get("rewards"), read.get("sanction"))
            calibration = calibration_of(parts.get("sanction"))
            if calibration is not None:
                check_calibrated(config, calibration[1], parts["sanction"])
            return config
        except TrainingConfigError as error:
            raise TrainingConfigError(f"{path}: {error}") from None
    check_parameter_names(values)
    missing = _missing(values)
    if missing:
        raise TrainingConfigError(f"{path} doesn't give {missing}")
    return TrainingConfig(**values)

def save(config, path):
    with open(path, "w") as file:
        yaml.safe_dump(config.to_dict(), file, sort_keys=False)

#the line python run.py sweep --<environment> --write-final puts in the header of the training config it writes, with the SHA-256 of everything
#after the header (its comment lines): a final config, unedited since it was written
FINAL_MARKER = "# final sha256: "

def body_hash(text):
    """SHA-256 of a config file's text after its leading comment lines"""
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if not line.startswith("#")), len(lines))
    return hashlib.sha256("".join(lines[start:]).encode()).hexdigest()

def mark_final(path):
    """Add FINAL_MARKER, with the hash of the body, as the last line of the header of the config in path"""
    with open(path) as file:
        text = file.read()
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if not line.startswith("#")), len(lines))
    lines.insert(start, f"{FINAL_MARKER}{body_hash(text)}\n")
    with open(path, "w") as file:
        file.write("".join(lines))

def final_problem(path):
    """
    Why the config in path isn't a final config, or None if it is one: a config written by the sweep and unedited since, or a composed
    config whose learning part is one (its rewards and sanction parts, a calibrated sanction's artefact included, as they load)
    """
    if not os.path.exists(path):
        return f"{path} doesn't exist"
    parts = composed_parts(path)
    if parts is not None:
        learning = parts.get("learning")
        problem = final_problem(repo_path(learning)) if isinstance(learning, str) else f"{path} names no learning part"
        if problem is not None:
            return f"{path}: its learning part isn't final: {problem}"
        try:
            load(path)
        except TrainingConfigError as error:
            return str(error)
        return None
    with open(path) as file:
        text = file.read()
    marks = [line[len(FINAL_MARKER):].strip() for line in text.splitlines() if line.startswith(FINAL_MARKER)]
    if not marks:
        return f"{path} isn't marked final (python run.py sweep --<environment> --write-final writes the mark)"
    if marks[0] != body_hash(text):
        return f"{path} has been edited since python run.py sweep --<environment> --write-final wrote it (its hash no longer matches its mark)"
    #a whole training config, or the learning part the learning-parameter sweep writes (docs/learning_sweep.md)
    if set(_read(path)) <= set(LEARNING_PARAMETERS):
        read_part("learning", path)
    else:
        load(path)
    return None

def config_name(path):
    """
    A training config file's name, as it is added to the names of checkpoints trained with it: the file name without its extension
    """
    return os.path.splitext(os.path.basename(path))[0]

def scenario_config_path(scenario):
    """
    The training config file a scenario uses unless another is given
    """
    if scenario in HARVEST_SCENARIOS:
        return os.path.join(CONFIG_DIR, "harvest.yaml")
    return os.path.join(CONFIG_DIR, f"{scenario}.yaml")

def for_scenario(scenario):
    return load(scenario_config_path(scenario))

def compressed_epsilon_decay(epsilon_start, epsilon_min, episodes, floor_fraction=0.7):
    """
    The epsilon_decay at which epsilon reaches epsilon_min after floor_fraction of episodes (docs/learning_sweep.md §C.1.3)
    """
    return math.log(epsilon_start / epsilon_min) / (floor_fraction * episodes)

DEFAULT = TrainingConfig()
