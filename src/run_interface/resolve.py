"""
From what a run is given to one RunConfig, with every problem found at once.

    resolution = resolve("train", flags={"scenario": "allotment", "groups": "2"}, file_values=None, preset=None, ask=None)
    resolution.config, resolution.sources, resolution.problems, resolution.warnings

Each field's value comes from the first that gives it: flags > the --config YAML file > an answer (ask, interactive only) > the preset >
the field's default. A test run's days, players and training config come from its checkpoint unless given, and a given one that
differs from the checkpoint's is a problem. Every problem (a field's value, a field given that doesn't apply, a scenario's rule, a mode
rule, the training config, the checkpoint) is collected; nothing stops at the first. A seed reserved for another purpose is a problem
for the experiment runner and the sweeps, a warning for a direct run (purpose adhoc).
"""
import hashlib
import os
from dataclasses import dataclass, field

import yaml

from . import scenarios, seeds
from .config import (CheckpointRef, EpisodeConfig, FolderConfig, OutputConfig, RunConfig, ScenarioConfig, SeedConfig, SocietyConfig,
                     TestOptions, TrainingConfigRef, TrainingOptions, DEFAULT_SEED, DEFAULT_TEST_SEED)
from .scenarios.fields import Field

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCES = ("flag", "file", "answer", "preset", "checkpoint", "default")
TEST_EPISODES = 1000
#run.py's PAPER_DEFAULTS: the paper's settings, as pressing enter at each prompt gives them
PRESETS = {"paper": {"train": {"scenario": "basic", "seasons": False, "days": 200, "society_mix": "homogeneous", "agent_types": "all",
                               "num_agents": 4, "groups": 2, "layout": "split", "write_data": True},
                     "test": {"scenario": "colours", "seasons": False, "checkpoint": "200_days", "society_mix": "homogeneous",
                              "agent_types": "all", "num_agents": 4, "groups": 2, "layout": "split", "write_data": True, "norms": True,
                              "norms_module": "rule_based", "render": False}}}


def _melting_pot(values):
    """The Melting Pot scenario values are for (src/melting_pot/scenario.py), or None"""
    from src.melting_pot.scenario import is_melting_pot
    name = values.get("scenario")
    scenario = scenarios.SCENARIOS.get(name) if name else None
    return scenario if is_melting_pot(scenario) else None


def _test_episodes(values):
    melting_pot = _melting_pot(values)
    return melting_pot.TEST_EPISODES if melting_pot else TEST_EPISODES


#the run's own fields (every scenario's), in the order they are asked: the scenario's fields follow scenario
RUN_FIELDS = [
    Field("scenario", "str", None, choices=tuple(scenarios.SCENARIOS), part="scenario", key="name", help="the scenario",
          prompt="Scenario"),
    Field("checkpoint", "str", None, modes=("test",), part="checkpoint", key="value",
          help="what is tested: a run's folder, a trained checkpoint's name, a folder, or an archived run (200_days, 50_days)",
          prompt="Checkpoint to test"),
    Field("seed", "int", DEFAULT_SEED, part="seeds", key="training",
          help="the training seed (a test run's: the seed its agents were trained with)", prompt="Training seed"),
    Field("test_seed", "int", DEFAULT_TEST_SEED, modes=("test",), part="seeds", key="test",
          help="the seed a test run's environment is reseeded from every episode", prompt="Test seed"),
    Field("purpose", "str", seeds.ADHOC, choices=(seeds.ADHOC, "final", "reward_trials", "sweeps", "reference", "calibration", "norms_pilot"), part="seeds",
          help="what the run is for (configs/seeds.yaml): a seed reserved for another purpose is refused (a direct run: warned)"),
    Field("test_episodes", "int", _test_episodes, minimum=1, modes=("test",), part="episodes",
          help="episodes in a test run", prompt="Test episodes"),
    Field("training_config", "str", None, part="training", key="path",
          help="a training config file (a test: the one its checkpoint was trained with, if given)"),
    Field("learning", "str", None, part="training", help="the training config's learning part (with --rewards, --sanction)"),
    Field("rewards", "str", None, part="training", help="the training config's rewards part"),
    Field("sanction", "str", None, part="training", help="the training config's sanction part: a file, or a number"),
    Field("write_data", "bool", True, part="outputs", help="write the run's reports", prompt="Write data"),
    Field("norms", "bool", True, modes=("test",), part="outputs", help="write the emerged norms", prompt="Write norms"),
    Field("norms_module", "str", "rule_based", choices=("rule_based", "bayesian"), modes=("test",), part="outputs",
          applies=lambda v: v.get("norms", True), help="the norms module", prompt="Norms module"),
    Field("render", "bool", False, modes=("test",), part="outputs", help="render the run", prompt="Render"),
    Field("log", "str", None, part="outputs", key="wandb_project", help="log to this Weights & Biases project"),
    Field("output_root", "str", None, part="folder", help="make the run's own folder in <output_root>/<experiment>/..."),
    Field("experiment", "str", "default", part="folder", help="the first folder under --output-root"),
    Field("run_folder", "str", None, part="folder", help="the run's own folder, named outright (checkpoint/ and reports/ in it)"),
    Field("checkpoint_every", "int", 1, minimum=1, modes=("train",), part="training_options",
          help="episodes between training checkpoints (and at the end)"),
    Field("until_converged", "bool", False, modes=("train",), part="training_options",
          help="train on at the exploration floor until learning has converged (src/convergence.py)"),
    Field("convergence_max_episodes", "int", 10000, minimum=1, modes=("train",), part="training_options",
          applies=lambda v: v.get("until_converged"), help="with --until-converged: stop at this episode, converged or not"),
    #asked only when a stopped run is found (as the run starts), not with the other fields
    Field("continue_run", "bool", None, modes=("train",), part="training_options",
          help="continue a stopped training run whose checkpoint is outside a run folder"),
    Field("num_threads", "int", None, minimum=1, part="threads", help="TensorFlow's threads, so runs can share a machine"),
    #a sanction calibration's rollouts (docs/sanction_calibration.md §3.4)
    Field("test_epsilon", "float", 0.0, minimum=0.0, maximum=1.0, modes=("test",), part="test_options",
          help="agents act epsilon-greedily with this epsilon (1: a random society)"),
    Field("random_actions", "str", "uniform", choices=("uniform", "by_type"), modes=("test",), part="test_options",
          help="how a random action is drawn: any allowed action, or an action type and then an action of it"),
    Field("observe_sanctions", "bool", False, modes=("test",), part="test_options",
          help="record the unit sanction every ethics setup would give at every agent-step (reports/sanction_observations_*.npz)"),
    Field("agent_report", "bool", True, modes=("test",), part="test_options", applies=lambda v: _melting_pot(v) is not None,
          help="Melting Pot scenarios: write the agent report (fm_agent_reports_*.csv, ch_agent_reports_*.csv)"),
    #the norms analysis's pilot (docs/norms_analysis.md, Step 1)
    Field("log_steps", "bool", False, modes=("test",), part="test_options",
          help="write every living agent's observation, well-being and action label at every step (reports/step_log_*.csv.gz)"),
    #the norms analysis's final and sensitivity runs (docs/norms_analysis.md, Running the experiments)
    Field("norms_config", "str", None, modes=("test",), part="test_options",
          applies=lambda v: v.get("norms", True) and v.get("norms_module", "rule_based") == "rule_based",
          help="the rule-based norms' settings: a norms config file (configs/norms/, src/norms_config.py)"),
]
RUN_FIELD_NAMES = {f.name for f in RUN_FIELDS}
#old flags' names, still accepted, and the new field each stands for
ALIASES = {"agent_type": "agent_types"}


@dataclass
class Resolution:
    config: RunConfig = None
    values: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def every_field():
    """Every field any run may be given (the run's own, then each scenario's, by name), for building flags"""
    found = {f.name: f for f in RUN_FIELDS}
    for scenario in scenarios.SCENARIOS.values():
        for f in scenario.fields:
            found.setdefault(f.name, f)
    return found


def flatten(nested):
    """A RunConfig's YAML form (its parts as mappings) as field values, by name (each part's key as its scenario's field calls it)"""
    paths = {}
    name = ((nested or {}).get("scenario") or {}).get("name")
    own = scenarios.get(name).fields if name in scenarios.SCENARIOS else []
    for f in [*RUN_FIELDS, *own, *every_field().values()]:
        paths.setdefault(f.path, f.name)
    values = {}
    for part, content in (nested or {}).items():
        if part == "mode":
            values["mode"] = content
        elif part == "threads":
            values["num_threads"] = content
        elif part == "scenario":
            values["scenario"] = content.get("name")
            for key, value in (content.get("fields") or {}).items():
                values[key] = value
        elif isinstance(content, dict):
            for key, value in content.items():
                if key == "hashes":
                    continue
                name = paths.get((part, key))
                if name is None:
                    raise ValueError(f"{part}.{key} isn't a run's field")
                values[name] = value
    return values


def _hash(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _repo(path):
    from src import training_config as tc
    return tc.repo_path(path)


def resolve(mode, flags=None, file_values=None, preset=None, ask=None):
    """The RunConfig of a run (mode train or test) from its flags, its --config file's values (flatten), a preset's name and, interactively,
    ask(field, values) for a field none of them gives (None: non-interactive)"""
    flags = {ALIASES.get(k, k): v for k, v in (flags or {}).items() if v is not None}
    #a file is a RunConfig's YAML, which has every part's keys: one left at nothing gives nothing
    file_values = {k: v for k, v in (file_values or {}).items() if v is not None}
    if file_values.get("mode") not in (None, mode):
        return Resolution(problems=[f"the --config file is a {file_values['mode']} run, not {mode}"])
    file_values.pop("mode", None)
    presets = PRESETS.get(preset, {}).get(mode, {}) if preset else {}
    r = Resolution()
    if preset and preset not in PRESETS:
        r.problems.append(f"--preset {preset}: no such preset (they are {sorted(PRESETS)})")

    def take(f, values):
        for source, given in (("flag", flags), ("file", file_values)):
            if f.name in given:
                return source, given[f.name]
        if ask is not None and f.prompt:
            #the value enter takes: the preset's, else the field's default
            answer = ask(f, values, presets.get(f.name, f.default_for(values)))
            if answer is not None:
                return "answer", answer
        if f.name in presets:
            return "preset", presets[f.name]
        return "default", f.default_for(values)

    def settle(f, values):
        if not f.applies_to(values, mode):
            return
        source, raw = take(f, values)
        if raw is None:
            values[f.name], r.sources[f.name] = None, source
            return
        try:
            value = f.parse(raw)
        except ValueError as error:
            r.problems.append(str(error))
            return
        problem = f.problem(value, values)
        if problem:
            r.problems.append(problem)
        values[f.name], r.sources[f.name] = value, source

    values = {}
    for f in RUN_FIELDS:
        settle(f, values)
        if f.name == "scenario":
            #the scenario's own fields follow it
            if values.get("scenario") is None:
                r.problems.append("--scenario: needed (" + ", ".join(scenarios.SCENARIOS) + ")")
                break
            scenario = scenarios.get(values["scenario"])
            if mode == "test":
                #a preset's checkpoint too, when nothing will be asked (an answer could name another)
                _from_checkpoint(r, scenario, flags, file_values, values, presets.get("checkpoint") if ask is None else None)
            for scenario_field in scenario.fields:
                if scenario_field.name not in values:
                    settle(scenario_field, values)
    given = set(flags) | set(file_values)
    known = set(every_field())
    for name in sorted(given - known):
        r.problems.append(f"--{name.replace('_', '-')}: not a field of any run; see python run.py describe")
    if values.get("scenario") in scenarios.SCENARIOS:
        scenario = scenarios.get(values["scenario"])
        own = {f.name for f in scenario.fields}
        for name in sorted((given & known) - own - RUN_FIELD_NAMES):
            if name not in flags and file_values.get(name) == every_field()[name].default_for(values):
                continue
            owners = [f"{s.name}'s" for s in scenarios.SCENARIOS.values() if name in {f.name for f in s.fields}]
            r.problems.append(f"--{name.replace('_', '-')}: not a condition of {scenario.name}" + (f" (it is {' and '.join(owners)})" if owners else ""))
        for name in sorted(given & (own | RUN_FIELD_NAMES)):
            f = every_field()[name] if name in RUN_FIELD_NAMES else scenario.field(name)
            if r.sources.get(name) == "checkpoint":
                #a test runs at its checkpoint's days (Fruit Market: its steps, players ...): a value given is only a problem if it differs
                _check_against_checkpoint(r, f, flags.get(name, file_values.get(name)), values[name])
                continue
            #a file's value for a field that doesn't apply is only a problem when it isn't the field's default (a RunConfig's YAML
            #has every key, e.g. a training run's the test seed)
            if not f.applies_to(values, mode) and (name in flags or file_values.get(name) != f.default_for(values)):
                r.problems.append(f"{f.flag}: not a condition of {scenario.name} {mode} runs" + ("" if mode in f.modes else f" (only {', '.join(f.modes)})"))
        r.problems += scenario.rules({k: v for k, v in values.items() if k in own}, mode)
    r.problems += _mode_rules(mode, values)
    _training_config(r, mode, values)
    found = seeds.problems([values["seed"]] if values.get("seed") is not None else [], values.get("test_seed") if mode == "test" else None,
                           values.get("purpose", seeds.ADHOC))
    (r.warnings if values.get("purpose", seeds.ADHOC) == seeds.ADHOC else r.problems).extend(found)
    r.values = values
    if not r.problems:
        r.config = build(mode, values)
    return r


def _mode_rules(mode, values):
    problems = []
    if mode == "train" and values.get("until_converged") and values.get("write_data") is False:
        problems.append("--until-converged: needs the run's data written (convergence is assessed from its episode report); drop --write-data n")
    if values.get("output_root") and values.get("run_folder"):
        problems.append("--run-folder and --output-root: give one (the run folder is named outright, or made under the output root)")
    if values.get("norms_config"):
        #read now, so a missing file, an unknown setting or an artefact with another hash is found before anything runs
        from src import norms_config
        try:
            norms_config.load(values["norms_config"]).record()
        except (OSError, ValueError) as error:
            problems.append(f"--norms-config {values['norms_config']}: {error}")
    return problems


def _check_against_checkpoint(r, f, given, recorded):
    """A test's value for a setting its checkpoint gives: a problem only if it differs from the checkpoint's"""
    try:
        same = f.parse(given) == recorded
    except ValueError:
        same = False
    if not same:
        r.problems.append(f"{f.flag} {given}: the checkpoint was trained with {recorded}, and a test runs at its checkpoint's")


def _checkpoint_agents(r, scenario, flags, file_values, root):
    """
    The number of agents a test's checkpoint is read for (its <n>_agents folder): the one given (harvest's --num-agents, Fruit Market's
    --players), else the only one the checkpoint has, else the default's if the checkpoint has it. A number the checkpoint hasn't, or
    several to choose from with none given, is a problem (None)
    """
    counts = sorted(int(name.split("_")[0]) for name in os.listdir(root) if name.endswith("_agents") and name.split("_")[0].isdigit()) \
        if os.path.isdir(root) else []
    name = "num_agents" if "num_agents" in {f.name for f in scenario.fields} else "players"
    f = scenario.field(name)
    given = flags.get(name, file_values.get(name))
    if given is not None:
        try:
            agents = f.parse(given)
        except ValueError as error:
            r.problems.append(str(error))
            return None
        if agents not in counts:
            r.problems.append(f"{f.flag} {given}: the checkpoint has no {agents}_agents" +
                              (f" (it has {', '.join(f'{n}_agents' for n in counts)})" if counts else ""))
            return None
        return agents
    if len(counts) == 1:
        return counts[0]
    if f.default in counts:
        return f.default
    if counts:
        r.problems.append(f"{f.flag}: the checkpoint has " + ", ".join(f"{n}_agents" for n in counts) + "; give one")
    return None


def _from_checkpoint(r, scenario, flags, file_values, values, preset_checkpoint=None):
    """A test run's settings from its checkpoint (days, number of agents, a Melting Pot scenario's settings, its training config), unless
    given"""
    from src.checkpoints import checkpoint_in_run_folder, checkpoint_max_days, recorded_settings, resolve_checkpoint
    from src.melting_pot.scenario import is_melting_pot
    value = flags.get("checkpoint", file_values.get("checkpoint", preset_checkpoint))
    if value is None:
        return
    try:
        root = checkpoint_in_run_folder(value) or resolve_checkpoint(value)
    except SystemExit as error:
        r.problems.append(f"--checkpoint {value}: {error}")
        return
    if root is None:
        r.problems.append(f"--checkpoint {value}: not a run's folder, a trained checkpoint, a folder or an archived run")
        return
    agents = _checkpoint_agents(r, scenario, flags, file_values, root)
    if agents is not None and "num_agents" in {f.name for f in scenario.fields} and "num_agents" not in flags and \
            "num_agents" not in file_values:
        #harvest: the number of agents the checkpoint was trained with (not the field's default, nor asked)
        values["num_agents"], r.sources["num_agents"] = agents, "checkpoint"
    settings = recorded_settings(os.path.join(root, f"{agents}_agents", "")) if agents else {}
    values["_checkpoint_path"] = os.path.join(root, f"{agents}_agents", "")
    values["_checkpoint_settings"] = settings
    melting_pot = scenario if is_melting_pot(scenario) else None
    if melting_pot and settings:
        for name, value in melting_pot.fields_from_settings(settings).items():
            values[name], r.sources[name] = value, "checkpoint"
    elif "max_days" in settings:
        values["days"], r.sources["days"] = settings["max_days"], "checkpoint"
    elif not melting_pot:
        #a checkpoint without recorded settings (the paper's archived 200_days, 50_days): its days are in its name
        days = checkpoint_max_days(value, root)
        if days is not None:
            values["days"], r.sources["days"] = days, "checkpoint"


def _training_config(r, mode, values):
    """The training config: one file, or its parts; loaded to check it, with each file's hash. A test's must be its checkpoint's"""
    from src import training_config as tc
    parts = {k: values.get(k) for k in ("learning", "rewards", "sanction")}
    path = values.get("training_config")
    if path and any(parts.values()):
        r.problems.append("--training-config and --learning/--rewards/--sanction: give one file, or the parts")
        return
    try:
        if path:
            config = tc.load(_repo(path))
            values["_hashes"] = {path: _hash(_repo(path))}
        elif any(parts.values()):
            if not parts["learning"]:
                r.problems.append("--rewards/--sanction need --learning (a training config's parts: learning, rewards, sanction)")
                return
            sanction = tc.number_or_path(parts["sanction"])
            config = tc.compose(tc.read_part("learning", parts["learning"]),
                                tc.read_part("rewards", parts["rewards"]) if parts["rewards"] else None,
                                tc.read_part("sanction", sanction) if sanction is not None else None)
            values["_hashes"] = {p: _hash(_repo(p)) for p in (parts["learning"], parts["rewards"], parts["sanction"]) if isinstance(p, str)
                                 and os.path.exists(_repo(p))}
        else:
            config = None
    except (tc.TrainingConfigError, OSError, ValueError) as error:
        r.problems.append(f"training config: {error}")
        return
    if config is not None:
        _calibrated_sanction(r, mode, values, config, tc.number_or_path(parts["sanction"]) if not path else tc.composed_sanction(_repo(path)))
    if mode == "test" and config is not None:
        recorded = (values.get("_checkpoint_settings") or {}).get("training_config")
        trained_with = tc.TrainingConfig(**recorded) if recorded is not None else tc.DEFAULT
        if values.get("_checkpoint_settings") is not None and config != trained_with:
            r.problems.append("the training config given isn't the one the checkpoint was trained with (its settings.json)")


def _calibrated_sanction(r, mode, values, config, sanction):
    """
    A sanction a calibration gave (docs/sanction_calibration.md §3.5): the learning and rewards parts must be the ones it was
    calibrated with; a training run must be in the scenario it was calibrated in (a test runs its checkpoint in any scenario); and the
    artefact's hash is recorded with the training config's files
    """
    from src import training_config as tc
    from src.sanction_calibration import artefact
    try:
        calibration = tc.calibration_of(sanction)
    except (tc.TrainingConfigError, OSError) as error:
        r.problems.append(f"training config: {error}")
        return
    if calibration is None:
        return
    path, content = calibration
    try:
        tc.check_calibrated(config, content, sanction)
    except tc.TrainingConfigError as error:
        r.problems.append(f"training config: {error}")
    recorded = content["scenario"]
    if not isinstance(recorded, dict) or artefact.scenario_hash(recorded) != content["scenario_hash"]:
        r.problems.append(f"training config: {path}'s scenario doesn't match its scenario_hash (the artefact was changed by hand)")
    elif mode == "train":
        differ = [f"{name} {values.get(name)!r} (calibrated with {value!r})" for name, value in sorted(recorded.items())
                  if values.get(name) != value]
        if differ:
            r.problems.append(f"training config: {path} was calibrated in another scenario: " + ", ".join(differ))
    values["_hashes"] = {**values.get("_hashes", {}), path: _hash(_repo(path))}


def read_run_file(path):
    """
    A run's --config: its mode and field values, from a RunConfig in YAML, or from a run that has run (its folder, or its run.json,
    which records its RunConfig under run_config)
    """
    if os.path.isdir(path):
        path = os.path.join(path, "run.json")
    with open(path) as file:
        nested = yaml.safe_load(file) or {}
    if os.path.basename(path) == "run.json":
        #src/run_record.py keeps what the run was given under configuration
        nested = (nested.get("configuration") or {}).get("run_config")
        if nested is None:
            raise SystemExit(f"{path} was recorded before runs recorded their RunConfig: it can't be run again with --config")
    return nested.get("mode"), flatten(nested)


def validate_file(path):
    """
    Every problem with a run file (a RunConfig's YAML), an experiment file or a sweep file, without running anything (python run.py
    validate). Returns (kind, problems, warnings)
    """
    with open(path) as file:
        raw = yaml.safe_load(file) or {}
    if not isinstance(raw, dict):
        return "unknown", [f"{path} doesn't hold a mapping"], []
    try:
        if "kind" in raw and raw["kind"] == "final_training":
            from src import final_runs
            final_runs.load(path)
            return "final experiment", [], []
        if "environment" in raw:
            from src.sweep.engine import spec
            spec.load(path)
            return "learning-parameter sweep", [], []
        if "train" in raw and "name" in raw:
            from src import experiments
            experiments.plan(experiments.load_experiment(path))
            return "experiment", [], []
    except Exception as error:
        return "file", [str(error)], []
    try:
        mode, values = read_run_file(path)
    except ValueError as error:
        return "run", [str(error)], []
    if mode not in ("train", "test"):
        return "run", [f"{path}: mode must be train or test, not {mode!r}"], []
    resolution = resolve(mode, file_values=values)
    return "run", resolution.problems, resolution.warnings


def build(mode, values):
    """The RunConfig of resolved field values"""
    scenario = scenarios.get(values["scenario"])
    own = {f.name: f for f in scenario.fields}
    parts = {"scenario": {}, "society": {}, "seeds": {}, "episodes": {}, "training": {}, "checkpoint": {}, "outputs": {}, "folder": {},
             "training_options": {}, "test_options": {}}
    threads = None
    for name, value in values.items():
        if name.startswith("_") or value is None:
            continue
        f = own.get(name) or next((g for g in RUN_FIELDS if g.name == name), None)
        if f is None:
            continue
        part, key = f.path
        if part == "threads":
            threads = value
        elif part == "scenario" and key == "name":
            continue
        else:
            parts[part][key] = value
    kinds = {"society": SocietyConfig, "seeds": SeedConfig, "episodes": EpisodeConfig, "training": TrainingConfigRef,
             "outputs": OutputConfig, "folder": FolderConfig, "training_options": TrainingOptions}
    built = {name: kind(**parts[name]) for name, kind in kinds.items()}
    if values.get("_hashes"):
        built["training"] = TrainingConfigRef(**{**parts["training"], "hashes": values["_hashes"]})
    #only when some option isn't its default, so every other run's RunConfig (and run.json) is as before
    test_options = TestOptions(**parts["test_options"])
    return RunConfig(mode=mode, scenario=ScenarioConfig(scenario.name, parts["scenario"]), checkpoint=(CheckpointRef(**parts["checkpoint"])
                     if parts["checkpoint"] else None), threads=threads, test_options=None if test_options == TestOptions() else test_options,
                     **built)
