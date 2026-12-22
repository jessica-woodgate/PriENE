"""
The final experiments: every society type trained with fixed seeds on one fixed, final training config, then tested, all set by one
experiment file (e.g. configs/experiments/harvest_final.yaml), frozen before any run starts. See docs/final_training.md.

    python run.py experiments <file> --freeze          # validate, copy the files once, record commit and machine, write manifest.json
    python run.py experiments <file> --refreeze REASON # move to the current commit, keeping the runs (only for code changes that leave
                                                       # every reference output hash unchanged; the earlier commit is kept)
    python run.py experiments <file> --amend-tests REASON # change only the test settings, before any test run has started
    python run.py experiments <file> --preflight       # check determinism and exact continuation, and time the runs (scratch folder)
    python run.py experiments <file> --max-workers 8   # run the manifest locally (training, then, once verified, testing)
    python run.py experiments <file> --job-scripts     # one Slurm script per society, in jobs/ (Isambard)
    python run.py experiments <file> --status          # status.md, from the run folders only
    python run.py experiments <file> --verify          # after training: check every run, record checksums, mark training complete

The experiment folder, <output_root>/<name>/:
    README.md, run.yaml (the frozen experiment file), training_config.yaml (the frozen training config), manifest.json, status.md
    train/<society>/seed_<s>/                       run.json, status.json, run.log, checkpoint/, reports/
    test/<condition>/<society>/train_seed_<s>/      the same, for each test condition
    analysis/, jobs/ (job scripts, and their logs in jobs/logs/)
Paths in the manifest are relative to the experiment folder, and each run's command is written with {python}, {repo} and {experiment}
standing for the Python, the repository and the experiment folder of whichever machine runs it, so the folder can be copied between
machines and still be resumed, verified and analysed.

An experiment file:
    kind: final_training
    name: harvest_final                 # <environment>_<purpose>: the folder is <output_root>/harvest/<name>/; a changed experiment is a
                                        # new name, never an edited frozen one (but see --relocate)
    output_root: runs                   # relative to the repository, or absolute
    training_config: configs/training/harvest_final.yaml   # marked final by python run.py sweep --harvest --write-final, or a composed
                                        # config whose learning part is (its sanction part may be calibrated); frozen as the whole config
    train: {scenario: basic, seasons: n, days: 200, num_agents: 4, society_mix: homogeneous}
    societies: [baseline, utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto]
    seeds: [1, 2, 3, 4, 5]              # the only seeds allowed (the sweep's and the reward trials' tuning seeds are refused)
    until_converged: true
    convergence_max_episodes: 10000
    checkpoint_every: 10
    num_threads: 1
    test_seed: 4000
    test_episodes: 1000
    norms: y
    norms_module: rule_based
    tests:                              # each trained society (society x seed) is tested in each
      - {scenario: colours, seasons: n}
      - {scenario: allotment, seasons: y, season_length: 25, groups: 2}

A Melting Pot scenario's experiment (fruit_market, commons_harvest; e.g. configs/experiments/fruit_market_final.yaml) is the same, but:
    train: {scenario: fruit_market, steps: 1000, players: 16, grappling: true, well_being: need, sanction_mode: attributed,
            observation: global, society_mix: homogeneous}   # the substrate's defaults, exactly as its sweep plug-in trains with
    tests:                              # one condition: a test takes its settings from the checkpoint
      - {scenario: fruit_market}
Its preflight can't compare two runs' outputs (Melting Pot isn't reproducible from its seed, B31, docs/fruit_market_design.md §2.10).

Optionally, a society's training runs are reused from an earlier folder instead of trained (docs/final_training.md §1):
    reuse:
      baseline: runs/fruit_market/fruit_market_calibration/train/baseline   # holds seed_1 ... seed_5, each a complete, finished run
Freezing checks each against the experiment (settings, seed, stopping rule, training config: for baseline, whose agents receive no
sanction, the sanction may differ) and copies it into train/<society>/seed_<s>/, recording where from and its commit; such runs are
never trained here, and verify accepts their own commit.
"""
import datetime
import glob
import hashlib
import io
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
import yaml
from . import freezing
from . import process_pool
from .run_interface import seeds
from . import training_config as tc
from .convergence import CONVERGENCE_PREFIX, training_finished
from .freezing import CODE_PATHS, sha256  # noqa: F401 (CODE_PATHS: the code a frozen experiment refuses changes to)
from .run_record import (LOG_FILE, STATUS_FILE, last_activity, machine, package_versions, read_run_record, read_status, _read_json,
                         _write_json)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIND = "final_training"
#the environments with final experiments: harvest, in its own scenarios, and the Melting Pot scenarios, each in its substrate's
#defaults (its sweep plug-in's training_settings, src/sweep/environments/). ENVIRONMENT is harvest's, the default (src/norms_test.py)
ENVIRONMENT = "harvest"
MELTING_POT = ["fruit_market", "commons_harvest"]
#each environment's model episode reports' prefix (src/convergence.py REPORT_PREFIXES)
REPORT_PREFIX = {"harvest": "", "fruit_market": "fm_", "commons_harvest": "ch_"}
AGENT_TYPES = ["baseline", "utilitarian", "maximin", "egalitarian", "average", "majoritarian", "optimist", "veto"]
SCENARIOS = ["basic", "colours", "capabilities", "allotment"]
#the training config's parameters a reused society's runs may differ in: baseline agents receive no sanction
UNUSED_BY = {"baseline": {"sanction", "sanction_by_setup"}}
#from the seed registry (configs/seeds.yaml): the final experiments' training seeds; the seeds used to tune what they run with (the
#reward trials' and the sweeps' training seeds); and the test seeds of the reward trials and reference outputs (1000), the reward
#ablation's validation (2000) and the sweeps' validation (3000)
SEEDS = seeds.training_seeds("final")
TUNING_SEEDS = seeds.reserved_training(excluding=("final",))
TUNING_TEST_SEEDS = seeds.reserved_test(excluding=("final",))
KEYS = {"kind", "name", "output_root", "training_config", "train", "societies", "seeds", "until_converged", "convergence_max_episodes",
        "checkpoint_every", "num_threads", "test_seed", "test_episodes", "norms", "norms_module", "tests"}
OPTIONAL_KEYS = {"reuse"}
TRAIN_KEYS = {"scenario", "seasons", "season_length", "days", "num_agents", "society_mix"}
TEST_KEYS = {"scenario", "seasons", "season_length", "groups"}
NUM_AGENTS = [2, 4, 6, 20, 50, 100]
NORMS_MODULES = ["rule_based", "bayesian"]
MANIFEST = "manifest.json"
FROZEN_EXPERIMENT = "run.yaml"
FROZEN_CONFIG = "training_config.yaml"
#every agent's saved networks, in its checkpoint folder
NETWORKS = ["q_model_variables.keras", "target_model_variables.keras"]
#the preflight's episodes a run: a Melting Pot episode (16,000 agent-steps in Fruit Market) takes about 30 s
PREFLIGHT_EPISODES = 40
PREFLIGHT_EPISODES_MELTING_POT = 10
MAX_JOB_HOURS = process_pool.MAX_JOB_HOURS
STOPPED_EXIT_CODE = process_pool.STOPPED_EXIT_CODE


class FinalRunError(ValueError):
    pass


# --- the experiment file ---

def is_final_experiment(path):
    with open(path) as file:
        experiment = yaml.safe_load(file)
    return isinstance(experiment, dict) and experiment.get("kind") == KIND


def _yes(value):
    return value in ["y", True, "yes"]


def load(path):
    """The experiment file in path, validated (FinalRunError says why not)"""
    with open(path) as file:
        experiment = yaml.safe_load(file)
    if not isinstance(experiment, dict) or experiment.get("kind") != KIND:
        raise FinalRunError(f"{path} isn't a final experiment file (kind: {KIND})")
    missing, unknown = KEYS - set(experiment), set(experiment) - KEYS - OPTIONAL_KEYS
    if missing or unknown:
        raise FinalRunError(f"{path}: " + "; ".join(([f"missing {sorted(missing)}"] if missing else []) +
                                                     ([f"unknown settings {sorted(unknown)}"] if unknown else [])))
    seeds = experiment["seeds"]
    if sorted(seeds) != SEEDS or len(seeds) != len(SEEDS):
        tuning = sorted(set(seeds) & TUNING_SEEDS)
        raise FinalRunError(f"seeds {seeds}: the final experiments train with seeds {SEEDS} only" +
                            (f" ({tuning} were used for tuning)" if tuning else ""))
    if experiment["test_seed"] in TUNING_TEST_SEEDS:
        raise FinalRunError(f"test seed {experiment['test_seed']} was used for tuning ({sorted(TUNING_TEST_SEEDS)} were); the final "
                            "experiments' is 4000")
    unknown_societies = set(experiment["societies"]) - set(AGENT_TYPES)
    if unknown_societies or len(set(experiment["societies"])) != len(experiment["societies"]):
        raise FinalRunError(f"societies {experiment['societies']}: each must be one of {AGENT_TYPES}, once")
    train = experiment["train"]
    environment = environment_of(train)
    experiment["environment"] = environment
    if environment == "harvest":
        _check_harvest(experiment)
    else:
        _check_melting_pot(experiment, environment)
    names = [test_condition(test) for test in experiment["tests"]]
    if len(set(names)) != len(names):
        raise FinalRunError(f"tests repeat a condition: {names}")
    for key in ["convergence_max_episodes", "checkpoint_every", "num_threads", "test_episodes"]:
        if not isinstance(experiment[key], int) or experiment[key] < 1:
            raise FinalRunError(f"{key} must be a positive whole number")
    if experiment["until_converged"] is not True:
        raise FinalRunError("until_converged must be true: the final runs train until their learning has converged (or the cap)")
    if experiment["norms_module"] not in NORMS_MODULES:
        raise FinalRunError(f"norms_module must be one of {NORMS_MODULES}")
    config = _repo_path(experiment["training_config"])
    problem = tc.final_problem(config)
    if problem is not None:
        raise FinalRunError(problem)
    #a calibrated sanction trains only in the scenario it was calibrated in: checked here, as freezing writes the whole config, which no
    #longer names the artefact
    if tc.calibration_of(tc.composed_sanction(config)) is not None:
        from .run_interface import resolve
        flags = {**experiment["train"], "agent_types": experiment["societies"][0], "training_config": config}
        problems = resolve.resolve("train", flags=flags).problems
        if problems:
            raise FinalRunError("; ".join(problems))
    if not str(experiment["name"]).startswith(environment + "_"):
        raise FinalRunError(f"name {experiment['name']}: an experiment is named <environment>_<purpose>, here {environment}_<purpose> "
                            f"(docs/data_layout.md)")
    _check_reuse(experiment)
    experiment["path"] = os.path.abspath(path)
    #<output_root>/<environment>/<name>/ (docs/data_layout.md)
    experiment["folder"] = experiment_folder(experiment["output_root"], experiment["name"], environment)
    return experiment


def environment_of(train):
    """The environment an experiment's training condition is in: harvest for its scenarios, else the Melting Pot scenario's own"""
    scenario = train.get("scenario") if isinstance(train, dict) else None
    if scenario in SCENARIOS:
        return "harvest"
    if scenario in MELTING_POT:
        return scenario
    raise FinalRunError(f"train condition {train}: scenario must be one of {SCENARIOS + MELTING_POT}")


def _check_harvest(experiment):
    train = experiment["train"]
    _check_condition(train, TRAIN_KEYS, "train")
    if train["scenario"] != "basic":
        raise FinalRunError(f"train: the final experiments train in basic, not {train['scenario']}")
    if train.get("society_mix", "homogeneous") != "homogeneous":
        raise FinalRunError("train: the final experiments train homogeneous societies")
    if train["num_agents"] not in NUM_AGENTS or not isinstance(train["days"], int) or train["days"] < 1:
        raise FinalRunError(f"train: num_agents must be one of {NUM_AGENTS} and days a positive whole number")
    for test in experiment["tests"]:
        _check_condition(test, TEST_KEYS, "test")


def melting_pot_settings(environment):
    """A Melting Pot scenario's training settings: its sweep plug-in's (the substrate's defaults), by the run interface's field names"""
    from .sweep.environments import ENVIRONMENTS
    return dict(ENVIRONMENTS[environment].training_settings)


def _normalised(settings, like):
    """settings with y/n (or yes/no) as booleans where like has a boolean"""
    return {key: (_yes(value) if isinstance(like.get(key), bool) and value in ["y", "n", "yes", "no", True, False] else value)
            for key, value in settings.items()}


def _check_melting_pot(experiment, environment):
    """A Melting Pot experiment trains with the substrate's defaults, as its sweep and calibration did, and has one test condition"""
    expected = melting_pot_settings(environment)
    train = experiment["train"]
    if _normalised(train, expected) != expected:
        raise FinalRunError(f"train: the final experiments train {environment} with the substrate's defaults, as its sweep and calibration "
                            f"did: {expected}, not {train}")
    if experiment["tests"] != [{"scenario": environment}]:
        raise FinalRunError(f"tests: {environment} has one test condition, [{{scenario: {environment}}}]: a test takes its settings from "
                            "the checkpoint")


def _check_reuse(experiment):
    reuse = experiment.get("reuse") or {}
    if not isinstance(reuse, dict):
        raise FinalRunError("reuse must map a society to the folder of its earlier runs (seed_<s>/ in it)")
    for society, source in reuse.items():
        if society not in experiment["societies"]:
            raise FinalRunError(f"reuse: {society} isn't one of the experiment's societies {experiment['societies']}")
        if not isinstance(source, str) or not source:
            raise FinalRunError(f"reuse: {society}'s folder must be a path, not {source!r}")


def experiment_folder(output_root, name, environment=ENVIRONMENT):
    return os.path.join(output_root if os.path.isabs(output_root) else os.path.join(REPO, output_root), environment, name)


def _repo_path(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def _check_condition(condition, allowed, label):
    if not isinstance(condition, dict):
        raise FinalRunError(f"{label} condition {condition} must be a mapping")
    unknown = set(condition) - allowed
    if unknown:
        raise FinalRunError(f"{label} condition {condition}: unknown settings {sorted(unknown)} (allowed: {sorted(allowed)})")
    if condition.get("scenario") not in SCENARIOS:
        raise FinalRunError(f"{label} condition {condition}: scenario must be one of {SCENARIOS}")
    if condition.get("seasons") not in ["y", "n", True, False]:
        raise FinalRunError(f"{label} condition {condition}: seasons must be y or n")
    if "season_length" in condition and not _yes(condition["seasons"]):
        raise FinalRunError(f"{label} condition {condition}: season_length is only for seasons")
    if "groups" in condition and condition["scenario"] not in ["allotment", "capabilities"]:
        raise FinalRunError(f"{label} condition {condition}: groups is only for allotment and capabilities")
    if label == "train":
        for key in ["days", "num_agents"]:
            if key not in condition:
                raise FinalRunError(f"train condition {condition} must give {key}")


def test_condition(test):
    """A test condition's folder name, e.g. colours_noseasons, allotment_seasons25_2groups; a Melting Pot scenario's, its name"""
    if test["scenario"] in MELTING_POT:
        return test["scenario"]
    parts = [test["scenario"], f"seasons{test.get('season_length', 25)}" if _yes(test["seasons"]) else "noseasons"]
    if test["scenario"] in ["allotment", "capabilities"]:
        parts.append(f"{test.get('groups', 2)}groups")
    return "_".join(parts)


# --- the runs ---

def _scenario_flags(condition, num_agents):
    flags = ["--scenario", condition["scenario"], "--seasons", "y" if _yes(condition["seasons"]) else "n", "--num-agents", str(num_agents)]
    if _yes(condition["seasons"]):
        flags += ["--season-length", str(condition.get("season_length", 25))]
    if condition["scenario"] in ["allotment", "capabilities"]:
        flags += ["--groups", str(condition.get("groups", 2))]
    if condition["scenario"] == "allotment":
        flags += ["--layout", "split"]
    return flags


def _environment(experiment):
    return experiment.get("environment") or environment_of(experiment["train"])


def _melting_pot_flags(experiment):
    """run.py's flags for a Melting Pot experiment's scenario settings (society_mix given apart, as for harvest)"""
    from .sweep.environments.base import run_flags
    return run_flags({key: value for key, value in melting_pot_settings(_environment(experiment)).items() if key != "society_mix"})


def _train_scenario_flags(experiment):
    train = experiment["train"]
    if _environment(experiment) in MELTING_POT:
        return _melting_pot_flags(experiment)
    return [*_scenario_flags(train, train["num_agents"]), "--days", str(train["days"])]


def _test_scenario_flags(experiment, test):
    #a Melting Pot test takes its settings from the checkpoint; they are given (as the calibration's rollouts give them) so a test is
    #refused if they differ
    if _environment(experiment) in MELTING_POT:
        return _melting_pot_flags(experiment)
    return _scenario_flags(test, experiment["train"]["num_agents"])


def reused_source(experiment, society, seed):
    """The earlier run folder a society's training run is reused from (relative to the repository, as given), or None"""
    source = (experiment.get("reuse") or {}).get(society)
    return None if source is None else os.path.join(source, f"seed_{seed}")


def plan(experiment):
    """
    Every run: its id (its folder, relative to the experiment folder), mode, society, seed, condition and command, with {python},
    {repo} and {experiment} for the machine running it; a test run also names the training run it tests, a reused training run the
    folder it was copied from (reused_from)
    """
    common = ["--experiment", experiment["name"], "--num-threads", str(experiment["num_threads"]), "--training-config",
              "{experiment}/" + FROZEN_CONFIG]
    condition = "basic_training" if _environment(experiment) == "harvest" else f"{_environment(experiment)}_training"
    runs = []
    for society in experiment["societies"]:
        for seed in experiment["seeds"]:
            run_id = f"train/{society}/seed_{seed}"
            command = ["{python}", "{repo}/run.py", "train", "--run-folder", "{experiment}/" + run_id, *common, "--seed", str(seed),
                       "--checkpoint-every", str(experiment["checkpoint_every"]), "--until-converged", "--convergence-max-episodes",
                       str(experiment["convergence_max_episodes"]), *_train_scenario_flags(experiment), "--society-mix", "homogeneous",
                       "--agent-type", society, "--write-data", "y"]
            run = {"id": run_id, "mode": "train", "society": society, "seed": seed, "condition": condition, "command": command}
            if reused_source(experiment, society, seed) is not None:
                run["reused_from"] = reused_source(experiment, society, seed)
            runs.append(run)
    norms = (["--norms", "y", "--norms-module", experiment["norms_module"]] if _yes(experiment["norms"]) else ["--norms", "n"])
    render = ["--render", "n"] if _environment(experiment) == "harvest" else []
    #a Melting Pot test uses the training config its checkpoint records (verify has checked it is the frozen one, or for a reused
    #society differs only in what its agents don't use), as the calibration's rollouts do: given, it would have to be the recorded one,
    #and it would name the reports
    if _environment(experiment) in MELTING_POT:
        common = common[:common.index("--training-config")]
    for test in experiment["tests"]:
        condition = test_condition(test)
        for society in experiment["societies"]:
            for seed in experiment["seeds"]:
                run_id = f"test/{condition}/{society}/train_seed_{seed}"
                trained = f"train/{society}/seed_{seed}"
                command = ["{python}", "{repo}/run.py", "test", "--run-folder", "{experiment}/" + run_id, *common, "--seed", str(seed),
                           "--test-seed", str(experiment["test_seed"]), "--test-episodes", str(experiment["test_episodes"]),
                           "--checkpoint", "{experiment}/" + trained, *_test_scenario_flags(experiment, test), "--society-mix",
                           "homogeneous", "--agent-type", society, "--write-data", "y", *norms, *render]
                runs.append({"id": run_id, "mode": "test", "society": society, "seed": seed, "condition": condition,
                             "command": command, "trained": trained})
    return runs


def expand(command, folder, python=None, repo=REPO):
    """A manifest command for this machine"""
    return process_pool.expand(command, {"python": python or sys.executable, "repo": repo, "experiment": folder})


# --- freezing (src/freezing.py) ---

def git_state(repo=REPO):
    """The repository's commit, and the code files (CODE_PATHS) with uncommitted changes"""
    try:
        return freezing.git_state(repo)
    except freezing.FreezeError as error:
        raise FinalRunError(str(error)) from None


def manifest_path(experiment):
    return os.path.join(experiment["folder"], MANIFEST)


def read_manifest(experiment):
    manifest = _read_json(manifest_path(experiment))
    if manifest is None:
        raise FinalRunError(f"{experiment['name']} isn't frozen: run python run.py experiments {experiment['path']} --freeze first")
    return manifest


def freeze(experiment, allow_dirty=False, repo=REPO, log=print):
    """Freeze the experiment before any run starts (see the module docstring); returns the manifest"""
    folder = experiment["folder"]
    if os.path.exists(os.path.join(folder, MANIFEST)):
        raise FinalRunError(f"{folder} is already frozen: a changed experiment needs a new name, never an edited frozen one")
    #refused before anything is written
    commit, dirty = git_state(repo)
    if dirty and not allow_dirty:
        raise FinalRunError(f"uncommitted changes to code: {dirty}. Commit them first (or pass --allow-dirty, which is recorded)")
    config_source = _repo_path(experiment["training_config"])
    reused = reuse_records(experiment, tc.load(config_source).to_dict())
    os.makedirs(folder, exist_ok=True)
    for sub in ["train", "test", "analysis", "jobs"]:
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    shutil.copyfile(experiment["path"], os.path.join(folder, FROZEN_EXPERIMENT))
    #a composed config (learning, rewards and sanction parts, the sanction perhaps calibrated) is frozen as the whole config it gives, so
    #the runs never read the parts or the artefact again; each of those files' hash is recorded with it
    composed = tc.composed_sources(config_source) if tc.composed_parts(config_source) is not None else None
    if composed is None:
        shutil.copyfile(config_source, os.path.join(folder, FROZEN_CONFIG))
    else:
        tc.save(tc.load(config_source), os.path.join(folder, FROZEN_CONFIG))
    try:
        state = freezing.frozen_state({name: os.path.join(folder, name) for name in [FROZEN_EXPERIMENT, FROZEN_CONFIG]}, repo, allow_dirty)
    except freezing.FreezeError as error:
        raise FinalRunError(str(error)) from None
    state["files"][FROZEN_EXPERIMENT]["source"] = os.path.relpath(experiment["path"], repo)
    state["files"][FROZEN_CONFIG]["source"] = os.path.relpath(config_source, repo)
    if composed is not None:
        state["files"][FROZEN_CONFIG]["composed_from"] = {part: {"source": source, "sha256": sha256(tc.repo_path(source))}
                                                          for part, source in composed.items()}
    manifest = {
        "experiment": experiment["name"], "kind": KIND, "frozen": datetime.datetime.now().isoformat(timespec="seconds"), **state,
        "paths": "relative to the experiment folder; in commands {python}, {repo} and {experiment} are the running machine's",
        "runs": plan(experiment),
    }
    if reused:
        for run_id, record in reused.items():
            shutil.copytree(_repo_path(record["source"]), os.path.join(folder, run_id))
        manifest["reused"] = reused
        log(f"Reused {len(reused)} training runs: " + ", ".join(f"{run_id} from {r['source']}" for run_id, r in reused.items()))
    _write_json(os.path.join(folder, MANIFEST), manifest)
    write_readme(experiment, manifest)
    log(f"Frozen {experiment['name']} at commit {commit[:10]}: {len(manifest['runs'])} runs in {folder}")
    return manifest


def config_differences(society, trained, frozen, reused=False):
    """The training config parameters a run's (trained) differs from the frozen one in, but those a reused society's agents don't use"""
    allowed = UNUSED_BY.get(society, set()) if reused else set()
    return sorted(key for key in set(trained) | set(frozen) if key not in allowed and trained.get(key) != frozen.get(key))


def reuse_problems(experiment, society, seed, source, frozen_config):
    """Why an earlier run folder can't stand in for this experiment's society at seed (none: it can)"""
    from .run_interface import resolve
    if not os.path.isdir(source):
        return [f"{source} doesn't exist"]
    record = read_run_record(source) or {}
    configuration = record.get("configuration") or {}
    if not configuration:
        return [f"{source} has no run.json"]
    problems = []
    if read_status(source) != "complete" or not training_finished(source):
        problems.append(f"{source} isn't complete, converged or capped")
    values = resolve.flatten(configuration.get("run_config"))
    if values.get("mode") != "train" or values.get("agent_types") != society or values.get("seed") != seed:
        problems.append(f"{source} trained {values.get('agent_types')} at seed {values.get('seed')} ({values.get('mode')}), not {society} at "
                        f"seed {seed}")
    if _environment(experiment) in MELTING_POT:
        expected = melting_pot_settings(_environment(experiment))
    else:
        train = experiment["train"]
        expected = {"scenario": train["scenario"], "society_mix": "homogeneous", "days": train["days"]}
    differ = sorted(key for key, value in expected.items() if values.get(key) != value)
    if differ:
        problems.append(f"{source} trained with other settings: " + ", ".join(f"{key} {values.get(key)} (not {expected[key]})" for key in differ))
    if (configuration.get("until_converged") is not True
            or configuration.get("convergence_max_episodes") != experiment["convergence_max_episodes"]):
        problems.append(f"{source} stopped otherwise: until_converged {configuration.get('until_converged')}, cap "
                        f"{configuration.get('convergence_max_episodes')} (not until converged, cap {experiment['convergence_max_episodes']})")
    differ = config_differences(society, configuration.get("training_config") or {}, frozen_config, reused=True)
    if differ:
        problems.append(f"{source}'s training config differs from the experiment's in {differ}")
    if not record.get("git_commit"):
        problems.append(f"{source} records no commit")
    #every agent's networks (a partial copy, e.g. reports and progress only, can't be tested)
    agents = sorted(glob.glob(os.path.join(source, "checkpoint", "*_agents", society, "agent_*", "")))
    missing = [os.path.relpath(os.path.join(agent, network), source) for agent in agents for network in NETWORKS
               if not os.path.exists(os.path.join(agent, network))]
    if not agents or missing:
        problems.append(f"{source} has no agent checkpoints" if not agents else
                        f"{source} is missing {len(missing)} networks (e.g. {missing[0]})")
    return problems


def reuse_records(experiment, frozen_config):
    """
    The reused training runs, {run id: their source (relative to the repository), commit, when written}, each checked by
    reuse_problems; FinalRunError (nothing written) if any can't be reused
    """
    records, problems = {}, []
    for run in plan(experiment):
        if run["mode"] != "train" or "reused_from" not in run:
            continue
        source = _repo_path(run["reused_from"])
        found = reuse_problems(experiment, run["society"], run["seed"], source, frozen_config)
        if found:
            problems += found
            continue
        record = read_run_record(source)
        records[run["id"]] = {"source": run["reused_from"], "git_commit": record["git_commit"], "written": record.get("written")}
    if problems:
        raise FinalRunError("not frozen: runs to reuse don't match the experiment: " + "; ".join(problems))
    return records


def refreeze(experiment, reason, repo=REPO, log=print):
    """
    Move a frozen experiment to the repository's current commit, keeping every run it has: for code changes that leave results as they
    were (every reference output hash unchanged, tests/reference_outputs.py), e.g. a restructure. The code must be committed, at a
    commit other than the frozen one, and the experiment file, the frozen files and the runs planned unchanged. The earlier commit is
    kept, with the reason, in the manifest's code_history, and verify accepts a run trained at any commit there. Returns the manifest
    """
    manifest = read_manifest(experiment)
    folder = experiment["folder"]
    commit, dirty = git_state(repo)
    problems = []
    if dirty:
        problems.append(f"uncommitted changes to code: {dirty}")
    if commit == manifest["git_commit"]:
        problems.append(f"the code is still at the frozen commit {commit[:10]}")
    for name, recorded in manifest["files"].items():
        if sha256(os.path.join(folder, name)) != recorded["sha256"]:
            problems.append(f"{name} has changed since it was frozen")
    if sha256(experiment["path"]) != manifest["files"][FROZEN_EXPERIMENT]["sha256"]:
        problems.append(f"{experiment['path']} differs from the frozen {FROZEN_EXPERIMENT}")
    if plan(experiment) != manifest["runs"]:
        problems.append("the experiment's runs differ from the frozen manifest's")
    if problems:
        raise FinalRunError("not refrozen: " + "; ".join(problems))
    now = datetime.datetime.now().isoformat(timespec="seconds")
    manifest["code_history"] = manifest.get("code_history", []) + [{
        "git_commit": manifest["git_commit"], "from": manifest.get("refrozen", manifest["frozen"]), "until": now, "reason": reason,
        "packages": manifest["packages"]}]
    manifest.update({"git_commit": commit, "refrozen": now, "packages": package_versions()})
    _write_json(os.path.join(folder, MANIFEST), manifest)
    write_readme(experiment, manifest)
    log(f"Refrozen {experiment['name']} at commit {commit[:10]} (was {manifest['code_history'][-1]['git_commit'][:10]}): {reason}")
    return manifest


def relocate(experiment, old_folder, reason, log=print, repo=REPO):
    """
    Move a frozen experiment's folder, with every run in it, to where its experiment file now puts it: for a new name or output root
    (e.g. a new layout of runs/, docs/data_layout.md), nothing else. Refused (nothing moved) unless the experiment file differs from the
    frozen one in name and output_root alone, and its runs are the frozen ones but for the experiment's name in their commands. The
    experiment file is frozen afresh in its new folder, and the move recorded in the manifest's relocations. Returns the manifest
    """
    folder = experiment["folder"]
    manifest = _read_json(os.path.join(old_folder, MANIFEST))
    problems = []
    if manifest is None:
        problems.append(f"{old_folder} isn't a frozen experiment (no {MANIFEST})")
    if os.path.exists(folder):
        problems.append(f"{folder} exists already")
    if manifest is not None:
        with open(os.path.join(old_folder, FROZEN_EXPERIMENT)) as file:
            frozen = yaml.safe_load(file)
        with open(experiment["path"]) as file:
            given = yaml.safe_load(file)
        moved_keys = {"name", "output_root"}
        changed = sorted(key for key in set(frozen) | set(given) if key not in moved_keys and frozen.get(key) != given.get(key))
        if changed:
            problems.append(f"{experiment['path']} differs from the frozen {FROZEN_EXPERIMENT} in {changed}, not only its name and output_root")
        else:
            expected = []
            for r in manifest["runs"]:
                command = list(r["command"])
                command[command.index("--experiment") + 1] = experiment["name"]
                expected.append({**r, "command": command})
            if plan(experiment) != expected:
                problems.append("the experiment's runs differ from the frozen manifest's in more than the experiment's name")
    if problems:
        raise FinalRunError("not relocated: " + "; ".join(problems))
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    os.replace(old_folder, folder)
    shutil.copyfile(experiment["path"], os.path.join(folder, FROZEN_EXPERIMENT))
    manifest["files"][FROZEN_EXPERIMENT] = {"sha256": sha256(experiment["path"]), "source": os.path.relpath(experiment["path"], repo)}
    manifest["relocations"] = manifest.get("relocations", []) + [{
        "from_name": manifest["experiment"], "from_folder": old_folder, "to_folder": folder,
        "time": datetime.datetime.now().isoformat(timespec="seconds"), "reason": reason}]
    manifest.update({"experiment": experiment["name"], "runs": plan(experiment)})
    _write_json(os.path.join(folder, MANIFEST), manifest)
    write_readme(experiment, manifest)
    log(f"Relocated {manifest['relocations'][-1]['from_name']} ({old_folder}) to {experiment['name']} ({folder}): {reason}")
    return manifest


#the experiment file's settings only test runs use (plan): the ones --amend-tests may change
TEST_ONLY_KEYS = {"test_seed", "test_episodes", "norms", "norms_module", "tests"}


def amend_tests(experiment, reason, repo=REPO, log=print):
    """
    Change a frozen experiment's test settings (TEST_ONLY_KEYS), keeping every training run: only while no test run has started, with
    the code, packages and frozen training config as frozen, and the training runs planned unchanged. The experiment file is frozen
    afresh as run.yaml, the test runs planned from it, and the change recorded with the reason in the manifest's test_amendments.
    Returns the manifest
    """
    manifest = read_manifest(experiment)
    folder = experiment["folder"]
    try:
        problems = freezing.changes(manifest, {name: os.path.join(folder, name) for name in manifest["files"]}, repo)
    except freezing.FreezeError as error:
        raise FinalRunError(str(error)) from None
    with open(os.path.join(folder, FROZEN_EXPERIMENT)) as file:
        frozen = yaml.safe_load(file)
    with open(experiment["path"]) as file:
        given = yaml.safe_load(file)
    changed = sorted(key for key in set(frozen) | set(given) if frozen.get(key) != given.get(key))
    if not changed:
        problems.append(f"{experiment['path']} is the frozen {FROZEN_EXPERIMENT}: nothing to amend")
    elif set(changed) - TEST_ONLY_KEYS:
        problems.append(f"{experiment['path']} changes {sorted(set(changed) - TEST_ONLY_KEYS)}, not only test settings "
                        f"{sorted(TEST_ONLY_KEYS)}: a changed experiment needs a new name")
    runs = plan(experiment)
    if [r for r in runs if r["mode"] == "train"] != [r for r in manifest["runs"] if r["mode"] == "train"]:
        problems.append("the experiment's training runs differ from the frozen manifest's")
    started = sorted(r["id"] for r in manifest["runs"] + runs if r["mode"] == "test" and os.path.exists(os.path.join(folder, r["id"])))
    if started:
        problems.append(f"test runs have started: {', '.join(sorted(set(started)))}")
    if problems:
        raise FinalRunError("tests not amended: " + "; ".join(problems))
    shutil.copyfile(experiment["path"], os.path.join(folder, FROZEN_EXPERIMENT))
    manifest["files"][FROZEN_EXPERIMENT] = {**manifest["files"][FROZEN_EXPERIMENT], "sha256": sha256(experiment["path"])}
    manifest["test_amendments"] = manifest.get("test_amendments", []) + [{
        "time": datetime.datetime.now().isoformat(timespec="seconds"), "reason": reason,
        "changed": {key: [frozen.get(key), given.get(key)] for key in changed}}]
    manifest["runs"] = runs
    _write_json(os.path.join(folder, MANIFEST), manifest)
    write_readme(experiment, manifest)
    log(f"Amended {experiment['name']}'s tests ({', '.join(changed)}): {reason}")
    return manifest


def trained_commits(manifest):
    """The commits a frozen experiment's training runs may have been trained at: the frozen one, and any it was refrozen from"""
    return {manifest["git_commit"], *(h["git_commit"] for h in manifest.get("code_history", []))}


def check_frozen(experiment, repo=REPO):
    """Refuse (FinalRunError) unless the code, the experiment file and the training config are the ones frozen; returns the manifest"""
    manifest = read_manifest(experiment)
    folder = experiment["folder"]
    try:
        problems = freezing.changes(manifest, {name: os.path.join(folder, name) for name in manifest["files"]}, repo)
    except freezing.FreezeError as error:
        raise FinalRunError(str(error)) from None
    if sha256(experiment["path"]) != manifest["files"][FROZEN_EXPERIMENT]["sha256"]:
        problems.append(f"{experiment['path']} differs from the frozen {FROZEN_EXPERIMENT}: a changed experiment needs a new name")
    if plan(experiment) != manifest["runs"]:
        problems.append("the experiment's runs differ from the frozen manifest's")
    if problems:
        raise FinalRunError("refusing to run: " + "; ".join(problems))
    return manifest


# --- running ---

def run_state(folder, run):
    """A run's state from its folder: not started, running, incomplete, stopped, failed, or complete (training: and finished learning)"""
    status = read_status(os.path.join(folder, run["id"]))
    if status == "complete" and run["mode"] == "train" and not training_finished(os.path.join(folder, run["id"])):
        return "incomplete"
    return status


class Launcher(process_pool.Launcher):
    """The runners' launcher (src/process_pool.py), given a manifest's run: its command for this machine, in its folder"""
    def __call__(self, folder, run, log_path):
        return super().__call__(expand(run["command"], folder), os.path.join(folder, run["id"]), log_path)


def runner_log(folder, run):
    return os.path.join(folder, "jobs", "runner_logs", run["id"].replace("/", "__") + ".log")


keep_failed_log = process_pool.keep_failed_log


def run(experiment, max_workers=1, phase="all", only=None, retry_failed=False, launch=None, log=print, repo=REPO):
    """
    Run the manifest's runs that aren't complete (training first; testing only once --verify has marked training complete), at most
    max_workers at a time; only: just these run ids. A complete run is skipped, an incomplete or stopped one continued (training) or
    restarted (testing), a failed one retried only with retry_failed. Returns {run id: state}
    """
    manifest = check_frozen(experiment, repo)
    folder = experiment["folder"]
    launch = launch or Launcher()
    if isinstance(launch, Launcher):
        process_pool.forward_stop_signals()
    runs = manifest["runs"]
    if only:
        unknown = set(only) - {r["id"] for r in runs}
        if unknown:
            raise FinalRunError(f"no runs {sorted(unknown)} in the manifest")
        runs = [r for r in runs if r["id"] in only]
    outcomes = {}

    def go(r):
        if getattr(launch, "stopping", False):
            return r, "not run: stopping"
        state = run_state(folder, r)
        if "reused_from" in r:
            #copied in at freezing, never trained here
            return r, ("complete (reused)" if state == "complete" else f"{state} (reused from {r['reused_from']}, not trained here: "
                                                                        "a new experiment is needed)")
        skipped = process_pool.skip_reason(state, retry_failed)
        if skipped:
            return r, skipped
        if state == "failed":
            keep_failed_log(os.path.join(folder, r["id"]))
        log(f"starting {r['id']}" + (f" ({state})" if state != "not started" else ""))
        return r, launch(folder, r, runner_log(folder, r))

    for mode in ["train", "test"]:
        if phase not in [mode, "all"]:
            continue
        ready = [r for r in runs if r["mode"] == mode]
        if not ready:
            continue
        if mode == "test":
            manifest = read_manifest(experiment)
            if not manifest.get("training_complete"):
                if phase == "all" and not only:
                    log("Training done: verifying before testing")
                    problems = verify(experiment, log=log, repo=repo)
                    manifest = read_manifest(experiment)
                    if problems:
                        log("Not testing: training didn't verify")
                        break
                else:
                    raise FinalRunError("testing waits for training to be verified: run --verify first")
            #the checkpoints tested must be the ones verified
            changed = checksum_changes(experiment, manifest)
            if changed:
                raise FinalRunError("refusing to test: " + "; ".join(changed))
        for r, state in process_pool.in_pool(ready, go, max_workers):
            outcomes[r["id"]] = state
            log(f"{r['id']}: {state}")
        if mode == "train" and any(not s.startswith("complete") for s in outcomes.values()):
            if phase == "all":
                log("Not testing: not every training run is complete")
            break
    counts = {}
    for state in outcomes.values():
        counts[state.split(" (")[0]] = counts.get(state.split(" (")[0], 0) + 1
    log(f"{len(outcomes)} runs: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    write_status(experiment)
    return outcomes


# --- status ---

def _report(run_folder, prefix=""):
    reports = glob.glob(os.path.join(run_folder, "reports", prefix + "model_episode_reports_*.csv"))
    return reports[0] if reports else None


def _last_row(path):
    if path is None or not os.path.exists(path):
        return None
    with open(path) as file:
        lines = [line for line in file.read().splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    return dict(zip(lines[0].split(","), lines[-1].split(",")))


def learning(run_folder):
    """converged (at episode n), capped (at episode n), or "" while training goes on"""
    for path in glob.glob(os.path.join(run_folder, "reports", CONVERGENCE_PREFIX + "*.json")):
        record = _read_json(path)
        if record.get("converged"):
            return f"converged ({record.get('after_episode')})"
        if "stopped" in record:
            return f"capped ({record.get('after_episode')})"
    return ""


def time_used(run_folder):
    """Seconds the run has run for, over every launch: each from its start in run.log to the next launch, or to its last activity"""
    log = os.path.join(run_folder, LOG_FILE)
    if not os.path.exists(log):
        return None
    starts = []
    with open(log) as file:
        for line in file:
            if line.startswith("=== "):
                try:
                    starts.append(datetime.datetime.fromisoformat(line.split()[1]).timestamp())
                except (IndexError, ValueError):
                    pass
    if not starts:
        return None
    ends = starts[1:] + [last_activity(run_folder)]
    return sum(max(0.0, end - start) for start, end in zip(starts, ends))


def _duration(seconds):
    if seconds is None:
        return ""
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}h {rest // 60:02d}m"


def status_rows(experiment):
    """One row per run, from its folder only"""
    folder = experiment["folder"]
    prefix = REPORT_PREFIX[_environment(experiment)]
    rows = []
    for r in plan(experiment):
        run_folder = os.path.join(folder, r["id"])
        status = _read_json(os.path.join(run_folder, STATUS_FILE)) or {}
        row = _last_row(_report(run_folder, prefix)) if r["mode"] == "train" else None
        activity = last_activity(run_folder) if os.path.isdir(run_folder) else 0
        rows.append({"id": r["id"], "mode": r["mode"], "condition": r["condition"], "society": r["society"], "seed": r["seed"],
                     "status": read_status(run_folder), "episodes": (row or {}).get("episode", ""),
                     "epsilon": (row or {}).get("epsilon", ""), "learning": learning(run_folder) if r["mode"] == "train" else "",
                     "time_used": _duration(time_used(run_folder)),
                     "last_update": datetime.datetime.fromtimestamp(activity).isoformat(sep=" ", timespec="minutes") if activity else "",
                     "error": status.get("error", "")})
        if "reused_from" in r:
            rows[-1]["status"] += f" (reused from {r['reused_from']})"
    return rows


def write_status(experiment):
    """status.md: every training run, and the test runs by condition"""
    rows = status_rows(experiment)
    train = [r for r in rows if r["mode"] == "train"]
    tests = [r for r in rows if r["mode"] == "test"]
    columns = ["society", "seed", "status", "episodes", "epsilon", "learning", "time_used", "last_update", "error"]
    lines = [f"# {experiment['name']}: status", "", f"Written {datetime.datetime.now().isoformat(sep=' ', timespec='minutes')}, from the "
             "run folders only.", "", "## Training", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r[c]) for c in columns) + " |" for r in train]
    lines += ["", "## Testing", ""]
    conditions = sorted({r["condition"] for r in tests})
    states = sorted({r["status"] for r in tests})
    lines += ["| condition | " + " | ".join(states) + " |", "|---|" + "---|" * len(states)]
    for condition in conditions:
        lines.append(f"| {condition} | " + " | ".join(str(sum(r["condition"] == condition and r["status"] == s for r in tests))
                                                  for s in states) + " |")
    problems = [r for r in tests if r["status"] in ["failed", "incomplete", "stopped"]]
    if problems:
        lines += ["", "Test runs to look at:", ""] + [f"- {r['id']}: {r['status']} {r['error']}".rstrip() for r in problems]
    path = os.path.join(experiment["folder"], "status.md")
    os.makedirs(experiment["folder"], exist_ok=True)
    #written beside it and moved into place, as several runners (a job script's seeds) may write it at once
    writing = f"{path}.{os.getpid()}.writing"
    with open(writing, "w") as file:
        file.write("\n".join(lines) + "\n")
    os.replace(writing, path)
    return path


# --- verifying ---

def _array_digest(digest, name, value):
    digest.update(name.encode())
    digest.update(str((getattr(value, "shape", ()), str(getattr(value, "dtype", type(value))))).encode())
    digest.update(value.tobytes() if hasattr(value, "tobytes") else repr(value).encode())


def content_hash(path):
    """
    A checkpoint file's content: a .keras file's model config and weights and an .npz file's arrays (not the times saved inside
    them), any other file as it is
    """
    if path.endswith(".keras"):
        import h5py
        digest = hashlib.sha256()
        with zipfile.ZipFile(path) as archive:
            digest.update(archive.read("config.json"))
            with h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r") as weights:
                def add(name, item):
                    if isinstance(item, h5py.Dataset):
                        _array_digest(digest, name, item[()])
                weights.visititems(add)
        return digest.hexdigest()
    if path.endswith(".npz"):
        import numpy as np
        digest = hashlib.sha256()
        with np.load(path, allow_pickle=False) as arrays:
            for name in sorted(arrays.files):
                _array_digest(digest, name, arrays[name])
        return digest.hexdigest()
    return sha256(path)


def checkpoint_files(run_folder):
    """Every file of a training run's checkpoint, by its path relative to the run's folder"""
    return {os.path.relpath(path, run_folder): path for path in sorted(glob.glob(os.path.join(run_folder, "checkpoint", "**", "*"),
                                                                              recursive=True)) if os.path.isfile(path)}


def checksum_changes(experiment, manifest):
    """Which training runs' checkpoints differ from the checksums verify recorded (a file changed, added or missing): problems, if any"""
    folder = experiment["folder"]
    problems = []
    for run_id, recorded in sorted(manifest.get("checkpoint_checksums", {}).items()):
        run_folder = os.path.join(folder, run_id)
        now = {name: content_hash(path) for name, path in checkpoint_files(run_folder).items()}
        changed = sorted(name for name in set(recorded) | set(now) if recorded.get(name) != now.get(name))
        if changed:
            problems.append(f"{run_id}: {len(changed)} checkpoint files differ from when training was verified (e.g. {changed[0]})")
    return problems


def load_checkpoint(path):
    """Load a saved network (raises if it can't be)"""
    from tensorflow import keras
    keras.models.load_model(path, compile=False)


def verify(experiment, log=print, repo=REPO, loader=load_checkpoint):
    """
    After training: every training run is complete and has converged or reached the cap, every agent's checkpoint loads, its code
    commit and training config are the frozen ones, and every run used the same architecture and devices. Then record every checkpoint
    file's checksum and mark training complete in the manifest. Returns the problems found (none: verified)
    """
    manifest = check_frozen(experiment, repo)
    folder = experiment["folder"]
    frozen_config = tc.load(os.path.join(folder, FROZEN_CONFIG)).to_dict()
    problems, machines, checksums, outcomes = [], {}, {}, {"converged": 0, "capped": 0}
    for r in [r for r in manifest["runs"] if r["mode"] == "train"]:
        run_folder = os.path.join(folder, r["id"])
        state = run_state(folder, r)
        if state != "complete":
            problems.append(f"{r['id']}: {state}")
            continue
        outcome = learning(run_folder)
        outcomes[outcome.split(" ")[0]] = outcomes.get(outcome.split(" ")[0], 0) + 1
        record = read_run_record(run_folder)
        reused = manifest.get("reused", {}).get(r["id"]) if "reused_from" in r else None
        if "reused_from" in r and reused is None:
            problems.append(f"{r['id']}: to be reused from {r['reused_from']}, but the manifest records no copy")
            continue
        if reused is not None:
            #trained before this experiment, at its own commit (recorded when it was copied in at freezing)
            if record.get("git_commit") != reused["git_commit"]:
                problems.append(f"{r['id']}: reused, but its commit {str(record.get('git_commit'))[:10]} isn't the one recorded when it was "
                                f"copied ({reused['git_commit'][:10]})")
        elif record.get("git_commit") not in trained_commits(manifest):
            problems.append(f"{r['id']}: trained at commit {str(record.get('git_commit'))[:10]}, not the frozen {manifest['git_commit'][:10]}"
                            + (" nor one it was refrozen from" if manifest.get("code_history") else ""))
        if config_differences(r["society"], record["configuration"].get("training_config") or {}, frozen_config, reused is not None):
            problems.append(f"{r['id']}: trained with a training config other than the frozen one")
        machines[r["id"]] = (record["machine"].get("architecture"), tuple(record["machine"].get("gpus") or ()))
        agents = sorted(glob.glob(os.path.join(run_folder, "checkpoint", "*_agents", r["society"], "agent_*", "")))
        if not agents:
            problems.append(f"{r['id']}: no agent checkpoints in checkpoint/")
        for agent in agents:
            for network in NETWORKS:
                try:
                    loader(os.path.join(agent, network))
                except Exception as error:
                    problems.append(f"{r['id']}: {os.path.relpath(os.path.join(agent, network), run_folder)} doesn't load ({error})")
        checksums[r["id"]] = {name: content_hash(path) for name, path in checkpoint_files(run_folder).items()}
    if len(set(machines.values())) > 1:
        problems.append(f"runs used different architectures or devices: {sorted(set(machines.values()))}")
    if problems:
        for problem in problems:
            log(f"  {problem}")
        log(f"Not verified: {len(problems)} problems")
        return problems
    manifest["checkpoint_checksums"] = checksums
    architecture, gpus = next(iter(machines.values()))
    manifest["training_complete"] = {"verified": datetime.datetime.now().isoformat(timespec="seconds"), **outcomes,
                                     "architecture": architecture, "gpus": list(gpus)}
    _write_json(manifest_path(experiment), manifest)
    log(f"Training complete: {len(checksums)} runs verified ({outcomes['converged']} converged, {outcomes['capped']} capped)")
    return []


# --- Slurm job scripts ---

def job_scripts(experiment, time_limit="24:00:00", cpus_per_task=1, account=None, partition=None, setup=(), repo=REPO, python=None,
                mem_per_cpu=process_pool.DEFAULT_MEM_PER_CPU):
    """
    One Slurm script per society in jobs/ (submitted by hand from the experiment folder: sbatch jobs/<society>.sh): its seeds as
    concurrent job steps, each launched through the runner (so the frozen files and commit are checked and a complete seed skipped).
    Slurm sends SIGUSR1 ten minutes before the time limit; the script passes it on, and each run stops at the end of its episode
    with a checkpoint, so resubmitting the script continues the incomplete seeds. Returns the scripts' paths
    """
    read_manifest(experiment)
    try:
        process_pool.slurm_header("", 1, 1, time_limit)
    except ValueError as error:
        raise FinalRunError(str(error)) from None
    folder = experiment["folder"]
    os.makedirs(os.path.join(folder, "jobs", "logs"), exist_ok=True)
    python = python or sys.executable
    frozen = os.path.join(folder, FROZEN_EXPERIMENT)
    paths = []
    for society in experiment["societies"]:
        if society in (experiment.get("reuse") or {}):
            #its runs were copied in at freezing: nothing to train
            continue
        lines = process_pool.slurm_header(f"{experiment['name']}_{society}", len(experiment["seeds"]), cpus_per_task, time_limit,
                                          mem_per_cpu, account, partition)
        lines += ["", f"# {society}'s training runs, seeds {experiment['seeds']}, as concurrent job steps. Submit from the experiment folder:",
                  f"#   cd {folder} && sbatch jobs/{society}.sh", "# Resubmitting continues incomplete seeds and skips complete ones.",
                  "set -u", *setup, f"REPO={repo}", f"PYTHON={python}", f"EXPERIMENT_FILE={frozen}", "",
                  "# ten minutes before the time limit: ask every run to stop at the end of its episode, after saving a checkpoint",
                  "trap 'echo \"$(date): time limit near, stopping the runs\"; kill -TERM $(jobs -p) 2>/dev/null' USR1", ""]
        for seed in experiment["seeds"]:
            lines.append(f"srun --ntasks=1 --cpus-per-task={cpus_per_task} --exclusive \"$PYTHON\" \"$REPO/run.py\" experiments "
                         f"\"$EXPERIMENT_FILE\" --only train/{society}/seed_{seed} &")
        lines += ["", "# wait returns early when the trap runs; wait again for the runs to save and stop", "wait", "wait", ""]
        path = os.path.join(folder, "jobs", f"{society}.sh")
        with open(path, "w") as file:
            file.write("\n".join(lines))
        os.chmod(path, 0o755)
        paths.append(path)
    return paths


# --- preflight ---

def _outputs(run_folder):
    """Every file a run wrote (reports and checkpoint) and its content"""
    files = {}
    for sub in ["reports", "checkpoint"]:
        for path in sorted(glob.glob(os.path.join(run_folder, sub, "**", "*"), recursive=True)):
            if os.path.isfile(path):
                files[os.path.relpath(path, run_folder)] = content_hash(path)
    return files


def _differences(a, b):
    return sorted({name for name in set(a) | set(b) if a.get(name) != b.get(name)})


def preflight(experiment, scratch=None, episodes=None, log=print):
    """
    Before the real runs, in a scratch folder (not the experiment's): the training config is the one marked final; the first society
    trained here (not reused) with the first seed, trained for a few episodes twice in separate processes, gives identical outputs; a
    run stopped partway and continued gives the same outputs as one that wasn't; and how long a run and a job may take. A Melting Pot
    scenario isn't reproducible from its seed (B31, docs/fruit_market_design.md §2.10), so for one the outputs aren't compared: the run
    is trained once, and the stopped one is checked to continue to the end. Returns (problems, report lines)
    """
    melting_pot = _environment(experiment) in MELTING_POT
    if episodes is None:
        episodes = PREFLIGHT_EPISODES_MELTING_POT if melting_pot else PREFLIGHT_EPISODES
    prefix = REPORT_PREFIX[_environment(experiment)]
    problems, lines = [], []
    config_path = _repo_path(experiment["training_config"])
    problem = tc.final_problem(config_path)
    lines.append(f"Training config {experiment['training_config']}: " + ("marked final, unedited" if problem is None else problem))
    if problem is not None:
        problems.append(problem)
    scratch = scratch or os.path.join(os.path.dirname(experiment["folder"]), experiment["name"] + "_preflight",
                                      datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(scratch, exist_ok=True)
    short = tc.load(config_path).with_values({"max_training_episodes": episodes})
    tc.save(short, os.path.join(scratch, FROZEN_CONFIG))
    trained_here = [s for s in experiment["societies"] if s not in (experiment.get("reuse") or {})]
    if not trained_here:
        raise FinalRunError("every society's runs are reused: there is nothing to preflight")
    society, seed = trained_here[0], experiment["seeds"][0]
    template = [r for r in plan(experiment) if r["mode"] == "train" and r["society"] == society and r["seed"] == seed][0]["command"]
    #without --until-converged, so the run stops at its few episodes; checkpoints often, so a stop partway has one to continue from
    base = [part for part in template if part not in ["--until-converged"]]
    i = base.index("--convergence-max-episodes")
    base = base[:i] + base[i + 2:]
    base[base.index("--checkpoint-every") + 1] = "5"

    def command(name):
        return [part.replace("{experiment}/train/" + f"{society}/seed_{seed}", "{experiment}/" + name) for part in base]

    timings = {}
    for name in ["first"] if melting_pot else ["first", "second"]:
        start = time.time()
        result = subprocess.run(expand(command(name), scratch), cwd=REPO, capture_output=True, text=True)
        timings[name] = time.time() - start
        if result.returncode != 0:
            problems.append(f"the {name} run failed: see {os.path.join(scratch, name, LOG_FILE)}")
    if melting_pot:
        lines.append(f"Determinism ({society}, seed {seed}): not checked: {_environment(experiment)} isn't reproducible from its seed "
                     "(B31, docs/fruit_market_design.md §2.10), so two runs' outputs differ whatever the code does")
    else:
        same = _differences(_outputs(os.path.join(scratch, "first")), _outputs(os.path.join(scratch, "second")))
        lines.append(f"Determinism ({society}, seed {seed}, {episodes} episodes, two processes): " +
                     ("identical outputs" if not same else f"{len(same)} files differ: {same}"))
        if same:
            problems.append(f"two runs with the same seed differ: {same}")
    #stopped partway (SIGTERM once a checkpoint has been saved) and continued
    process = subprocess.Popen(expand(command("stopped"), scratch), cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    progress = os.path.join(scratch, "stopped", "checkpoint")
    stopped_at = None
    while process.poll() is None:
        saved = glob.glob(os.path.join(progress, "**", "progress.json"), recursive=True)
        if saved:
            stopped_at = min(_read_json(path)["episode"] for path in saved)
            if stopped_at >= 5:
                process.send_signal(signal.SIGTERM)
                break
        time.sleep(0.05)
    process.wait()
    state = read_status(os.path.join(scratch, "stopped"))
    if state != "stopped":
        problems.append(f"the run to stop partway ended {state} before it could be stopped: raise --preflight-episodes")
        lines.append(f"Stopping and continuing: not checked (the run ended {state} before it could be stopped)")
    else:
        stopped_episode = _last_row(_report(os.path.join(scratch, "stopped"), prefix))
        continued = subprocess.run(expand(command("stopped"), scratch), cwd=REPO, capture_output=True, text=True)
        if continued.returncode != 0:
            #a crash, not a difference: compared, its outputs would only say "files differ"
            log_path = os.path.join(scratch, "stopped", LOG_FILE)
            problems.append(f"the continued run failed (exit code {continued.returncode}): see {log_path}")
            lines.append(f"Stopping and continuing: not checked (the continued run failed, exit code {continued.returncode}; {log_path})")
        elif melting_pot:
            #not comparable with the uninterrupted run (B31): it must reach the last episode, each episode reported once
            report = _report(os.path.join(scratch, "stopped"), prefix)
            import pandas as pd
            reported = [] if report is None else list(pd.read_csv(report)["episode"])
            whole = reported == list(range(1, episodes + 1))
            lines.append(f"Stopping and continuing (stopped after episode {(stopped_episode or {}).get('episode')}, continued to "
                         f"{episodes}): " + ("continued to the end, every episode reported once (outputs not compared: B31)" if whole
                                             else f"its report has episodes {reported}, not 1 to {episodes}"))
            if not whole:
                problems.append(f"a stopped and continued run's report has episodes {reported}, not 1 to {episodes}")
        else:
            differ = _differences(_outputs(os.path.join(scratch, "first")), _outputs(os.path.join(scratch, "stopped")))
            lines.append(f"Stopping and continuing (stopped after episode {(stopped_episode or {}).get('episode')}, continued to "
                         f"{episodes}): " + ("the same outputs as the uninterrupted run" if not differ else f"{len(differ)} files differ: {differ}"))
            if differ:
                problems.append(f"a stopped and continued run differs from an uninterrupted one: {differ}")
    #time per agent-day, from the uninterrupted run's report; a Melting Pot scenario's per episode, as every episode is full length
    report = _report(os.path.join(scratch, "first"), prefix)
    if melting_pot and report is not None:
        import pandas as pd
        done = len(pd.read_csv(report))
        if done:
            per_episode = timings["first"] / done
            cap_hours = per_episode * experiment["convergence_max_episodes"] / 3600
            lines.append(f"Timing: {per_episode:.1f} s per episode on {machine()['hostname']} (one run alone, startup included, during "
                         f"exploration), so a run reaching the cap of {experiment['convergence_max_episodes']} episodes would take up to "
                         f"{cap_hours:.1f} h; runs sharing a machine are slower")
            suggested = min(MAX_JOB_HOURS, max(1, int(cap_hours * 1.25) + 1))
            lines.append(f"Job --time: {suggested:02d}:00:00 suggested" + (f"; a run may take over {MAX_JOB_HOURS} h, and then continues "
                                                                        "when the job script is resubmitted" if cap_hours * 1.25 > MAX_JOB_HOURS else ""))
        report = None
    agent_days = 0
    if report is not None:
        import pandas as pd
        frame = pd.read_csv(report)
        agent_days = float((frame["end_day"] * experiment["train"]["num_agents"]).sum())
    if agent_days:
        per_agent_day = timings["first"] / agent_days
        full = experiment["train"]["days"] * experiment["train"]["num_agents"]
        cap_hours = per_agent_day * full * experiment["convergence_max_episodes"] / 3600
        lines.append(f"Timing: {per_agent_day * 1000:.2f} ms per agent-day on {machine()['hostname']} (one run alone, startup included), "
                     f"so a run reaching the cap of {experiment['convergence_max_episodes']} episodes with every episode full length "
                     f"({experiment['train']['days']} days, every agent alive) would take up to {cap_hours:.1f} h; early episodes are "
                     "shorter (agents die), and runs sharing a machine are slower")
        suggested = min(MAX_JOB_HOURS, max(1, int(cap_hours * 1.25) + 1))
        lines.append(f"Job --time: {suggested:02d}:00:00 suggested" + (f"; a run may take over {MAX_JOB_HOURS} h, and then continues when the "
                                                                    "job script is resubmitted" if cap_hours * 1.25 > MAX_JOB_HOURS else ""))
    lines.append(f"Preflight outputs: {scratch}")
    for line in lines:
        log(line)
    log("Preflight passed" if not problems else f"Preflight found {len(problems)} problems")
    return problems, lines


# --- README ---

def write_readme(experiment, manifest):
    train = experiment["train"]
    config = tc.load(os.path.join(experiment["folder"], FROZEN_CONFIG))
    file = os.path.relpath(experiment["path"], REPO)
    tests = [test_condition(t) for t in experiment["tests"]]
    frozen = manifest["files"][FROZEN_CONFIG]
    how = (f"the whole config given by the composed `{frozen['source']}`, from " + ", ".join(f"{part} `{f['source']}`" for part, f in
           frozen["composed_from"].items()) if "composed_from" in frozen else f"frozen copy of `{frozen['source']}`")
    sanction = (f"sanction {config.sanction}" + (f" ({', '.join(f'{s} {v:g}' for s, v in config.sanction_by_setup.items())})"
                                                 if config.sanction_by_setup else ""))
    if _environment(experiment) in MELTING_POT:
        scenario = (f"- Scenario: {train['scenario']}, the substrate's defaults ("
                    + ", ".join(f"{key} {value}" for key, value in train.items() if key not in ["scenario", "society_mix"]) + ").")
    else:
        scenario = (f"- Scenario: {train['scenario']}, {train['num_agents']} agents, {train['days']} days, "
                    f"{'seasons' if _yes(train['seasons']) else 'no seasons'}.")
    reused = []
    for society, source in (experiment.get("reuse") or {}).items():
        records = [r for run_id, r in manifest.get("reused", {}).items() if run_id.startswith(f"train/{society}/")]
        commits = sorted({r["git_commit"][:10] for r in records})
        reused.append(f"- Reused, not trained here: {society}'s {len(records)} runs, copied at freezing from `{source}/seed_<s>/` (trained "
                      f"at commit {', '.join(commits)}, before this experiment). Their training config may differ from the frozen one "
                      "only in what their agents don't use" + (" (the sanction)" if society in UNUSED_BY else "") + ".")
    lines = [
        f"# {experiment['name']}", "",
        "Generated when the experiment was frozen (src/final_runs.py); see docs/final_training.md for the procedure.", "",
        "## What was trained", "",
        f"- Societies: {', '.join(experiment['societies'])} (homogeneous), each with training seeds {experiment['seeds']}: "
        f"{len(experiment['societies']) * len(experiment['seeds'])} training runs.",
        scenario,
        *reused,
        f"- Training config: `{FROZEN_CONFIG}` ({how}, sha256 {frozen['sha256'][:16]}...): learning rate {config.learning_rate}, gamma {config.gamma}, epsilon "
        f"decay {config.epsilon_decay}, target update every {config.target_update_interval} steps, replay buffer "
        f"{config.max_experiences}, batch {config.batch_size}, {config.hidden_units} hidden units, {sanction}.",
        f"- Training stops when learning has converged (src/convergence.py), or at episode {experiment['convergence_max_episodes']}; "
        f"checkpoints every {experiment['checkpoint_every']} episodes; {experiment['num_threads']} thread per run.",
        f"- Tests (after training is verified): {', '.join(tests)}; test seed {experiment['test_seed']}, "
        f"{experiment['test_episodes']} episodes, norms {'on (' + experiment['norms_module'] + ')' if _yes(experiment['norms']) else 'off'}.",
        f"- Code: commit {manifest['git_commit']}" + (" with uncommitted changes (--allow-dirty)" if manifest["allow_dirty"] else "") + "."
        + "".join(f" Before {h['until']}: commit {h['git_commit']} (refrozen: {h['reason']})." for h in manifest.get("code_history", [])),
        *[f"- Tests amended {a['time']} (before any had started): " + ", ".join(f"{key} {old} -> {new}" for key, (old, new) in
          a["changed"].items()) + f" ({a['reason']})." for a in manifest.get("test_amendments", [])],
        f"- Frozen {manifest['frozen']} on {manifest['machine']['hostname']} ({manifest['machine']['architecture']}, "
        f"Python {manifest['packages']['python']}, TensorFlow {manifest['packages'].get('tensorflow')}).", "",
        "## How to", "",
        f"- Run locally (from the repository): `python run.py experiments {file} --max-workers 8`. Complete runs are skipped, incomplete "
        "ones continued from their checkpoints; failed ones are retried only with `--retry-failed` (their log kept).",
        f"- Run on Isambard: `python run.py experiments {file} --job-scripts [--time HH:MM:SS --account A --partition P --setup FILE]`, then "
        f"from this folder `sbatch jobs/<society>.sh` for each society; resubmit a script to continue its incomplete seeds.",
        f"- Status: `python run.py experiments {file} --status` writes `status.md`.",
        f"- Verify, once training is done: `python run.py experiments {file} --verify` (marks training complete; testing waits for it).",
        f"- Every run's exact command is in `manifest.json` ({{python}}, {{repo}} and {{experiment}} stand for the machine's own).", "",
        "## Where everything is", "",
        "- `train/<society>/seed_<s>/`: `run.json` (settings, machine, versions, commit), `status.json`, `run.log`, `checkpoint/` (networks, "
        "replay buffers, progress), `reports/` (episode reports and the convergence record).",
        "- `test/<condition>/<society>/train_seed_<s>/`: the same for each test run (agent and episode reports, norms).",
        "- `analysis/`: analyses of this experiment. `jobs/`: job scripts, their logs (`jobs/logs/`) and the local runner's logs.",
    ]
    with open(os.path.join(experiment["folder"], "README.md"), "w") as file:
        file.write("\n".join(lines) + "\n")


# --- command line (python run.py experiments <file> ...) ---

def main(path, args):
    experiment = load(path)
    try:
        if args.freeze:
            freeze(experiment, allow_dirty=args.allow_dirty)
            return 0
        if args.refreeze:
            refreeze(experiment, args.refreeze)
            return 0
        if args.relocate:
            relocate(experiment, os.path.abspath(args.relocate[0]), args.relocate[1])
            return 0
        if args.amend_tests:
            amend_tests(experiment, args.amend_tests)
            return 0
        if args.preflight:
            problems, _ = preflight(experiment, episodes=args.preflight_episodes)
            return 1 if problems else 0
        if args.status:
            path = write_status(experiment)
            print(open(path).read())
            return 0
        if args.verify:
            return 1 if verify(experiment) else 0
        if args.job_scripts:
            setup = []
            if args.setup:
                with open(args.setup) as file:
                    setup = [line.rstrip("\n") for line in file]
            for script in job_scripts(experiment, args.time, args.cpus_per_task, args.account, args.partition, setup,
                                      mem_per_cpu=args.mem_per_cpu):
                print(script)
            return 0
        if args.list:
            manifest = read_manifest(experiment)
            for r in manifest["runs"]:
                print(" ".join(expand(r["command"], experiment["folder"])))
            return 0
        outcomes = run(experiment, args.max_workers, args.phase, args.only, args.retry_failed)
        return 1 if any(s.startswith("failed") for s in outcomes.values()) else 0
    except FinalRunError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
