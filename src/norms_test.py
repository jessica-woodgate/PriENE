"""
Testing a frozen training experiment's networks again, without retraining (docs/norms_analysis.md, Running the experiments): the norms
analysis's pilot, whose step logs choose the antecedent, and later its final and sensitivity runs. One experiment file (kind: norms_test),
frozen before any run starts, as the final experiments are (src/final_runs.py), whose freezing, run folders, launcher and checksums it
shares.

    python run.py experiments configs/experiments/harvest_norms_pilot.yaml --freeze        # validate, copy the file, record commit and the
                                                                                          # training experiment's state, write manifest.json
    python run.py experiments configs/experiments/harvest_norms_pilot.yaml --list          # every run's command
    python run.py experiments configs/experiments/harvest_norms_pilot.yaml --max-workers 8 # run what isn't complete
    python run.py experiments configs/experiments/harvest_norms_pilot.yaml --status        # status.md, from the run folders only
    python run.py experiments configs/experiments/harvest_norms_pilot.yaml --job-scripts --time 01:00:00 --setup FILE
                                                                                          # Isambard: one Slurm script per society in
                                                                                          # jobs/; then sbatch jobs/<society>.sh

An experiment file:
    kind: norms_test
    name: harvest_norms_pilot           # the folder is <output_root>/harvest/<name>/
    output_root: runs
    training_experiment: runs/harvest/harvest_final   # a frozen final experiment whose training is verified: its frozen training config
                                        # and checkpoints are read, never written
    purpose: norms_pilot                # final or norms_pilot: the test seed must be that purpose's (configs/seeds.yaml)
    societies: [baseline, ...]          # the training experiment's, or some of them
    seeds: [1, 2, 3, 4, 5]              # likewise
    test_seed: 6000
    test_episodes: 200
    norms: y
    norms_module: rule_based
    norms_config: null                  # the norms settings: a norms config (configs/norms/<file>.yaml, relative to the repository), passed
                                        # to every run as --norms-config; null: the norm code's own. One that names an antecedent artefact
                                        # must pin it with antecedent_sha256. Freezing records its settings and the artefact's SHA-256, and
                                        # a launch refuses if they have changed
    log_steps: y                        # the step logs (src/step_log.py) the antecedent is chosen from
    num_threads: 1
    tests:                              # the training experiment's test conditions, or some of them
      - {scenario: basic, seasons: n}

The experiment folder, <output_root>/harvest/<name>/: README.md, run.yaml (the frozen experiment file), manifest.json, status.md, and
test/<condition>/<society>/train_seed_<s>/ for each run (run.json, status.json, run.log, reports/). Each run's command reaches the training
experiment by a path relative to this folder ({experiment}/../harvest_final/...), so the two folders can be copied together to another
machine. At every launch the code, packages and run.yaml must be the frozen ones, the training experiment's manifest unchanged since
freezing, and every checkpoint file the one its training was verified with (final_runs.checksum_changes).
"""
import datetime
import os
import sys

import yaml

from . import final_runs, freezing, process_pool
from .run_interface import seeds
from .run_record import STATUS_FILE, read_status, _read_json, _write_json

KIND = "norms_test"
ENVIRONMENT = final_runs.ENVIRONMENT
KEYS = {"kind", "name", "output_root", "training_experiment", "purpose", "societies", "seeds", "test_seed", "test_episodes", "norms",
        "norms_module", "norms_config", "log_steps", "num_threads", "tests"}
PURPOSES = ["final", "norms_pilot"]
FROZEN_EXPERIMENT = final_runs.FROZEN_EXPERIMENT
MANIFEST = final_runs.MANIFEST


class NormsTestError(ValueError):
    pass


def is_norms_test(path):
    with open(path) as file:
        experiment = yaml.safe_load(file)
    return isinstance(experiment, dict) and experiment.get("kind") == KIND


def _training(path):
    """The training experiment in path: its frozen experiment file and manifest (refused unless training is verified)"""
    folder = final_runs._repo_path(path)
    manifest = _read_json(os.path.join(folder, MANIFEST))
    if manifest is None or manifest.get("kind") != final_runs.KIND:
        raise NormsTestError(f"training_experiment {path}: not a frozen final experiment (no {MANIFEST} of kind {final_runs.KIND})")
    if not manifest.get("training_complete") or not manifest.get("checkpoint_checksums"):
        raise NormsTestError(f"training_experiment {path}: its training isn't verified (python run.py experiments <its file> --verify)")
    with open(os.path.join(folder, FROZEN_EXPERIMENT)) as file:
        frozen = yaml.safe_load(file)
    return folder, frozen, manifest


def load(path):
    """The experiment file in path, validated (NormsTestError says why not)"""
    with open(path) as file:
        experiment = yaml.safe_load(file)
    if not isinstance(experiment, dict) or experiment.get("kind") != KIND:
        raise NormsTestError(f"{path} isn't a norms test experiment file (kind: {KIND})")
    missing, unknown = KEYS - set(experiment), set(experiment) - KEYS
    if missing or unknown:
        raise NormsTestError(f"{path}: " + "; ".join(([f"missing {sorted(missing)}"] if missing else []) +
                                                     ([f"unknown settings {sorted(unknown)}"] if unknown else [])))
    if not str(experiment["name"]).startswith(ENVIRONMENT + "_"):
        raise NormsTestError(f"name {experiment['name']}: an experiment is named {ENVIRONMENT}_<purpose> (docs/data_layout.md)")
    if experiment["purpose"] not in PURPOSES:
        raise NormsTestError(f"purpose {experiment['purpose']}: one of {PURPOSES}")
    problems = seeds.problems(experiment["seeds"], experiment["test_seed"], experiment["purpose"])
    if experiment["test_seed"] not in seeds.test_seeds(experiment["purpose"]):
        #the pilot's episodes must never be the final tests' (configs/seeds.yaml): its own seed, not merely an unreserved one
        problems.append(f"test seed {experiment['test_seed']} isn't {experiment['purpose']}'s (configs/seeds.yaml: "
                        f"{seeds.test_seeds(experiment['purpose'])})")
    if problems:
        raise NormsTestError("; ".join(problems))
    for key in ["test_episodes", "num_threads"]:
        if not isinstance(experiment[key], int) or experiment[key] < 1:
            raise NormsTestError(f"{key} must be a positive whole number")
    for key in ["norms", "log_steps"]:
        if experiment[key] not in ["y", "n", True, False]:
            raise NormsTestError(f"{key} must be y or n")
    if experiment["norms_module"] not in final_runs.NORMS_MODULES:
        raise NormsTestError(f"norms_module must be one of {final_runs.NORMS_MODULES}")
    if experiment["norms_config"] is not None:
        _check_norms_config(experiment)
    training_folder, trained, manifest = _training(experiment["training_experiment"])
    for key in ["societies", "seeds"]:
        extra = [value for value in experiment[key] if value not in trained[key]]
        if extra or len(set(experiment[key])) != len(experiment[key]):
            raise NormsTestError(f"{key} {experiment[key]}: each once, and the training experiment's ({trained[key]})")
    trained_tests = {final_runs.test_condition(t): t for t in trained["tests"]}
    for test in experiment["tests"]:
        try:
            final_runs._check_condition(test, final_runs.TEST_KEYS, "test")
        except final_runs.FinalRunError as error:
            raise NormsTestError(str(error)) from None
        if trained_tests.get(final_runs.test_condition(test)) != test:
            raise NormsTestError(f"test {test}: not one of the training experiment's test conditions ({list(trained_tests)})")
    names = [final_runs.test_condition(t) for t in experiment["tests"]]
    if len(set(names)) != len(names):
        raise NormsTestError(f"tests repeat a condition: {names}")
    experiment["path"] = os.path.abspath(path)
    experiment["folder"] = final_runs.experiment_folder(experiment["output_root"], experiment["name"])
    experiment["training_folder"] = training_folder
    experiment["num_agents"] = trained["train"]["num_agents"]
    return experiment


def _check_norms_config(experiment):
    """
    The experiment's norms config (a repository-relative path, src/norms_config.py), refused unless rule-based norms are tracked, it
    loads, and an antecedent artefact it names is pinned by its SHA-256: the final and sensitivity runs must say which artefact they
    describe norms with, and a refitted artefact at the same path must not slip in unnoticed
    """
    from . import norms_config
    path = experiment["norms_config"]
    if not isinstance(path, str) or os.path.isabs(path):
        raise NormsTestError(f"norms_config {path!r}: a path relative to the repository (configs/norms/...), or null")
    if not final_runs._yes(experiment["norms"]) or experiment["norms_module"] != "rule_based":
        raise NormsTestError("norms_config: only for rule-based norms (norms: y, norms_module: rule_based)")
    try:
        config = norms_config.load(final_runs._repo_path(path))
    except (OSError, ValueError) as error:
        raise NormsTestError(f"norms_config {path}: {error}") from None
    if not config.legacy_antecedent and config.antecedent_sha256 is None:
        raise NormsTestError(f"norms_config {path}: give antecedent_sha256, the SHA-256 of {config.antecedent}, so the runs name one "
                             "artefact and no other")
    try:
        config.record()
    except (OSError, ValueError) as error:
        raise NormsTestError(f"norms_config {path}: {error}") from None


def norms_config_record(experiment):
    """What freezing records of the norms config (None without one): its path, SHA-256 and every setting (norms_config.run_record),
    checked again at every launch"""
    if experiment["norms_config"] is None:
        return None
    from . import norms_config
    record = norms_config.run_record(final_runs._repo_path(experiment["norms_config"]))
    return {**record, "file": experiment["norms_config"]}


def training_path(experiment):
    """The training experiment's folder, relative to this experiment's (as commands reach it)"""
    return os.path.relpath(experiment["training_folder"], experiment["folder"])


def scenario_flags(test, num_agents):
    """
    final_runs' flags for a test condition, without --layout. A norms test runs homogeneous societies only, and with --yes run.py refuses
    a condition that doesn't apply: --layout is only a mixed society's (src/harvest/run_scenarios.py). final_runs' commands give it
    because they run without --yes, where run.py ignores it; harvest_final's frozen manifest keeps those commands, so final_runs is
    left as it is
    """
    flags = final_runs._scenario_flags(test, num_agents)
    if "--layout" in flags:
        i = flags.index("--layout")
        del flags[i:i + 2]
    return flags


def plan(experiment):
    """Every run: its id (its folder, relative to the experiment folder), mode, society, seed, condition and command"""
    training = "{experiment}/" + training_path(experiment)
    norms = (["--norms", "y", "--norms-module", experiment["norms_module"]] if final_runs._yes(experiment["norms"]) else ["--norms", "n"])
    if experiment["norms_config"] is not None:
        norms += ["--norms-config", "{repo}/" + experiment["norms_config"]]
    runs = []
    for test in experiment["tests"]:
        condition = final_runs.test_condition(test)
        for society in experiment["societies"]:
            for seed in experiment["seeds"]:
                run_id = f"test/{condition}/{society}/train_seed_{seed}"
                trained = f"train/{society}/seed_{seed}"
                command = ["{python}", "{repo}/run.py", "test", "--yes", "--purpose", experiment["purpose"], "--run-folder",
                           "{experiment}/" + run_id, "--experiment", experiment["name"], "--num-threads", str(experiment["num_threads"]),
                           "--training-config", f"{training}/{final_runs.FROZEN_CONFIG}", "--seed", str(seed), "--test-seed",
                           str(experiment["test_seed"]), "--test-episodes", str(experiment["test_episodes"]), "--checkpoint",
                           f"{training}/{trained}", *scenario_flags(test, experiment["num_agents"]), "--society-mix",
                           "homogeneous", "--agent-type", society, "--write-data", "y", *norms, "--render", "n", "--log-steps",
                           "y" if final_runs._yes(experiment["log_steps"]) else "n"]
                runs.append({"id": run_id, "mode": "test", "society": society, "seed": seed, "condition": condition, "command": command,
                             "trained": trained})
    return runs


def manifest_path(experiment):
    return os.path.join(experiment["folder"], MANIFEST)


def read_manifest(experiment):
    manifest = _read_json(manifest_path(experiment))
    if manifest is None:
        raise NormsTestError(f"{experiment['name']} isn't frozen: run python run.py experiments {experiment['path']} --freeze first")
    return manifest


def _training_record(experiment):
    folder = experiment["training_folder"]
    manifest = _read_json(os.path.join(folder, MANIFEST))
    return {"folder": training_path(experiment), "manifest_sha256": freezing.sha256(os.path.join(folder, MANIFEST)),
            "training_config_sha256": freezing.sha256(os.path.join(folder, final_runs.FROZEN_CONFIG)),
            "trained_commits": sorted(final_runs.trained_commits(manifest))}


def freeze(experiment, allow_dirty=False, repo=final_runs.REPO, log=print):
    """Freeze the experiment before any run starts; returns the manifest"""
    folder = experiment["folder"]
    if os.path.exists(manifest_path(experiment)):
        raise NormsTestError(f"{folder} is already frozen: a changed experiment needs a new name, never an edited frozen one")
    try:
        commit, dirty = freezing.git_state(repo)
    except freezing.FreezeError as error:
        raise NormsTestError(str(error)) from None
    if dirty and not allow_dirty:
        raise NormsTestError(f"uncommitted changes to code: {dirty}. Commit them first (or pass --allow-dirty, which is recorded)")
    os.makedirs(os.path.join(folder, "test"), exist_ok=True)
    os.makedirs(os.path.join(folder, "analysis"), exist_ok=True)
    frozen_file = os.path.join(folder, FROZEN_EXPERIMENT)
    with open(experiment["path"], "rb") as source, open(frozen_file, "wb") as target:
        target.write(source.read())
    try:
        state = freezing.frozen_state({FROZEN_EXPERIMENT: frozen_file}, repo, allow_dirty)
    except freezing.FreezeError as error:
        raise NormsTestError(str(error)) from None
    state["files"][FROZEN_EXPERIMENT]["source"] = os.path.relpath(experiment["path"], repo)
    manifest = {"experiment": experiment["name"], "kind": KIND, "frozen": datetime.datetime.now().isoformat(timespec="seconds"), **state,
                "training_experiment": _training_record(experiment),
                **({"norms_config": norms_config_record(experiment)} if experiment["norms_config"] is not None else {}),
                "paths": "relative to the experiment folder; in commands {python}, {repo} and {experiment} are the running machine's",
                "runs": plan(experiment)}
    _write_json(manifest_path(experiment), manifest)
    write_readme(experiment, manifest)
    log(f"Frozen {experiment['name']} at commit {commit[:10]}: {len(manifest['runs'])} runs in {folder}")
    return manifest


def check_frozen(experiment, repo=final_runs.REPO):
    """Refuse (NormsTestError) unless the code, packages, experiment file, runs and training experiment are as frozen; returns the manifest"""
    manifest = read_manifest(experiment)
    folder = experiment["folder"]
    try:
        problems = freezing.changes(manifest, {name: os.path.join(folder, name) for name in manifest["files"]}, repo)
    except freezing.FreezeError as error:
        raise NormsTestError(str(error)) from None
    if freezing.sha256(experiment["path"]) != manifest["files"][FROZEN_EXPERIMENT]["sha256"]:
        problems.append(f"{experiment['path']} differs from the frozen {FROZEN_EXPERIMENT}: a changed experiment needs a new name")
    if plan(experiment) != manifest["runs"]:
        problems.append("the experiment's runs differ from the frozen manifest's")
    if _training_record(experiment) != manifest["training_experiment"]:
        problems.append(f"the training experiment ({experiment['training_folder']}) has changed since this experiment was frozen")
    try:
        norms = norms_config_record(experiment)
    except (OSError, ValueError) as error:
        norms = f"unreadable ({error})"
    if norms != manifest.get("norms_config"):
        #the norms config, a file it extends, or its antecedent artefact changed: the runs would describe norms differently
        problems.append(f"the norms config {experiment['norms_config']} (its settings, or its antecedent artefact) has changed since this "
                        "experiment was frozen")
    if problems:
        raise NormsTestError("refusing to run: " + "; ".join(problems))
    return manifest


def run(experiment, max_workers=1, only=None, retry_failed=False, launch=None, log=print, repo=final_runs.REPO,
        check_checkpoints=True):
    """
    Run the manifest's runs that aren't complete, at most max_workers at a time (only: just these run ids). A complete run is skipped, an
    incomplete or stopped one restarted (its earlier outputs moved aside), a failed one retried only with retry_failed. Returns {id: state}
    """
    manifest = check_frozen(experiment, repo)
    if check_checkpoints:
        #the networks tested must be the ones the training experiment verified
        training = {"folder": experiment["training_folder"]}
        changed = final_runs.checksum_changes(training, _read_json(os.path.join(experiment["training_folder"], MANIFEST)))
        if changed:
            raise NormsTestError("refusing to test: " + "; ".join(changed))
    folder = experiment["folder"]
    launch = launch or final_runs.Launcher()
    if isinstance(launch, final_runs.Launcher):
        process_pool.forward_stop_signals()
    runs = manifest["runs"]
    if only:
        unknown = set(only) - {r["id"] for r in runs}
        if unknown:
            raise NormsTestError(f"no runs {sorted(unknown)} in the manifest")
        runs = [r for r in runs if r["id"] in only]

    def go(r):
        if getattr(launch, "stopping", False):
            return r, "not run: stopping"
        state = read_status(os.path.join(folder, r["id"]))
        skipped = process_pool.skip_reason(state, retry_failed)
        if skipped:
            return r, skipped
        if state == "failed":
            final_runs.keep_failed_log(os.path.join(folder, r["id"]))
        log(f"starting {r['id']}" + (f" ({state})" if state != "not started" else ""))
        return r, launch(folder, r, final_runs.runner_log(folder, r))

    outcomes = {}
    for r, state in process_pool.in_pool(runs, go, max_workers):
        outcomes[r["id"]] = state
        log(f"{r['id']}: {state}")
    counts = {}
    for state in outcomes.values():
        counts[state.split(" (")[0]] = counts.get(state.split(" (")[0], 0) + 1
    log(f"{len(outcomes)} runs: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    write_status(experiment)
    return outcomes


def write_status(experiment):
    """status.md: the runs' states by condition, from the run folders only"""
    folder = experiment["folder"]
    rows = []
    for r in plan(experiment):
        run_folder = os.path.join(folder, r["id"])
        rows.append({**r, "status": read_status(run_folder), "error": (_read_json(os.path.join(run_folder, STATUS_FILE)) or {}).get("error", "")})
    states = sorted({r["status"] for r in rows})
    lines = [f"# {experiment['name']}: status", "", f"Written {datetime.datetime.now().isoformat(sep=' ', timespec='minutes')}, from the run "
             "folders only.", "", "| condition | " + " | ".join(states) + " |", "|---|" + "---|" * len(states)]
    for condition in sorted({r["condition"] for r in rows}):
        lines.append(f"| {condition} | " + " | ".join(str(sum(r["condition"] == condition and r["status"] == s for r in rows))
                                                  for s in states) + " |")
    problems = [r for r in rows if r["status"] in ["failed", "incomplete", "stopped"]]
    if problems:
        lines += ["", "Runs to look at:", ""] + [f"- {r['id']}: {r['status']} {r['error']}".rstrip() for r in problems]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "status.md")
    writing = f"{path}.{os.getpid()}.writing"
    with open(writing, "w") as file:
        file.write("\n".join(lines) + "\n")
    os.replace(writing, path)
    return path


def job_scripts(experiment, time_limit="24:00:00", cpus_per_task=1, account=None, partition=None, setup=(), repo=final_runs.REPO,
                python=None, mem_per_cpu=process_pool.DEFAULT_MEM_PER_CPU):
    """
    One Slurm script per society in jobs/ (submitted by hand from the experiment folder: sbatch jobs/<society>.sh), as the final
    experiments' (final_runs.job_scripts): each training seed a concurrent job step, running that seed's networks in every condition in
    turn through the runner, so the frozen state and checkpoints are checked and complete runs skipped. Slurm sends SIGUSR1 ten minutes
    before the time limit and the script passes it on; a test run stopped part-way is restarted from its start when the script is
    resubmitted (a test has no checkpoint to continue from). Returns the scripts' paths
    """
    manifest = read_manifest(experiment)
    try:
        process_pool.slurm_header("", 1, 1, time_limit)
    except ValueError as error:
        raise NormsTestError(str(error)) from None
    folder = experiment["folder"]
    os.makedirs(os.path.join(folder, "jobs", "logs"), exist_ok=True)
    python = python or sys.executable
    frozen = os.path.join(folder, FROZEN_EXPERIMENT)
    paths = []
    for society in experiment["societies"]:
        lines = process_pool.slurm_header(f"{experiment['name']}_{society}", len(experiment["seeds"]), cpus_per_task, time_limit,
                                          mem_per_cpu, account, partition)
        lines += ["", f"# {society}'s test runs: each training seed's network in every condition, the seeds as concurrent job steps.",
                  f"# Submit from the experiment folder:   cd {folder} && sbatch jobs/{society}.sh",
                  "# Resubmitting skips complete runs and restarts any stopped part-way.",
                  "set -u", *setup, f"REPO={repo}", f"PYTHON={python}", f"EXPERIMENT_FILE={frozen}", "",
                  "# ten minutes before the time limit: ask every run to stop",
                  "trap 'echo \"$(date): time limit near, stopping the runs\"; kill -TERM $(jobs -p) 2>/dev/null' USR1", ""]
        for seed in experiment["seeds"]:
            ids = [r["id"] for r in manifest["runs"] if r["society"] == society and r["seed"] == seed]
            lines.append(f"srun --ntasks=1 --cpus-per-task={cpus_per_task} --exclusive \"$PYTHON\" \"$REPO/run.py\" experiments "
                         f"\"$EXPERIMENT_FILE\" --only {' '.join(ids)} &")
        lines += ["", "# wait returns early when the trap runs; wait again for the runs to stop", "wait", "wait", ""]
        path = os.path.join(folder, "jobs", f"{society}.sh")
        with open(path, "w") as file:
            file.write("\n".join(lines))
        os.chmod(path, 0o755)
        paths.append(path)
    return paths


def write_readme(experiment, manifest):
    file = os.path.relpath(experiment["path"], final_runs.REPO)
    tests = [final_runs.test_condition(t) for t in experiment["tests"]]
    lines = [f"# {experiment['name']}", "",
             "Generated when the experiment was frozen (src/norms_test.py); see docs/norms_analysis.md, Running the experiments.", "",
             "## What is tested", "",
             f"- The networks of `{manifest['training_experiment']['folder']}` (read, never written): societies "
             f"{', '.join(experiment['societies'])}, training seeds {experiment['seeds']}.",
             f"- Conditions: {', '.join(tests)}; purpose {experiment['purpose']}, test seed {experiment['test_seed']}, "
             f"{experiment['test_episodes']} episodes; norms {'on (' + experiment['norms_module'] + ')' if final_runs._yes(experiment['norms']) else 'off'}; "
             f"step logs {'on' if final_runs._yes(experiment['log_steps']) else 'off'}; {len(manifest['runs'])} runs.",
             "- Norms config: " + (f"`{experiment['norms_config']}` (settings and antecedent SHA-256 in manifest.json)"
                                   if experiment["norms_config"] else "none (the norm code's defaults)") + ".",
             f"- Code: commit {manifest['git_commit']}" + (" with uncommitted changes (--allow-dirty)" if manifest["allow_dirty"] else "") + ".",
             "", "## How to", "",
             f"- Run (from the repository): `python run.py experiments {file} --max-workers 8`; complete runs are skipped.",
             f"- Run on Isambard: `python run.py experiments {file} --job-scripts [--time HH:MM:SS --account A --partition P --setup FILE]`, "
             "then from this folder `sbatch jobs/<society>.sh` for each society; resubmitting skips complete runs.",
             f"- Status: `python run.py experiments {file} --status` writes `status.md`.",
             "- Choose the antecedent from the step logs: `python -m src.data_analysis.antecedent_selection <this folder> --workers 8`."]
    with open(os.path.join(experiment["folder"], "README.md"), "w") as out:
        out.write("\n".join(lines) + "\n")


def main(path, args):
    try:
        experiment = load(path)
        for flag, given in [("--refreeze", args.refreeze), ("--relocate", args.relocate), ("--amend-tests", args.amend_tests),
                            ("--preflight", args.preflight), ("--verify", args.verify)]:
            if given:
                raise NormsTestError(f"{flag} is for final experiments (kind: final_training), not norms tests")
        if args.freeze:
            freeze(experiment, allow_dirty=args.allow_dirty)
            return 0
        if args.status:
            print(open(write_status(experiment)).read())
            return 0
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
            for r in read_manifest(experiment)["runs"]:
                print(" ".join(final_runs.expand(r["command"], experiment["folder"])))
            return 0
        outcomes = run(experiment, args.max_workers, args.only, args.retry_failed)
        return 1 if any(s.startswith("failed") for s in outcomes.values()) else 0
    except NormsTestError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
