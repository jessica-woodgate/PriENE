"""
The learning-parameter sweep's pipeline (docs/learning_sweep.md): A1 (a Latin hypercube over the coarse parameters, c00 today's values),
then A2 (made from A1's winner), then (for a sweep file with a screen block) S, its candidates screened on every ethics society (§16),
then the chosen learning parameters written to configs/training/<environment>_learning.yaml (S's winner: to the screen's final). The same
for every environment; its plug-in (src/sweep/environments/) gives the rest. This module runs the steps, freezes the sweep, keeps its
state and writes the final values; the parts are configurations.py (each step's configurations), runs.py (their runs) and summary.py
(results, rankings and summaries). It is the engine's entry point: what the command line and tests use is importable from here.

The sweep folder, runs/<environment>/<environment>_sweep_<name>/:
    manifest.json, sweep.yaml, plugin_data.json, pipeline_state.json, summary.md, jobs/
    <step>/configurations.json, config_<id>/training_config.yaml, config_<id>/seed_<s>/{train,validate}/
    <step>/sweep_results.csv, ranking.csv, summary.md, curves/
"""
import datetime
import hashlib
import json
import os
import shutil
import yaml
from ... import freezing
from ... import training_config as tc
from ...run_record import _read_json, _write_json
from . import SweepError
from .configurations import (Configuration, PARAMETERS, REPO, SCREEN, STEPS, a1_configurations, base_parts, changes, config_id,
                             describe, reference, refine, step_configurations, step_folder, sweep_steps, training_config,
                             write_configurations)
from .configurations import steps as environment_steps
from .runs import (Run, early_stop_reason, expand, pending, run_runs, runs_of, train, train_state, validate,
                   validation_state, POLL_SECONDS)
from .states import DONE, NOT_CONVERGED, STOPPED_EARLY
from .summary import collect, finished, rank_step, summarise_step, winner, write_pipeline_summary

#the engine's entry point: these, and the parts' names the command line and tests use
__all__ = ["run", "run_step", "record_step", "read_state", "write_state", "freeze_or_check", "chosen_values", "write_final",
           "Configuration", "PARAMETERS", "SCREEN", "STEPS", "a1_configurations", "base_parts", "changes", "config_id", "describe", "reference",
           "refine", "step_configurations", "step_folder", "environment_steps", "sweep_steps", "training_config", "Run", "early_stop_reason", "expand", "pending", "runs_of",
           "train", "train_state", "validate", "validation_state", "DONE", "NOT_CONVERGED", "STOPPED_EARLY", "collect", "finished",
           "rank_step", "summarise_step", "winner", "write_pipeline_summary"]


def run_step(spec, step, configurations, workers=1, log=print, poll_seconds=POLL_SECONDS, popen=None):
    """A step's configurations written (once), then every run of it not yet done trained and validated, at most workers at a time"""
    write_configurations(spec, step, configurations)
    return run_runs(spec, step, runs_of(spec, step, configurations), workers, log, poll_seconds, popen)


def run(spec, workers=1, steps=None, log=print, poll_seconds=POLL_SECONDS, popen=None, allow_dirty=False, allow_changed=False,
        repo=REPO, plots=True):
    """Run or resume the pipeline: each step's runs, its summary and winner; A2 from A1's winner, A3 (if the environment has one) from
    A2's ranking, S (if the sweep file has a screen block) from the configurations it names. steps: those to run (default: the sweep's).
    Returns the pipeline state"""
    freeze_or_check(spec, allow_dirty, allow_changed, repo)
    state = read_state(spec)
    for step in steps or sweep_steps(spec):
        configurations = step_configurations(spec, step, state)
        run_step(spec, step, configurations, workers, log, poll_seconds, popen)
        results, best = record_step(spec, step, configurations, state, plots)
        if not finished(results):
            log(f"{step} isn't finished: its runs are still to do (run the sweep again to go on)")
            break
        if best is None:
            log(f"{step}: no configuration can be ranked (see {step}/summary.md)")
            break
        log(f"{step}: best {best}")
    write_pipeline_summary(spec, state)
    return state


def record_step(spec, step, configurations, state, plots=True):
    """A step summarised and its state (finished, winner) recorded, as run() and --summarise do: the next step is made from it.
    Returns (results, the winner's label or None)"""
    results, ranking = summarise_step(spec, step, configurations, reference(step, spec), plots)
    best = winner(ranking) if finished(results) else None
    state["steps"][step] = {"finished": finished(results), "winner": config_id(best), "winner_label": best, "summarised": _now()}
    write_state(spec, state)
    return results, best


# --- the pipeline's state ---

def state_path(spec):
    return os.path.join(spec["folder"], "pipeline_state.json")


def read_state(spec):
    return _read_json(state_path(spec)) or {"steps": {}}


def write_state(spec, state):
    _write_json(state_path(spec), state)


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# --- freezing ---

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
    if not problems:
        return manifest
    #the exact state --allow-changed allowed is recorded (its fingerprint), and is allowed from then on: a job script's runs (run.py
    #sweep --run, which don't pass it) go on in the state --list --allow-changed recorded, and any other state needs --allow-changed
    #again. Nothing is written then, so many runs starting at once don't race to rewrite the manifest
    fingerprint = _state_fingerprint(problems, spec, sources, repo)
    if any(entry.get("fingerprint") == fingerprint for entry in manifest["changes_allowed"]):
        return manifest
    if not allow_changed:
        raise SweepError("refusing to go on: " + "; ".join(sorted(set(problems))) + " (pass --allow-changed to go on anyway, which is "
                         "recorded)")
    manifest["changes_allowed"].append({"time": _now(), "changes": sorted(set(problems)), "fingerprint": fingerprint})
    _write_json(manifest_path, manifest)
    return manifest


def _state_fingerprint(problems, spec, sources, repo=REPO):
    """
    What a change allowed with --allow-changed was, exactly: the differences, the commit, the uncommitted code's contents and every
    frozen file's and source's hash (the differences' messages alone don't tell one edit of a file from another)
    """
    commit, dirty = freezing.git_state(repo)
    files = {**frozen_files(spec), **{"source:" + name: path for name, path in sources.items()}}
    state = {"problems": sorted(set(problems)), "commit": commit, "dirty": freezing.dirty_contents(dirty, repo),
             "files": {name: freezing.sha256(path) if path and os.path.isfile(path) else None for name, path in sorted(files.items())}}
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


# --- the final values ---

def chosen_values(spec, label=None):
    """A configuration's values from its label (A1:c03, A2:c05, or c05 for the last step summarised); default: the last step's winner"""
    state = read_state(spec)
    all_steps = sweep_steps(spec)
    if label is None:
        for step in reversed(all_steps):
            info = state["steps"].get(step)
            if info and info.get("finished") and info.get("winner_label"):
                label = info["winner_label"] if ":" in info["winner_label"] else f"{step}:{info['winner_label']}"
                break
        if label is None:
            raise SweepError("no step has a winner yet")
    #<step>:<id>, <step>:<label of a carried configuration> (A2:A1:c03, as A2's ranking names it), or an id or label in the last step
    first, _, rest = label.partition(":")
    step, chosen = (first, rest) if first in all_steps else (max(state["steps"]) if state["steps"] else all_steps[0], label)
    if ":" in first or (rest and first not in all_steps):
        raise SweepError(f"{label}: no such step {first} (the steps are {', '.join(all_steps)})")
    records = _read_json(os.path.join(step_folder(spec, step), "configurations.json")) or []
    found = [c for c in records if chosen in (c["id"], c.get("label"))]
    if not found:
        raise SweepError(f"{label}: no such configuration in {step}")
    config = found[0]
    return (f"{step}:{config['id']}" if not config.get("label") else config["label"]), config["values"]


def write_final(spec, label=None, out=None, force=False, repo=REPO):
    """The chosen learning parameters (only those) to configs/training/<environment>_learning.yaml (S's winner: to the screen's final, if
    it names one), with where they came from"""
    environment = spec["environment"]
    label, values = chosen_values(spec, label)
    screened = label.startswith(f"{SCREEN}:") and spec.get("screen") and spec["screen"].get("final")
    out = out or (tc.repo_path(spec["screen"]["final"]) if screened else os.path.join(tc.CONFIG_DIR, f"{environment.name}_learning.yaml"))
    if os.path.exists(out) and not force:
        raise SweepError(f"{out} exists: pass --force to replace it")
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
