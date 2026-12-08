"""
Running a calibration stage's runs on this machine (src/process_pool.py), a training run before its rollout, at most workers at a time.
A complete run is skipped, so running a stage again resumes it; a failed one is retried only with retry_failed, and a rollout whose
training failed isn't started.
"""
import os
import sys

from src import process_pool
from . import plan

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def expand(spec, command):
    return process_pool.expand(list(command), {"python": sys.executable, "repo": REPO, "calibration": spec.folder})


def runner_log(spec, run):
    return os.path.join(spec.folder, "jobs", "runner_logs", run.id.replace("/", "__") + ".log")


def chains(runs):
    """Each training run followed by every rollout that needs it (one chain, so no two workers start the same run), and every other run
    alone"""
    ids = {run.id for run in runs}
    needing = {}
    for run in runs:
        if run.after in ids:
            needing.setdefault(run.after, []).append(run)
    return [[run, *needing.get(run.id, [])] for run in runs if run.after not in ids]


def run_stage(spec, stage, workers=1, retry_failed=False, launch=None, log=print):
    """Run a stage's runs; returns {run id: state or why it wasn't run}"""
    problem = plan.not_ready(spec, stage)
    if problem:
        raise plan.PlanError(f"stage {stage} can't start: {problem}")
    plan.write_parts(spec)
    launch = launch or process_pool.Launcher()
    if isinstance(launch, process_pool.Launcher):
        process_pool.forward_stop_signals()
    outcomes = {}

    def go(chain):
        for run in chain:
            if getattr(launch, "stopping", False):
                outcomes[run.id] = "not run: stopping"
                return
            state = plan.state(spec, run)
            skipped = process_pool.skip_reason(state, retry_failed)
            if skipped:
                outcomes[run.id] = skipped
                if state != "complete" and run.kind == "train":
                    return
                continue
            if state == "failed":
                process_pool.keep_failed_log(run.folder(spec))
            log(f"starting {run.id}" + (f" ({state})" if state != "not started" else ""))
            os.makedirs(os.path.dirname(runner_log(spec, run)), exist_ok=True)
            outcomes[run.id] = launch(expand(spec, run.command), run.folder(spec), runner_log(spec, run))
            log(f"{run.id}: {outcomes[run.id]}")
            #a rollout needs its training run complete; one rollout failing doesn't stop the others
            if outcomes[run.id] != "complete" and run.kind == "train":
                return

    for _ in process_pool.in_pool(chains(plan.stage_runs(spec, stage)), go, workers):
        pass
    return outcomes
