"""
Running a calibration stage's runs (src/process_pool.py), a training run before its rollout, at most workers at a time: on this machine
(run_stage), or on Slurm (job_scripts: one script per society, each of its chains a job step that runs run_stage for that chain only).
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


def _ready_chains(spec, stage, only=None):
    """A stage's chains (only those whose first run is in only, if given), once the stage can start and its parts are written"""
    problem = plan.not_ready(spec, stage)
    if problem:
        raise plan.PlanError(f"stage {stage} can't start: {problem}")
    found = chains(plan.stage_runs(spec, stage))
    if only:
        unknown = sorted(set(only) - {chain[0].id for chain in found})
        if unknown:
            raise plan.PlanError(f"--only {unknown}: not the first run of a chain in stage {stage} (--stage {stage} --list shows them)")
        found = [chain for chain in found if chain[0].id in only]
    plan.write_parts(spec)
    return found


def run_stage(spec, stage, workers=1, retry_failed=False, launch=None, log=print, only=None):
    """Run a stage's runs (only the chains starting with the runs in only, if given); returns {run id: state or why it wasn't run}"""
    found = _ready_chains(spec, stage, only)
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

    for _ in process_pool.in_pool(found, go, workers):
        pass
    return outcomes


def job_scripts(spec, stage, time_limit="24:00:00", cpus_per_task=1, mem_per_cpu=process_pool.DEFAULT_MEM_PER_CPU, account=None,
                partition=None, setup=(), python=None):
    """
    One Slurm script per society of a stage in <folder>/jobs/ (submitted from the calibration's folder: sbatch jobs/stage<k>_<society>.sh),
    its chains (a training run and its rollouts, by seed) as concurrent job steps, each python run.py calibrate <spec> --stage k --only
    <chain's first run>. Slurm sends SIGUSR1 ten minutes before the time limit; the script passes it on, and a training run stops at the
    end of its episode with a checkpoint, so resubmitting the script continues it (complete runs are skipped). Returns the scripts' paths
    """
    found = _ready_chains(spec, stage)
    python = python or sys.executable
    by_society = {}
    for chain in found:
        by_society.setdefault(chain[0].society, []).append(chain)
    os.makedirs(os.path.join(spec.folder, "jobs", "logs"), exist_ok=True)
    paths = []
    for society, society_chains in by_society.items():
        lines = process_pool.slurm_header(f"{spec.name}_stage{stage}_{society}", len(society_chains), cpus_per_task, time_limit, mem_per_cpu,
                                          account, partition)
        lines += ["", f"# Stage {stage}, {society}: each chain (a training run and its rollouts) a concurrent job step. Submit from the "
                  f"calibration's folder:", f"#   cd {spec.folder} && sbatch jobs/stage{stage}_{society}.sh",
                  "# Resubmitting continues incomplete runs and skips complete ones.", "set -u", *setup, f"REPO={REPO}", f"PYTHON={python}",
                  f"SPEC={spec.path}", "", "# ten minutes before the time limit: ask every run to stop at the end of its episode, after saving a checkpoint",
                  "trap 'echo \"$(date): time limit near, stopping the runs\"; kill -TERM $(jobs -p) 2>/dev/null' USR1", ""]
        lines += [f"srun --ntasks=1 --cpus-per-task={cpus_per_task} --exclusive \"$PYTHON\" \"$REPO/run.py\" calibrate \"$SPEC\" "
                  f"--stage {stage} --only {chain[0].id} &" for chain in society_chains]
        lines += ["", "# wait returns early when the trap runs; wait again for the runs to save and stop", "wait", "wait", ""]
        path = os.path.join(spec.folder, "jobs", f"stage{stage}_{society}.sh")
        with open(path, "w") as file:
            file.write("\n".join(lines))
        os.chmod(path, 0o755)
        paths.append(path)
    return paths
