"""
Running runs: what the experiment runner (src/experiments.py), the final runs (src/final_runs.py) and the sweeps (src/sweep/) share once
each has planned its runs. A run is a run.py command and the folder it records itself in (src/run_record.py); this module starts it as a
process of its own with its output in a log, passes a stop signal on to it, watches it while it runs (e.g. a sweep's early stopping),
and runs many at a time.

    launch(command, log_path)                              -> the run's exit code, once it ends; the run has one OpenMP and BLAS
                                                              thread (run_environment), whatever the job's OMP_NUM_THREADS
    launch(command, log_path, watch=check, poll_seconds=s)  -> also calls check() every s seconds; if it gives a reason, the run is asked
                                                              to stop (SIGTERM: run.py stops at the end of its episode) and the reason
                                                              is returned with the code
    in_pool(items, go, max_workers)                         -> go(item) for each item (yielded in order), at most max_workers at once
    Launcher()(command, run_folder, log_path)              -> a run launched and its state afterwards (its status file's, or failed if
                                                              it exited with an error without saying so); the runners' launcher
    skip_reason(state, retry_failed)                        -> why a run in that state isn't launched (complete, running elsewhere, failed
                                                              and not to be retried), or None
    keep_failed_log(run_folder)                             a failed run's log moved aside before it is retried, so it is kept
    forward_stop_signals()                                  SIGTERM and SIGUSR1 to this process are passed on to every run it started
    slurm_header(job_name, ntasks, cpus_per_task, time_limit, ...) -> a Slurm job script's #SBATCH lines (Isambard 3 Grace)
    expand(command, places)                                 a planned command for this machine: each {name} in it replaced by places[name]
                                                              (e.g. {python}, {repo}, and the experiment's or sweep's folder)
"""
import datetime
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from .run_record import LOG_FILE, read_status

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#Slurm job scripts (final_runs.job_scripts, the sweep's --list), for Isambard 3 Grace (docs/isambard3.md): every Isambard system's
#longest walltime, and memory for each CPU until the partition's default is known
MAX_JOB_HOURS = 24
#the thread counts each launched run gets (run_environment)
RUN_THREAD_VARIABLES = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
DEFAULT_MEM_PER_CPU = "4G"


def slurm_header(job_name, ntasks, cpus_per_task, time_limit, mem_per_cpu=DEFAULT_MEM_PER_CPU, account=None, partition=None):
    """
    A job script's first lines: one node (never the whole node, nor a GPU), ntasks runs of cpus_per_task CPUs, logs per job in
    jobs/logs/, and SIGUSR1 ten minutes before the time limit (each run then stops at the end of its episode, with a checkpoint).
    Refuses (ValueError) a time limit over MAX_JOB_HOURS
    """
    hours, minutes, seconds = (int(part) for part in time_limit.split(":"))
    if hours * 3600 + minutes * 60 + seconds > MAX_JOB_HOURS * 3600:
        raise ValueError(f"--time {time_limit} is over {MAX_JOB_HOURS}:00:00")
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_name}", "#SBATCH --nodes=1", f"#SBATCH --ntasks={ntasks}",
             f"#SBATCH --cpus-per-task={cpus_per_task}", f"#SBATCH --mem-per-cpu={mem_per_cpu}", f"#SBATCH --time={time_limit}",
             "#SBATCH --output=jobs/logs/%x_%j.out", "#SBATCH --signal=B:USR1@600"]
    lines += [f"#SBATCH --account={account}"] if account else []
    lines += [f"#SBATCH --partition={partition}"] if partition else []
    return lines
STOP_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)
#run.py's exit code for a run that stopped when asked to (at the end of its episode, its status "stopped")
STOPPED_EXIT_CODE = 3

_processes = set()
_lock = threading.Lock()
_stopping = []


def stopping():
    """Whether this process has been asked to stop (a signal forwarded by forward_stop_signals)"""
    return bool(_stopping)


def _forward(signum, frame):
    _stopping.append(signum)
    with _lock:
        for process in list(_processes):
            process.send_signal(signum)


def forward_stop_signals():
    for stop_signal in STOP_SIGNALS:
        signal.signal(stop_signal, _forward)


def run_environment(environment=None):
    """
    A run's environment variables: this process's, with OpenMP's and the BLAS libraries' threads at 1, as every run launched here is
    given one CPU. Not left to the job: the setup file (configs/slurm/isambard3_setup.sh) sets OMP_NUM_THREADS to the task's CPUs, so in
    a job running many runs in one task (the test phase, --max-workers 32) each run would otherwise start a thread for every one of them
    """
    return {**(os.environ if environment is None else environment), **{variable: "1" for variable in RUN_THREAD_VARIABLES}}


def launch(command, log_path, cwd=REPO, watch=None, poll_seconds=30, popen=subprocess.Popen):
    """
    Run command as a process of its own (in run_environment()), appending its output to log_path; returns its exit code, or with watch
    (a function returning a reason to stop, or None), (exit code, reason)
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    reason = None
    with open(log_path, "a") as log:
        process = popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=run_environment())
        with _lock:
            _processes.add(process)
            #a stop signal that came while the process was starting (before it was added) is passed on to it now
            if _stopping:
                process.send_signal(_stopping[-1])
        try:
            if watch is None:
                code = process.wait()
            else:
                while process.poll() is None:
                    time.sleep(poll_seconds)
                    reason = watch()
                    if reason is not None:
                        process.terminate()
                        process.wait()
                        break
                code = process.returncode
        finally:
            with _lock:
                _processes.discard(process)
            #if waiting failed (e.g. interrupted), the process isn't left running unwatched
            if process.poll() is None:
                process.terminate()
    return code if watch is None else (code, reason)


class Launcher:
    """
    A runner's launcher: a run's command as a process of its own (passed a stop signal, SIGTERM or SIGUSR1, once forward_stop_signals is
    on), and the run's state afterwards from its folder's status file: complete, stopped (asked to stop), or failed, also when it exited
    with an error without writing so (e.g. an invalid setting, refused before its folder was entered)
    """
    @property
    def stopping(self):
        return stopping()

    def __call__(self, command, run_folder, log_path):
        code = launch(command, log_path)
        state = read_status(run_folder)
        if code not in (0, STOPPED_EXIT_CODE) and state not in ["failed", "stopped"]:
            state = "failed"
        return state


def skip_reason(state, retry_failed=False):
    """Why a run in state (read_status's, or a runner's own) isn't launched, or None: it is complete, another process is running it, or
    it failed and failed runs aren't retried"""
    if state == "complete":
        return "complete (skipped)"
    if state == "running":
        return "running (skipped: another process is running it)"
    if state == "failed" and not retry_failed:
        return "failed (skipped: pass --retry-failed to retry it)"
    return None


def in_pool(items, go, max_workers=1):
    """go(item) for every item, at most max_workers at a time: yields the results in the items' order, each as soon as it is there"""
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        yield from pool.map(go, items)


def keep_failed_log(run_folder):
    """Move a failed run's log aside before it is retried, so it is kept"""
    log = os.path.join(run_folder, LOG_FILE)
    if os.path.exists(log):
        os.replace(log, os.path.join(run_folder, f"run_failed_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.log"))


def expand(command, places):
    """A planned command (kept with {python}, {repo} and its folder's placeholder, so a folder can be copied to another machine) for this
    machine: each {name} replaced by places[name]"""
    expanded = []
    for part in command:
        for name, value in places.items():
            part = part.replace("{" + name + "}", value)
        expanded.append(part)
    return expanded
