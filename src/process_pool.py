"""
Running runs: what the experiment runner (src/experiments.py), the final runs (src/final_runs.py) and the sweeps (src/sweep/) share once
each has planned its runs. A run is a run.py command and the folder it records itself in (src/run_record.py); this module starts it as a
process of its own with its output in a log, passes a stop signal on to it, watches it while it runs (e.g. a sweep's early stopping),
and runs many at a time.

    launch(command, log_path)                              -> the run's exit code, once it ends
    launch(command, log_path, watch=check, poll_seconds=s)  -> also calls check() every s seconds; if it gives a reason, the run is asked
                                                              to stop (SIGTERM: run.py stops at the end of its episode) and the reason
                                                              is returned with the code
    in_pool(items, go, max_workers)                         -> go(item) for each item (yielded in order), at most max_workers at once
    keep_failed_log(run_folder)                             a failed run's log moved aside before it is retried, so it is kept
    forward_stop_signals()                                  SIGTERM and SIGUSR1 to this process are passed on to every run it started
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
from .run_record import LOG_FILE

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOP_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)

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


def launch(command, log_path, cwd=REPO, watch=None, poll_seconds=30, popen=subprocess.Popen):
    """
    Run command as a process of its own, appending its output to log_path; returns its exit code, or with watch (a function returning a
    reason to stop, or None), (exit code, reason)
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    reason = None
    with open(log_path, "a") as log:
        process = popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        with _lock:
            _processes.add(process)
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
    return code if watch is None else (code, reason)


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
