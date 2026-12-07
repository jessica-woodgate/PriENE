"""The shared runner (src/process_pool.py): launching a run with its log, watching it, a pool of runs, keeping a failed run's log"""
import os
import signal
import sys
import time

import pytest

from src import process_pool


def test_a_run_is_launched_with_its_output_in_its_log_and_its_exit_code_returned(tmp_path):
    log = str(tmp_path / "logs" / "run.log")
    assert process_pool.launch([sys.executable, "-c", "print('hello'); raise SystemExit(3)"], log, cwd=str(tmp_path)) == 3
    assert "hello" in open(log).read()


def test_a_run_has_one_openmp_and_blas_thread_whatever_the_jobs_omp_num_threads(tmp_path, monkeypatch):
    """A job running many runs in one task (the test phase) has OMP_NUM_THREADS at the task's CPUs (configs/slurm/isambard3_setup.sh)"""
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    monkeypatch.setenv("PRIENE_TEST_KEPT", "yes")
    log = str(tmp_path / "run.log")
    show = "import os; print([os.environ.get(v) for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'PRIENE_TEST_KEPT']])"
    assert process_pool.launch([sys.executable, "-c", show], log, cwd=str(tmp_path)) == 0
    assert "['1', '1', '1', 'yes']" in open(log).read()
    assert os.environ["OMP_NUM_THREADS"] == "32"


def test_a_watched_run_is_stopped_when_the_watch_gives_a_reason(tmp_path):
    marker = tmp_path / "stop"
    calls = []

    def watch():
        calls.append(1)
        return "too many deaths" if marker.exists() or len(calls) >= 2 else None

    started = time.time()
    code, reason = process_pool.launch([sys.executable, "-c", "import time; time.sleep(30)"], str(tmp_path / "run.log"), cwd=str(tmp_path),
                                 watch=watch, poll_seconds=0.1)
    assert reason == "too many deaths" and code is not None and time.time() - started < 20


def test_a_watched_run_that_ends_by_itself_has_no_reason(tmp_path):
    code, reason = process_pool.launch([sys.executable, "-c", "pass"], str(tmp_path / "run.log"), cwd=str(tmp_path), watch=lambda: None,
                                 poll_seconds=0.05)
    assert (code, reason) == (0, None)


def test_the_pool_gives_every_result_in_order_running_several_at_once():
    import threading
    running, most = [0], [0]
    lock = threading.Lock()

    def go(item):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.3)
        with lock:
            running[0] -= 1
        return item * 10
    assert list(process_pool.in_pool(range(4), go, max_workers=4)) == [0, 10, 20, 30]
    #several ran at the same time (however loaded the machine is)
    assert most[0] > 1


def test_a_failed_runs_log_is_kept_before_it_is_retried(tmp_path):
    (tmp_path / "run.log").write_text("the earlier attempt")
    process_pool.keep_failed_log(str(tmp_path))
    kept = [name for name in os.listdir(tmp_path) if name.startswith("run_failed_")]
    assert len(kept) == 1 and (tmp_path / kept[0]).read_text() == "the earlier attempt" and not (tmp_path / "run.log").exists()
    process_pool.keep_failed_log(str(tmp_path))


def test_a_stop_signal_is_passed_on_to_running_runs(tmp_path):
    previous = {s: signal.getsignal(s) for s in process_pool.STOP_SIGNALS}
    try:
        process_pool.forward_stop_signals()
        script = ("import signal, sys, time\n"
                  "signal.signal(signal.SIGTERM, lambda *a: (open('got', 'w').write('term'), sys.exit(3)))\n"
                  "open('ready', 'w').close()\n"
                  "time.sleep(30)\n")
        import threading
        result = {}
        thread = threading.Thread(target=lambda: result.update(code=process_pool.launch([sys.executable, "-c", script], str(tmp_path / "run.log"),
                                                                                    cwd=str(tmp_path))))
        thread.start()
        for _ in range(200):
            if (tmp_path / "ready").exists():
                break
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)
        thread.join(20)
        assert result["code"] == 3 and (tmp_path / "got").read_text() == "term" and process_pool.stopping()
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
        process_pool._stopping.clear()


def test_a_planned_command_is_expanded_for_this_machine():
    command = ["{python}", "{repo}/run.py", "train", "--run-folder", "{sweep}/A1/config_c01/seed_201/train"]
    assert process_pool.expand(command, {"python": "/py", "repo": "/repo", "sweep": "/runs/harvest/harvest_sweep_learning"}) == [
        "/py", "/repo/run.py", "train", "--run-folder", "/runs/harvest/harvest_sweep_learning/A1/config_c01/seed_201/train"]


def _run_writing(status, code):
    """A stand-in run.py: writes its status (if any) in the run folder given, and exits with code"""
    write = ("from src.run_record import write_status; import sys; write_status(sys.argv[1], %r); " % status) if status else ""
    return [sys.executable, "-c", write + f"raise SystemExit({code})"]


def test_the_launcher_gives_a_runs_state_from_its_status_and_exit_code(tmp_path):
    launcher = process_pool.Launcher()
    cases = [("complete", 0, "complete"), ("stopped", process_pool.STOPPED_EXIT_CODE, "stopped"), ("failed", 1, "failed"),
             #exited with an error without saying so (e.g. refused before entering its folder), or said running and exited with one
             (None, 2, "failed"), ("running", 1, "failed")]
    for i, (status, code, state) in enumerate(cases):
        folder = tmp_path / f"run_{i}"
        folder.mkdir()
        assert launcher(_run_writing(status, code) + [str(folder)], str(folder), str(tmp_path / "logs" / f"{i}.log")) == state, (status, code)
    assert launcher.stopping == process_pool.stopping()


def test_a_run_is_skipped_when_complete_running_elsewhere_or_failed_unless_retried():
    assert process_pool.skip_reason("complete") == "complete (skipped)"
    assert process_pool.skip_reason("running").startswith("running (skipped")
    assert process_pool.skip_reason("failed").startswith("failed (skipped")
    assert process_pool.skip_reason("failed", retry_failed=True) is None
    for state in ["not started", "incomplete", "stopped"]:
        assert process_pool.skip_reason(state) is None


class Process:
    """A stand-in process that records the signals it is sent; wait() raises if given an exception"""
    def __init__(self, raises=None):
        self.signals, self.terminated, self.raises, self.returncode = [], False, raises, None

    def send_signal(self, signum):
        self.signals.append(signum)

    def terminate(self):
        self.terminated = True

    def poll(self):
        return None if not self.terminated else -15

    def wait(self):
        if self.raises:
            raise self.raises
        return 0


def test_a_run_started_after_a_stop_signal_arrived_is_asked_to_stop_too(tmp_path, monkeypatch):
    monkeypatch.setattr(process_pool, "_stopping", [signal.SIGTERM])
    process = Process()
    process_pool.launch(["x"], str(tmp_path / "run.log"), popen=lambda *a, **k: process)
    assert process.signals == [signal.SIGTERM]


def test_a_run_whose_wait_fails_isnt_left_running(tmp_path):
    process = Process(raises=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        process_pool.launch(["x"], str(tmp_path / "run.log"), popen=lambda *a, **k: process)
    assert process.terminated and process not in process_pool._processes


def test_a_slurm_header_is_one_grace_node_with_memory_per_cpu_and_refuses_over_24_hours():
    lines = process_pool.slurm_header("job", 3, 1, "12:00:00", account="acct", partition="grace")
    assert lines[0] == "#!/bin/bash" and all(line.startswith("#SBATCH ") for line in lines[1:])
    for line in ["#SBATCH --job-name=job", "#SBATCH --nodes=1", "#SBATCH --ntasks=3", "#SBATCH --cpus-per-task=1", "#SBATCH --time=12:00:00",
                 "#SBATCH --mem-per-cpu=4G", "#SBATCH --output=jobs/logs/%x_%j.out", "#SBATCH --signal=B:USR1@600",
                 "#SBATCH --account=acct", "#SBATCH --partition=grace"]:
        assert line in lines
    assert not any("gpu" in line or "--exclusive" in line for line in lines)
    assert "#SBATCH --mem-per-cpu=8G" in process_pool.slurm_header("job", 3, 1, "12:00:00", mem_per_cpu="8G")
    with pytest.raises(ValueError, match="over 24"):
        process_pool.slurm_header("job", 3, 1, "24:00:01")
