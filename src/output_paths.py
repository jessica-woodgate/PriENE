"""
Where a run writes its reports and checkpoints, relative to the folder it runs in.

Every run through run.py works in a run folder of its own (src/run_interface/execute.py, docs/data_layout.md) and uses its layout:
reports/ and checkpoint/. A model built directly (as the tests and benchmarks do) writes, by default, reports to data/results/current_run/
and training checkpoints to data/model_variables/trained/<name>/ (see src/checkpoints.py), relative to the folder it runs in. Paths are
read when they are used (results_dir()), so a run switches layout once, before its model is built.
"""
RESULTS_DIR = "data/results/current_run/"
RUN_FOLDER_RESULTS_DIR = "reports/"
RUN_FOLDER_CHECKPOINT_DIR = "checkpoint/"

_layout = {"results": RESULTS_DIR, "run_folder": False}


def results_dir():
    """The folder reports are written to (and read from), ending in /"""
    return _layout["results"]


def run_folder_layout():
    """Whether this run uses a run folder's own layout (reports/ and checkpoint/)"""
    return _layout["run_folder"]


def use_run_folder_layout(on=True):
    _layout["results"] = RUN_FOLDER_RESULTS_DIR if on else RESULTS_DIR
    _layout["run_folder"] = on
