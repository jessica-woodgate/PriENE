"""
Where a run writes its reports and checkpoints, relative to the folder it runs in.

By default reports go to data/results/current_run/ and training checkpoints to data/model_variables/trained/<name>/ (see
src/checkpoints.py). A run given run.py's --run-folder (the final experiments, src/final_runs.py) uses its folder's own layout instead:
reports/ and checkpoint/. Paths are read when they are used (results_dir()), so a run switches layout once, before its model is built.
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
