"""
Names run.py gives a harvest run's outputs and, with --output-root, its folder's condition; shared with the experiment runner
(src/experiments.py), which must know where each run it launches will be. They are defined in src/runs/naming.py (every name a run has,
docs/run_interface.md §2.9), and imported here so existing imports keep working.
"""
from .runs.naming import harvest_condition, scenario_file_string  # noqa: F401
