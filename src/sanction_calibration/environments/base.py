"""
What the calibration needs to know about an environment (docs/sanction_calibration_plan.md §2.1), and nothing else: building and seeding
the environment, loading checkpoints and running episodes stay with run.py; an adapter says which flags build the calibration scenario,
where existing reference runs are, how training ends, how actions group into types, and where the observer hooks in.
"""
from typing import Protocol


def until_converged_flags(cap):
    """run.py's flags to train until converged, stopping at cap: --until-converged is a switch (no value), as the sweep and the
    experiments pass it (src/sweep/engine/runs.py, src/experiments.py), so not through run_flags, which gives every bool a y or n"""
    return ["--until-converged", "--convergence-max-episodes", str(cap)]


class CalibrationEnvironment(Protocol):
    #"harvest", "fruit_market": the run-folder parent (runs/<name>/) and the artefact's name
    name: str
    #whether every society faces the same episodes of a test seed (False for Fruit Market: B31), so the bootstrap pairs them
    paired_episodes: bool
    #the harmful-action counts the observer records
    harmful: tuple

    def scenario_settings(self) -> dict:
        """The calibration scenario's settings, by the run interface's field names (the environment's training scenario)"""

    def scenario_flags(self) -> list:
        """run.py flags that build the calibration scenario; seeding is the caller's"""

    def training_length_flags(self) -> list:
        """How a candidate's training ends"""

    def action_types(self, num_agents) -> dict:
        """Action indices grouped by type, for the by-type random society (a society of num_agents)"""

    def attach_observer(self, model, observer) -> None:
        """Connect the observer to the model's hook"""
