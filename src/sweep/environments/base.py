"""
The environment plug-in interface (docs/learning_sweep.md §3.2): everything about an environment the learning-parameter sweep needs, and
nothing else. The engine (src/sweep/engine/) runs the same method for every environment; a new environment is a new plug-in.

What every plug-in shares is here: run.py's flags, built from the run interface's fields (src/run_interface/); the random policy's
reward, read from the plug-in's data file; and the early-stopping check's NaN-loss test, before the plug-in's own (failure_of).
"""
import json
import math
import os

import pandas as pd

from ..engine import SweepError


def run_flags(values):
    """run.py's flags for field values (by the run interface's field names; a bool as y or n)"""
    from src.run_interface.resolve import every_field
    fields = every_field()
    flags = []
    for name, value in values.items():
        if name not in fields:
            raise SweepError(f"{name} isn't a run.py field (src/run_interface/)")
        flags += [fields[name].flag, fields[name].text(value)]
    return flags


class Environment:
    #what it is called, and its flag in python run.py sweep
    name = None
    flag = None
    #its training scenario and fixed settings, by the run interface's field names (run.py's flags are built from them); the smoke run's
    #changes to them; and which of them validation is given too (the others come from the checkpoint), with its own
    training_settings = {}
    smoke_settings = {}
    validated_with = ()
    validation_settings = {}
    #the prefix of its runs' report files (Fruit Market's are fm_...)
    report_prefix = ""
    #c00's learning parameters (the learning part of this training config), and the fixed rewards and sanction parts (src/training_config.py
    #compose; rewards_config None for an environment whose rewards are its own)
    learning_config = None
    rewards_config = None
    sanction_config = None
    #the coarse ranges swept (A1), narrowed from the engine's defaults with reasons in the plug-in's docstring; the fine values (A2)
    ranges = {}
    fine = {"hidden_units": [64, 128, 256], "batch_size": [32, 64, 128]}
    #training length: {until_converged: true, cap: n} (src/convergence.py), or {episodes: n} for a fixed budget
    budget = {"until_converged": True, "cap": 10000}
    #the confirmation step A3 (src/sweep/engine/configurations.py): None, or A2's best configurations (configurations: how many) trained
    #again with budget, e.g. until converged when A1 and A2 had a fixed budget
    confirmation = None
    validation_episodes = 500
    #early stopping: the check is after_floor episodes after epsilon reaches its floor (check_episode); window: the episodes before the
    #check the plug-in's own test looks at (failure_of)
    early_stopping = {"after_floor": 500}
    #the plug-in's measured data (e.g. the random policy's reward), frozen with the sweep
    data_file = None
    #the primary metrics (columns of episode_table) the score is made from, each relative to c00's; reported metrics are shown, not ranked
    primary_metrics = []
    reported_metrics = []
    #the shared degeneracy checks' thresholds this environment sets (src/sweep/engine/degeneracy.py THRESHOLDS), and the limits of its own
    #(degenerate)
    thresholds = {}
    degenerate_limits = {}
    #step S (docs/learning_sweep.md §16), screening candidates on ethics societies: None if this environment can't be screened; else
    #survival, the primary metric a late collapse is judged by (a run living under the cell's median times the sweep's collapse_ratio);
    #deaths, the run-level measure (measures) of validation deaths per episode; not_failures, degenerate reasons (degenerate) that don't
    #fail a run in step S
    screen = None

    def train_flags(self, agent_type="baseline"):
        """run.py train's flags: the training scenario and settings, a society of agent_type (baseline but in step S), data written"""
        return run_flags({**self.training_settings, "agent_types": agent_type, "write_data": True})

    def validate_flags(self, agent_type="baseline"):
        """run.py test's flags for validating in the training scenario (no learning, no exploration), norms not written"""
        return run_flags({**{name: self.training_settings[name] for name in self.validated_with}, "agent_types": agent_type,
                          "write_data": True, "norms": False, **self.validation_settings})

    def check_episode(self, exploration_episodes):
        """
        The training episode at which the early-stopping check is made (docs/learning_sweep.md §1, §9.3): E + after_floor; for an
        environment with a fixed budget shorter than that, half-way through its greedy part, E + (budget - E) / 2
        """
        late = exploration_episodes + self.early_stopping["after_floor"]
        episodes = self.budget.get("episodes")
        return late if episodes is None else min(late, exploration_episodes + (episodes - exploration_episodes) // 2)

    def failure(self, report, check):
        """Why a run fails at its early-stopping check (report: its episode report up to the check episode), or None: a NaN or infinite
        loss so far, then the plug-in's own test (failure_of)"""
        loss = pd.to_numeric(report["mean_loss"], errors="coerce")
        if (~loss.apply(math.isfinite)).any():
            return f"the loss is NaN or infinite by episode {check}"
        return self.failure_of(report, check)

    def failure_of(self, report, check):
        """The plug-in's own early-stopping test (after the NaN-loss one), or None"""
        return None

    def random_policy_reward(self):
        """The random policy's mean reward, from the plug-in's data file (None without one)"""
        if not self.data_file or not os.path.exists(self.data_file):
            return None
        with open(self.data_file) as file:
            return json.load(file).get("random_policy_mean_reward")

    def measure_random_policy(self):
        """Measure the random policy's reward and write it to the plug-in's data file (python run.py sweep <flag> --measure-random)"""
        raise SweepError(f"{self.name} can't measure its random policy's reward")

    def episode_table(self, validate_folder):
        """One row per validation episode: the column episode, then the primary and reported metrics"""
        raise NotImplementedError

    def measures(self, validate_folder):
        """The validation's run-level measures: max_action_share (src/sweep/engine/metrics.py), and the environment's own"""
        raise NotImplementedError

    def degenerate(self, measures):
        """The environment's own reasons a run's policy is degenerate (the shared ones are the engine's), from measures"""
        return []

    def smoke(self):
        """
        This environment as the smoke run sweeps it (python run.py sweep <flag> --smoke): the whole pipeline with tiny budgets, 30 training
        episodes and 5 validation episodes in smoke_settings' scenario, over small ranges. 30 episodes don't make a sensible policy (agents
        hoard or never eat), and the smoke run checks the pipeline, not the policies, so it ranks every configuration whatever its policy:
        no action share is too high, and the environment's own degeneracy checks are off
        """
        import copy
        tiny = copy.copy(self)
        tiny.training_settings = {**self.training_settings, **self.smoke_settings}
        tiny.budget = {"episodes": 30}
        if self.confirmation:
            tiny.confirmation = {**self.confirmation, "budget": {"until_converged": True, "cap": 40}}
        tiny.validation_episodes = 5
        tiny.ranges = {"learning_rate": {"log_uniform": [1.0e-4, 1.0e-3]}, "gamma": [0.9, 0.95], "exploration_episodes": [10, 20],
                       "target_update_interval": [50, 100], "max_experiences": [25000, 100000]}
        tiny.fine = {"hidden_units": [64, 128], "batch_size": [32, 64]}
        tiny.thresholds = {"max_action_share": 1.0}
        tiny.degenerate = lambda measures: []
        return tiny
