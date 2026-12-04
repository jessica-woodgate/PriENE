"""
The environment plug-in interface (docs/learning_sweep.md §3.2): everything about an environment the learning-parameter sweep needs, and
nothing else. The engine (src/sweep/engine/) runs the same method for every environment; a new environment is a new plug-in.
"""


class Environment:
    #what it is called, and its flag in python run.py sweep
    name = None
    flag = None
    #its training scenario and fixed settings (run.py's flags for them: train_flags, validate_flags); the smoke run's changes to them
    training_settings = {}
    smoke_settings = {}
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
    validation_episodes = 500
    #the plug-in's measured data (e.g. the random policy's reward), frozen with the sweep
    data_file = None
    #the primary metrics (columns of episode_table) the score is made from, each relative to c00's; reported metrics are shown, not ranked
    primary_metrics = []
    reported_metrics = []
    #the shared degeneracy checks' thresholds this environment sets (src/sweep/engine/degeneracy.py THRESHOLDS)
    thresholds = {}

    def train_flags(self):
        """run.py train's flags for the training scenario and settings (a baseline society)"""
        raise NotImplementedError

    def validate_flags(self):
        """run.py test's flags for validating in the training scenario (no learning, no exploration)"""
        raise NotImplementedError

    def check_episode(self, exploration_episodes):
        """
        The training episode at which the early-stopping check is made (docs/learning_sweep.md §1, §9.3): E + 500; for an environment with a
        fixed budget shorter than that, half-way through its greedy part, E + (budget - E) / 2
        """
        late = exploration_episodes + 500
        episodes = self.budget.get("episodes")
        return late if episodes is None else min(late, exploration_episodes + (episodes - exploration_episodes) // 2)

    def failure(self, report, check):
        """Why a run fails at its early-stopping check (report: its episode report up to the check episode), or None"""
        return None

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
        tiny.validation_episodes = 5
        tiny.ranges = {"learning_rate": {"log_uniform": [1.0e-4, 1.0e-3]}, "gamma": [0.9, 0.95], "exploration_episodes": [10, 20],
                       "target_update_interval": [50, 100], "max_experiences": [25000, 100000]}
        tiny.fine = {"hidden_units": [64, 128], "batch_size": [32, 64]}
        tiny.thresholds = {"max_action_share": 1.0}
        tiny.degenerate = lambda measures: []
        return tiny
