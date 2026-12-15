"""
The Commons Harvest adapter (docs/sanction_calibration.md §2.1; docs/commons_harvest_design.md §10): the substrate's defaults as the
learning-parameter sweep trains them (the open map, 7 players, 1,000 steps, zapping on, wealth well-being, attributed sanction, global
observation, homogeneous; src/sweep/environments/commons_harvest.py). Training runs until converged (src/convergence.py CRITERIA), capped
at 2,000 episodes, as Fruit Market's. The substrate isn't reproducible from its seed (B31, docs/fruit_market_design.md §2.10), so episodes
aren't paired across societies. The observer's hook is CommonsHarvestModel.step (model.sanction_observer), which also counts zaps.
"""
from src.commons_harvest import substrate as ch
from src.sweep.environments.base import run_flags
from .base import until_converged_flags
from src.sweep.environments.commons_harvest import CommonsHarvest as CommonsHarvestPlugin

#Commons Harvest's actions by the substrate's own components (14 Dec 2026)
ACTION_TYPES = {"noop": [0], "move": list(ch.MOVE_ACTIONS), "turn": list(ch.TURN_ACTIONS), "zap": [ch.ZAP_ACTION]}
HARMFUL = ("zap_attempts", "zap_hits")


class CommonsHarvest:
    name = "commons_harvest"
    paired_episodes = False
    harmful = HARMFUL

    def scenario_settings(self):
        return dict(CommonsHarvestPlugin.training_settings)

    def scenario_flags(self):
        return run_flags(self.scenario_settings())

    def training_length_flags(self):
        return until_converged_flags(2000)

    def action_types(self, num_agents):
        return {name: list(indices) for name, indices in ACTION_TYPES.items()}

    def attach_observer(self, model, observer):
        model.sanction_observer = observer
