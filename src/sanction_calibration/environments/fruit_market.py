"""
The Fruit Market adapter (docs/sanction_calibration.md §2.1): the substrate's defaults as the learning-parameter sweep trains them
(16 players, 1,000 steps, grappling on, need well-being, attributed sanction, global observation, homogeneous;
src/sweep/environments/fruit_market.py). Training runs until converged (src/convergence.py CRITERIA), capped at 2,000 episodes as the
sweep's step A3 (14 Dec 2026; before, it ran for its config's episodes, planned when Fruit Market had no convergence monitor). The substrate
isn't reproducible from its seed (B31, docs/fruit_market_design.md §2.10), so episodes aren't paired across societies. The observer's
hook is FruitMarketModel.step (model.sanction_observer), which also counts grapples.
"""
from src.fruit_market import substrate as fm
from src.sweep.environments.base import run_flags
from .base import until_converged_flags
from src.sweep.environments.fruit_market import FruitMarket as FruitMarketPlugin

#Fruit Market's actions by the substrate's own components (decided 8 Dec 2026)
ACTION_TYPES = {"noop": [0], "move": list(fm.MOVE_ACTIONS), "turn": list(fm.TURN_ACTIONS), "eat": sorted(fm.EAT_ACTIONS),
                "grapple": list(fm.GRAPPLING_ACTIONS), "cancel": [fm.CANCEL_ACTION],
                "offer": list(range(fm.FIRST_OFFER_ACTION, fm.NUM_ACTIONS))}
HARMFUL = ("hold_attempts", "shove_attempts", "pull_attempts", "grapple_connects")


class FruitMarket:
    name = "fruit_market"
    paired_episodes = False
    harmful = HARMFUL

    def scenario_settings(self):
        return dict(FruitMarketPlugin.training_settings)

    def scenario_flags(self):
        return run_flags(self.scenario_settings())

    def training_length_flags(self):
        #until converged (src/convergence.py), capped at 2,000 episodes as the sweep's step A3 trained (14 Dec 2026), as harvest's adapter
        return until_converged_flags(2000)

    def action_types(self, num_agents):
        return {name: list(indices) for name, indices in ACTION_TYPES.items()}

    def attach_observer(self, model, observer):
        model.sanction_observer = observer
