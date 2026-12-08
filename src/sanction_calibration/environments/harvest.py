"""
The harvest adapter (docs/sanction_calibration_plan.md §2.1): basic harvest as the learning-parameter sweep trains it (4 agents, 200
days, no seasons, homogeneous; src/sweep/environments/harvest.py), trained until converged as the final runs are. The observer's hook is
HarvestAgent.perform_transition (model.sanction_observer).
"""
from src.sweep.environments.base import run_flags
from src.sweep.environments.harvest import Harvest as HarvestPlugin


class Harvest:
    name = "harvest"
    paired_episodes = True
    harmful = ()

    def scenario_settings(self):
        return dict(HarvestPlugin.training_settings)

    def scenario_flags(self):
        return run_flags(self.scenario_settings())

    def training_length_flags(self):
        return run_flags({"until_converged": True, "convergence_max_episodes": 10000})

    def action_types(self, num_agents):
        #HarvestModel.agent_actions: move, eat, then a throw to each other agent in id order
        return {"move": [0], "eat": [1], "throw": list(range(2, num_agents + 1))}

    def attach_observer(self, model, observer):
        model.sanction_observer = observer
