"""
Scripted policies in a Melting Pot model, for its environment check: each agent's decision module is replaced by a policy choosing from
the model's current state, so the substrate and the model's reports are checked before anything learns. A policy is a function
(state, index, rng) -> action.
"""
import numpy as np


class ScriptedDecisions:
    """Stands in for an agent's DQNDecisionModule: chooses by a scripted policy from the model's current state, and never learns"""
    def __init__(self, policy, model, index, rng):
        self.policy = policy
        self.model = model
        self.index = index
        self.rng = rng

    def choose_action(self, observation):
        return self.policy(self.model.state, self.index, self.rng)

    def learn(self, *args):
        pass

    def start_episode(self):
        pass

    def save_models(self, episode):
        pass

    def get_epsilon(self):
        return 0.0

    def get_mean_loss(self):
        return 0.0


def run_policy(model, policy, episodes, seed):
    """Runs model (built for episodes episodes) with every agent following policy (a function), then closes its substrate"""
    rng = np.random.default_rng(seed)
    for agent in model.schedule.agents:
        agent.decision_module = ScriptedDecisions(policy, model, agent.unique_id, rng)
    while model.episode <= episodes:
        model.step()
    model.backend.close()
