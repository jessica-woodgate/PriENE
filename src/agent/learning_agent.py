from dataclasses import dataclass
import numpy as np
from mesa import Agent
from .modules.norms_module import NormsModule
from ..norms_config import DEFAULT as DEFAULT_NORMS_CONFIG

# norm bases an agent can track its behaviour with (see _build_norms_module); the first is the default
NORMS_MODULE_TYPES = ["rule_based", "bayesian"]


@dataclass(frozen=True)
class SocietyWellBeing:
    """
    One step's society well-being as an agent's ethics module compares it, as "before" (SocietyModel.ethics_well_being): read once per
    step, so the ethics module, the norms' antecedent and the step log all see the same values. Living and dead others follow from the
    vector, which leaves the dead out, so no environment has to say which of its agents are alive
    """
    vector: np.ndarray        # one entry per living agent, own included, in the environment's fixed order
    own_index: int
    num_agents: int

    @property
    def own(self):
        return float(self.vector[self.own_index])

    @property
    def others(self):
        #living others, in the vector's order
        return np.delete(self.vector, self.own_index)

    @property
    def dead_others(self):
        #0 where nobody dies
        return self.num_agents - len(self.vector)

class LearningAgent(Agent):
    """
    What every learning agent shares, whatever its environment: a DQNDecisionModule (decision_module), an EthicsModule (ethics_module,
    absent for "baseline") and, if track_norms, a norm base (norms_module) of norms_module_type. Subclasses build those modules and give
    the environment's side: what the agent observes, what its actions do, and how its state is bucketed for norms, via
    _antecedent_features, _consequent_rules, _build_bayesian_norms_module, _norm_action_label and _norm_action_index.
    """
    def get_epsilon(self):
        return self.decision_module.get_epsilon()

    def get_mean_loss(self):
        return self.decision_module.get_mean_loss()

    def finish_episode(self):
        #a training run saves its checkpoint when its model says one is due (SocietyModel._decide_checkpoint)
        if self.training and getattr(self.model, "saving_checkpoint", True):
            self.decision_module.save_models(self.model.episode)

    def _read_society_well_being(self):
        """
        This step's society well-being, read once before acting: the vector this agent's ethics module compares as "before", and this
        agent's entry in it. Read for baseline agents too, which have no ethics module, so every society's norms and step log describe the
        same quantity (reading it draws no random numbers). Kept for the step as current_well_being
        """
        self.current_well_being = SocietyWellBeing(np.asarray(self.model.ethics_well_being(self), dtype=float), self.model.ethics_index(self),
                                                   self.model.get_num_agents())
        return self.current_well_being

    def _log_step(self, observation, label):
        """
        One row of the model's step log (src/step_log.py; run.py's --log-steps), if it has one: this agent's observation before acting,
        this step's well-being reading (current_well_being) and its action's norm label. Called once per living agent per step, when the
        label is known
        """
        if self.model.step_log is not None:
            self.model.step_log.record(self.model.episode, self.model.get_day(), self.unique_id, observation, self.current_well_being,
                                       self.model.agent_alive(), label)

    def _ethics_sanction(self):
        society_well_being = self.model.get_society_well_being(self, False, True)
        sanction = self.ethics_module.get_sanction(society_well_being)
        return sanction

    def _build_norms_module(self):
        """
        Construct the norm base selected by norms_module_type. Domain knowledge (features, thresholds,
        action groupings) lives in the subclass; both norms modules stay domain-agnostic.
        """
        if self.norms_module_type == "bayesian":
            return self._build_bayesian_norms_module(self.model.get_num_agents())
        #the model rejects any other type before agents are built. The run's norms config (SocietyModel.norms_config) decides the
        #antecedent: an artefact is checked against this run's agents and observation, so a mismatched one is refused here
        config = self.model.norms_config or DEFAULT_NORMS_CONFIG
        antecedent = None if config.legacy_antecedent else config.load_antecedent(self.model.get_num_agents(), self.n_features)
        return NormsModule(self.unique_id, self._antecedent_features(), self._consequent_rules(), config, antecedent)

    def _norm_antecedent(self, observation, legacy_values):
        """
        This step's rule-based antecedent, of the state before acting: the artefact's, from the observation the agent chose from and its
        well-being reading (current_well_being), or the legacy one from the subclass's registered values; legacy_values is called only in
        legacy mode, so an artefact run never reads them
        """
        if self.norms_module.legacy_antecedent:
            return self.norms_module.get_antecedent(legacy_values())
        return self.norms_module.get_antecedent(observation=observation, society_well_being=self.current_well_being)

    def _update_norms(self, antecedent, observation, action, reward):
        """
        Record this step's behaviour in the norm base: rule-based norms are keyed on the antecedent (the state before acting) and the
        action's label, with this step's reward; Bayesian norms on the observation before acting and the action's norm action index
        """
        if self.norms_module_type == "rule_based":
            self.norms_module.update_behaviour_base(antecedent, self._norm_action_label(action), reward, self.model.get_day(), self.model.episode)
        else:
            self.norms_module.update(observation, self._norm_action_index(action))
