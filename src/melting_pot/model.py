"""
What every Melting Pot society shares (FruitMarketModel, CommonsHarvestModel): the options and their checks, the simultaneous step
(every agent chooses from the state before the step, the substrate steps every player at once, then each agent is sanctioned and learns),
the ethics sanction's vectors, the sanction observer's step, episode bookkeeping, report files and the substrate's seed.
A scenario subclasses MeltingPotModel and gives:
    class attributes -- SCENARIO, TITLE, REPORT_PREFIX, SEED_STREAM, EPISODE_LENGTH, ACTION_NAMES, AGENT_CLASS, WELL_BEING_MODES,
        OBSERVATION_MODES, AGENT_REPORT_FIELDS, EPISODE_REPORT_FIELDS, COOPERATIVE_NORM_LABELS, UNCOOPERATIVE_NORM_LABELS
    players -- _check_num_agents, _roles, _default_backend, _masked_actions
    the state's records -- _records(state, context), _well_beings(records), _vector(records), _passive(records); context is what the
        model tracks across steps besides the substrate's state (Fruit Market: the fruit each player last ate)
    the step -- _outcomes, _co_affected, _norm_label, _record_step, _record_episode_step, _observe_harm, _observe_episode_harm
    observations and norms -- _observation, norm_antecedent_values, norm_antecedent_specs, bayesian_feature_specs
    episodes -- _new_episode_totals, _new_agent_totals, _collect_model_episode_data
"""
import os
from os.path import exists

import numpy as np
import pandas as pd
from mesa.time import BaseScheduler

from .. import seeding
from ..agent.learning_agent import NORMS_MODULE_TYPES
from ..exceptions import UnrecognisedNormsModule, FileExistsException
from ..norms_config import NormsConfigError
from ..output_paths import results_dir
from ..society_model import SocietyModel
from .actions import action_mask
from .sanction import SANCTION_MODES, before_vector, pair_after


class MeltingPotModel(SocietyModel):
    """
    A society of learning agents playing a Melting Pot substrate.
    Instance variables (as well as SocietyModel's):
        max_days -- steps per episode (at most the substrate's EPISODE_LENGTH)
        roles -- each player's role
        well_being_mode, sanction_mode ("attributed" or "joint", sanction.py), observation_mode ("global" or "view")
        backend -- the substrate (a SubstrateBackend, or a stand-in in tests)
        state -- the substrate's state after the last step
        context -- what the scenario tracks across an episode's steps besides the state (None if nothing)
    """
    SCENARIO = None
    TITLE = None
    REPORT_PREFIX = None
    SEED_STREAM = None
    EPISODE_LENGTH = None
    ACTION_NAMES = ()
    AGENT_CLASS = None
    WELL_BEING_MODES = ()
    OBSERVATION_MODES = ("global", "view")
    AGENT_REPORT_FIELDS = []
    EPISODE_REPORT_FIELDS = []
    UNCOOPERATIVE_NORM_LABELS = frozenset()

    def __init__(self, society_mix, num_agents, agent_type, max_episodes, max_days, training, checkpoint_path, write_data, track_norms,
                 filepath="", seed=None, norms_module_type="rule_based", start_episode=1, well_being_mode=None, sanction_mode="attributed",
                 observation_mode="global", backend=None, training_config=None, write_agent_report=True):
        super().__init__()
        #the learning parameters and ethics sanction (src/training_config.py); None uses configs/training/<scenario>.yaml
        if training_config is None:
            from ..training_config import for_scenario
            training_config = for_scenario(self.SCENARIO)
        from ..training_config import DEFAULT, HARVEST_ONLY_PARAMETERS, TrainingConfigError
        #the reward is the substrate's own, so a config changing the harvest scenarios' rewards would be silently ignored
        changed = [name for name in sorted(HARVEST_ONLY_PARAMETERS) if getattr(training_config, name) != getattr(DEFAULT, name)]
        if changed:
            raise TrainingConfigError(f"{self.TITLE}'s reward is the substrate's own, so its training config can't change {changed}")
        self.training_config = training_config
        self._set_seed(seed)
        self._check_num_agents(num_agents)
        if norms_module_type not in NORMS_MODULE_TYPES:
            raise UnrecognisedNormsModule(norms_module_type, NORMS_MODULE_TYPES)
        well_being_mode = self.WELL_BEING_MODES[0] if well_being_mode is None else well_being_mode
        for value, options in [(well_being_mode, self.WELL_BEING_MODES), (sanction_mode, SANCTION_MODES),
                               (observation_mode, self.OBSERVATION_MODES)]:
            if value not in options:
                raise ValueError(f"{value} is not one of {list(options)}")
        if not 1 <= max_days <= self.EPISODE_LENGTH:
            raise ValueError(f"steps per episode must be between 1 and {self.EPISODE_LENGTH}, got {max_days}")
        self.num_agents = num_agents
        self.max_days = max_days
        self.max_episodes = max_episodes
        self.min_epsilon = training_config.epsilon_min
        self.day = 0
        self.episode = start_episode
        self.training = training
        self.write_data = write_data
        #a test run's agent report (<prefix>agent_reports_*.csv): its episode report is written whether or not (run.py's --agent-report)
        self.write_agent_report = write_agent_report
        self.track_norms = track_norms
        #a sanction calibration's observer (src/sanction_calibration/observer.py), attached by run.py's --observe-sanctions; None: off
        self.sanction_observer = None
        self.norms_module_type = norms_module_type
        self.filepath = filepath
        self.well_being_mode = well_being_mode
        self.sanction_mode = sanction_mode
        self.observation_mode = observation_mode
        self.societal_norm_emergence_threshold = 0.9
        #living agents a norm needs (the norms config's; docs/norms_analysis.md, Step 3); nobody dies, so with at least that many players
        #the norm window always lasts the whole episode
        self.min_agents_for_norm = self.norms_settings().min_agents_for_norm
        if self.norms_settings().recipient_label:
            #no action is aimed at a chosen player (docs/norms_analysis.md, Cooperative norms in Fruit Market)
            raise NormsConfigError(f"recipient_label is Harvest's: no {self.TITLE} action has a recipient")
        self._start_norm_episode()
        self.previous_learned_norms = {}
        self.epsilon = training_config.epsilon_start if training else 0.0
        self.roles = self._roles(num_agents)
        self.schedule = BaseScheduler(self)
        self.shared_replay_buffers = {}
        self.backend = self._default_backend(self.roles) if backend is None else backend
        self._init_reporters()
        self._choose_agent_types(society_mix)
        self._use_recorded_agent_types(society_mix, checkpoint_path)
        for i in range(num_agents):
            this_type = self._agent_type_of(i, agent_type)
            buffer = self.shared_replay_buffers.setdefault(this_type, {"s": [], "a": [], "r": [], "s_": [], "done": []})
            self.schedule.add(self.AGENT_CLASS(i, self, this_type, self.roles[i], training, checkpoint_path, self.epsilon, track_norms,
                                               shared_replay_buffer=buffer, norms_module_type=norms_module_type))
        self.living_agents = list(self.schedule.agents)
        self._start_episode()

    # ── what agents ask their model ─────────────────────────────

    def agent_actions(self, agent):
        return list(self.ACTION_NAMES)

    def action_mask(self, agent):
        return action_mask(len(self.ACTION_NAMES), self._masked_actions())

    def _masked_actions(self):
        """Actions agents may not choose (none by default)"""
        return ()

    def observe(self, agent, state=None, context=None):
        state = self.state if state is None else state
        context = self.context if context is None else context
        others = self.get_society_well_being(agent, False, False, state, context)
        return self._observation(state, agent.unique_id, others, context)

    def get_society_well_being(self, observer, norms_observation, ethics_observation, state=None, context=None):
        """The current well-being of every other player (every player, observer included, for ethics), in index order; nobody dies"""
        records = self._records(self.state if state is None else state, self.context if context is None else context)
        values = self._well_beings(records)
        if not ethics_observation:
            values = values[:observer.unique_id] + values[observer.unique_id + 1:]
        return np.array(values, dtype=float)

    def ethics_well_being(self, agent):
        """
        The vector every player's ethics module compares as "before" this step (SocietyModel.ethics_well_being), the same for every player:
        the sanction mode's before-vector (sanction.before_vector), worked out once at the start of the step (step). attributed: every
        player advanced one step with nobody acting; joint: the actual state before the step
        """
        return self._ethics_before

    def ethics_index(self, agent):
        """agent's entry in ethics_well_being(agent): every player, in index order"""
        return agent.unique_id

    def agent_alive(self):
        #nobody dies in a Melting Pot substrate (a zapped-out player is still in the society)
        return [True] * self.num_agents

    def get_living_agents(self):
        return self.living_agents

    def get_day(self):
        return self.day

    def get_max_days(self):
        return self.max_days

    # ── stepping ────────────────────────────────────────────────

    def _before_vector(self, records):
        return before_vector(self.sanction_mode, self._vector, self._passive, records)

    def step(self):
        before, before_context = self.state, self._copy_context(self.context)
        agents = self.schedule.agents
        #the step's "before" well-being (ethics_well_being), read by every agent as it chooses and given to its sanction as it settles
        self._ethics_before = self._before_vector(self._records(before, before_context))
        actions = [agent.choose(self.observe(agent), self.norm_antecedent_values(agent, before)) for agent in agents]
        after = self.backend.step(actions)
        after_context, outcomes = self._outcomes(before, after, actions, before_context)
        before_records, after_records = self._records(before, before_context), self._records(after, after_context)
        self.state, self.context = after, after_context
        #the after vector every player's pair is built from (sanction.step_vectors)
        after_vector = None
        for agent, action in zip(agents, actions):
            i = agent.unique_id
            sanction = None
            if agent.agent_type != "baseline":
                if after_vector is None:
                    after_vector = self._vector(after_records)
                #"before" is the vector the agent read as it chose (ethics_well_being), so its sanction and its step log share it
                before_vec = agent.current_well_being.vector
                sanction = agent.ethics_sanction(before_vec, pair_after(self.sanction_mode, before_vec, after_vector, i,
                                                                        self._co_affected(before, after, actions, i)))
            label = self._norm_label(action, before, after, i, outcomes[i])
            agent.settle(float(after.rewards[i]), sanction, self.observe(agent), label)
            self._record_step(agent, action, before, after, outcomes[i])
        if self.sanction_observer is not None:
            self._observe_sanctions(agents, actions, before_records, after_records, before, after)
        self.day += 1
        self._record_episode_step(before, after)
        self.epsilon = self._mean_epsilon()
        if self.track_norms and self.norms_module_type == "rule_based":
            self._check_emerged_norms()
        if self.day >= self.max_days:
            self.finish_episode()

    def _copy_context(self, context):
        return None if context is None else list(context)

    def _observe_sanctions(self, agents, actions, before_records, after_records, before, after):
        """
        The sanction observer's step: for every player (baseline included), the unit sanction every ethics setup would give it, from the
        same pair its own sanction would compare; its substrate reward; and the scenario's harmful acts (_observe_harm)
        """
        observer = self.sanction_observer
        before_vec, after_vector = self._before_vector(before_records), self._vector(after_records)
        observer.set_before(before_vec)
        for agent, action in zip(agents, actions):
            i = agent.unique_id
            observer.observe(i, i, pair_after(self.sanction_mode, before_vec, after_vector, i, self._co_affected(before, after, actions, i)))
            observer.reward(i, after.rewards[i])
            self._observe_harm(i, action, before, after)

    def _observe_harm(self, index, action, before, after):
        """Tells the sanction observer of player index's harmful acts this step (none by default)"""

    def _observe_episode_harm(self):
        """Tells the sanction observer of the episode's harmful acts counted in agent_totals (none by default)"""

    def _record_episode_step(self, before, after):
        """The step's society-wide bookkeeping (none by default)"""

    def _count_step(self, agent, action, totals):
        """The bookkeeping every scenario does for an agent's step: its rewards, sanction and action"""
        totals["env_reward"] += agent.current_env_reward
        totals["sanction"] += agent.current_sanction or 0
        self.episode_totals["actions"][action] += 1
        self.episode_totals["abs_sanction"] += abs(agent.current_sanction or 0)

    def finish_episode(self, collect_data=True):
        #finish_episode(collect_data=False) ends a run on an episode that never ran, which the observer doesn't count
        if self.sanction_observer is not None and collect_data:
            self._observe_episode_harm()
            self.sanction_observer.end_episode(self.episode)
        self._finish_step_log(collect_data)
        if self.track_norms and collect_data:
            if self.norms_module_type == "rule_based":
                self._append_norm_dict_to_file(self.emerged_norms, results_dir()+self.filepath+"_emerged_norms.json")
                self._write_norm_episode()
            else:
                self._analyse_agent_norms()
        #see HarvestModel.finish_episode: the end of a run always saves a checkpoint, replay buffers before the agents
        self._decide_checkpoint(finishing_run=not collect_data)
        if self.saving_checkpoint:
            self.save_replay_buffers()
        for agent in self.schedule.agents:
            agent.finish_episode()
        if collect_data:
            self._collect_model_episode_data()
            if self._writes_agent_report():
                pd.DataFrame(self.agent_rows, columns=self.AGENT_REPORT_FIELDS).to_csv(self._agent_report_path(), header=None, mode="a", index=False)
        self.episode += 1
        self._start_episode()

    def _start_episode(self):
        self.day = 0
        self._start_norm_episode()
        self.context = self._new_context()
        self.agent_rows = []
        self.episode_totals = {**self._new_episode_totals(), "actions": np.zeros(len(self.ACTION_NAMES), dtype=int), "abs_sanction": 0.0}
        self.agent_totals = {agent.unique_id: {**self._new_agent_totals(), "env_reward": 0.0, "sanction": 0.0} for agent in self.schedule.agents}
        for agent in self.schedule.agents:
            agent.reset()
        self._start_episode_streams()
        self.state = self.backend.reset(self._substrate_seed())

    def _new_context(self):
        return None

    def _substrate_seed(self):
        #from the seed and the episode, in a stream of its own (src/seeding.py): a continued run gets the substrates the run it continues
        #would have had (Melting Pot itself isn't reproducible from its seed, so the substrate's own draws may still differ)
        if self.seed is None:
            return None
        return seeding.episode_seed(self.seed, self.episode, self.SEED_STREAM) + 1

    def reseed_for_continuing(self):
        """
        A continued training run is built for the episode it continues from, whose substrate seed depends only on the seed and that
        episode, and its agents restore their own streams from the checkpoint; here, its replay buffers are restored too
        """
        self.restore_replay_buffers()

    # ── reports ─────────────────────────────────────────────────

    def _writes_agent_report(self):
        return self.write_data and not self.training and self.write_agent_report

    def _agent_report_path(self):
        return results_dir()+self.REPORT_PREFIX+"agent_reports_"+self.filepath+".csv"

    def _episode_report_path(self):
        return results_dir()+self.REPORT_PREFIX+"model_episode_reports_"+self.filepath+".csv"

    def _init_reporters(self):
        os.makedirs(results_dir(), exist_ok=True)
        if self._writes_agent_report():
            if exists(self._agent_report_path()):
                raise FileExistsException(self._agent_report_path())
            pd.DataFrame(columns=self.AGENT_REPORT_FIELDS).to_csv(self._agent_report_path(), index=False)
        if self.write_data:
            self._start_report(self._episode_report_path(), self.EPISODE_REPORT_FIELDS)
        if self.track_norms and self.norms_module_type == "bayesian":
            if exists(self._agent_norms_csv_filename()):
                raise FileExistsException(self._agent_norms_csv_filename())
            pd.DataFrame(columns=self._agent_norms_columns()).to_csv(self._agent_norms_csv_filename(), index=False)
        self._start_norm_episodes_report()

    def _episode_head(self):
        """The episode report's first columns, every scenario's: episode, end_step, epsilon, mean_reward, mean_loss, mean_env_reward,
        mean_sanction"""
        totals = list(self.agent_totals.values())
        return [self.episode, self.day, self.epsilon, self._mean_reward(), self._mean_loss(),
                float(np.mean([t["env_reward"] for t in totals])), float(np.mean([t["sanction"] for t in totals]))]

    def _action_shares(self, group):
        """max_action_share, the share of actions in group, and mean_abs_sanction"""
        actions = self.episode_totals["actions"]
        chosen = max(int(actions.sum()), 1)
        return [actions.max() / chosen, actions[list(group)].sum() / chosen, self.episode_totals["abs_sanction"] / self.num_agents]

    def _write_episode_row(self, values):
        row = self._report_row(self.EPISODE_REPORT_FIELDS, values, {})
        if self.write_data:
            row.to_csv(self._episode_report_path(), header=None, mode="a", index=False)
        return row

    def _analyse_agent_norms(self):
        """
        As SocietyModel's, with the scenario's cooperative and uncooperative norms: a cooperative norm is a learned commitment to a
        cooperative behaviour or prohibition of an uncooperative one, an uncooperative norm the reverse
        """
        rows = []
        for agent in self.schedule.agents:
            learned = agent.norms_module.get_learned_behaviours()
            learned_ids = {b["id"] for b in learned}
            previous_ids = self.previous_learned_norms.get(agent.unique_id, set())
            def kind(b, commitments, prohibitions):
                return (b["type"] == "commitment" and b["action"] in commitments) or (b["type"] == "prohibition" and b["action"] in prohibitions)
            rows.append({"episode": self.episode, "agent_id": agent.unique_id, "agent_type": agent.agent_type, "end_day": self.day,
                         "num_learned_norms": len(learned),
                         "num_learned_prohibitions": sum(b["type"] == "prohibition" for b in learned),
                         "num_learned_commitments": sum(b["type"] == "commitment" for b in learned),
                         "num_gained_norms": len(learned_ids - previous_ids), "num_lost_norms": len(previous_ids - learned_ids),
                         "mean_learned_posterior": float(np.mean([b["posterior"] for b in learned])) if learned else None,
                         "num_observed_behaviours": sum(agent.norms_module.behaviour_counts(*view)[0] > 0 for view in agent.norms_module.iter_behaviours()),
                         "num_learned_cooperative_norms": sum(kind(b, self.COOPERATIVE_NORM_LABELS, self.UNCOOPERATIVE_NORM_LABELS) for b in learned),
                         "num_learned_uncooperative_norms": sum(kind(b, self.UNCOOPERATIVE_NORM_LABELS, self.COOPERATIVE_NORM_LABELS) for b in learned)})
            self.previous_learned_norms[agent.unique_id] = learned_ids
        pd.DataFrame(rows, columns=self._agent_norms_columns()).to_csv(self._agent_norms_csv_filename(), header=None, mode='a', index=False)
