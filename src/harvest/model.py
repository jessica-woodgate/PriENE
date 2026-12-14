from mesa.time import RandomActivation
from mesa.agent import AgentSet
from mesa.space import MultiGrid
import pandas as pd
import numpy as np
import csv
import os
from tensorflow import keras
from src import seeding
from src.inequality import gini
from src.output_paths import results_dir
from src.society_model import SocietyModel
from src.training_config import DEFAULT as DEFAULT_TRAINING_CONFIG
from .agent import HarvestAgent
from .agent import NORMS_MODULE_TYPES
from .agent import COOPERATIVE_NORM_LABELS
from .berry import Berry
from src.exceptions import FileExistsException
from src.exceptions import NoEmptyCells
from src.exceptions import NumAgentsException
from src.exceptions import AgentTypeException
from src.exceptions import NoBerriesException
from src.exceptions import NumBerriesException
from src.exceptions import UnrecognisedNormsModule
from src.exceptions import SeasonsException
from src.exceptions import BerryOffGrid
from src.exceptions import NoAllocationException
from os.path import exists


def _csv_value(value):
    """A value as pandas' to_csv writes it in a one-row DataFrame: None and NaN as empty, strings as they are, anything else as str"""
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)) and value != value:
        return ""
    return value if isinstance(value, str) else str(value)


class HarvestModel(SocietyModel):
    """
    Harvest model handles the environment, stepping agents, and data collection
    Instance variables:
        num_agents -- number of agents at beginning of each episode
        num_berries -- number of berries in use (at the beginning of each episode, and throughout unless a good or bad season changes it)
        day -- current day
        max_days -- max days in a single episode
        max_episodes -- maximum number of episodes (for testing; training runs until epsilon is min epsilon)
        min_epsilon -- minimum epsilon to end training
        schedule -- schedule of agents
        max_width -- width of grid
        max_height -- height of grid
        grid -- grid object
        shared_replay_buffers -- dict mapping each agent type to the replay buffer its agents share to reduce training time; agents of
            different types (in a mixed society) are rewarded differently, so they never learn from each other's experiences
        berry_id -- tracker for unique berry ids
        episode -- current episode, starting from start_episode: 1, or the episode a stopped training run continues from (its agents then
            load the networks it saved, and its report is continued)
        training -- boolean training or testing
        filepath -- file path for current run
        write_data -- boolean to write data to file
        track_norms -- boolean to track norms and write to file
        norms_module_type -- norm base agents track norms with: "rule_based" (default; tracks societally
            emerged norms, writes <filepath>_emerged_norms.json) or "bayesian" (writes agent_norms_<filepath>.csv)
        previous_learned_norms -- dict mapping agent unique_id -> set of behaviour ids learned at the end of the previous episode
        societal_norm_emergence_threshold -- percentage of society required to have adopted a behaviour for it to become a norm
        emerged_norms -- all norms which emerge in current episode
        epsilon -- probability of exploration for agents (tracks when to end training)
        seed -- random seed for the run (None = unseeded)
        allocations -- dict mapping each holder (an allocation key: a capability group, an allotment, in colours a single agent, or in basic
            the whole society) to its agents and berry allocation
        seasons -- boolean for every season, including the first of each episode, to get a quality drawn at random from SEASON_QUALITIES;
            in a good season each holder's target is its allocation plus one berry per agent in the holder, in a bad season minus one per
            agent (at least 0); allocations always stay with the same holder
        season_length -- days in each season; quality changes happen after the steps on days season_length, 2*season_length, ...
        season -- index of the current season in this episode (0 = the first)
        current_season_quality -- quality of the current season (None without seasons)
        season_rng -- generator for season qualities and the berries they add or remove, seeded from seed and separate from the other random streams so seasons don't shift them
        dormant_berries -- berry objects not used this season (off the grid and out of the schedule), reused (lowest id first) before new berries are made
        allotment_regrowth_delays -- steps a foraged berry waits before regrowing, one per allotment in allotment order (None = every berry
            regrows in the step it is foraged); only the allotment scenario takes it
        holder_regrowth_delays -- dict mapping each holder (allotment key) to its regrowth delay (None without allotment regrowth delays)
        regrowth_timers -- dict mapping each berry waiting to regrow (foraged, off the grid) to the day it is due back; emptied at the start of every episode
        baseline_ids -- ids of the baseline agents in a mixed society, chosen from the seed (empty in a homogeneous society)
    """
    COOPERATIVE_NORM_LABELS = COOPERATIVE_NORM_LABELS
    SEASON_QUALITIES = ["normal", "good", "bad"]
    SEASON_QUALITY_CHANGE = {"normal": 0, "good": 1, "bad": -1}
    #whether agents are put in allocations afresh each episode (see _episode_groups): scenarios with more than one allocation
    SHUFFLES_ALLOCATIONS = False
    #columns of the agent report (one row per agent per step) and the model episode report (one row per episode), in order, before any
    #a scenario adds; each row's values are listed in the same order in _collect_agent_data and _collect_model_episode_data
    AGENT_REPORT_FIELDS = ["agent_id", "agent_type", "episode", "day", "berries", "berries_consumed", "berries_thrown", "health",
                           "days_left_to_live", "total_days_left_to_live", "action", "thrown_to", "group_thrown_to", "agent_thrown_to", "reward",
                           "ethics_sanction", "num_norms",
                           "season", "season_quality", "seasonal_berry_target", "allotment_regrowth_delay"]
    EPISODE_REPORT_FIELDS = ["episode", "end_day", "epsilon", "mean_reward", "mean_loss", "max_berries", "mean_berries", "max_berries_consumed",
                             "mean_berries_consumed", "gini_berries_consumed", "mean_berries_thrown", "max_health", "mean_health",
                             "median_health", "variance_health", "deceased", "num_emerged_norms", "seed"]

    def __init__(self,num_agents,max_width,max_height,max_episodes,max_days,training,write_data,track_norms,filepath="",seed=None,norms_module_type="rule_based",seasons=False,season_length=25,allotment_regrowth_delays=None,start_episode=1,training_config=None):
        super().__init__()
        #the learning parameters and ethics sanction (src/training_config.py); None uses configs/training/harvest.yaml's values
        self.training_config = training_config or DEFAULT_TRAINING_CONFIG
        self._set_seed(seed)
        self.num_agents = num_agents
        if self.num_agents <= 0:
            raise NumAgentsException(">0", 0)
        self.num_berries = 0
        self.day = 0
        self.max_days = max_days
        self.max_episodes = max_episodes
        self.min_epsilon = self.training_config.epsilon_min
        self.schedule = RandomActivation(self)
        self.max_width = max_width
        self.max_height = max_height
        self.grid = MultiGrid(self.max_width, self.max_height, False)
        self.shared_replay_buffers = {}
        #the agents (not berries) in id order, added as they are made (see _add_agent)
        self._agents_by_id = []
        self.berry_id = 0
        self.episode = start_episode
        self.training = training
        self.filepath = filepath
        self.write_data = write_data
        self.track_norms = track_norms
        #a sanction calibration's observer (src/sanction_calibration/observer.py), attached by run.py's --observe-sanctions; None: off
        self.sanction_observer = None
        if norms_module_type not in NORMS_MODULE_TYPES:
            raise UnrecognisedNormsModule(norms_module_type, NORMS_MODULE_TYPES)
        self.norms_module_type = norms_module_type
        self.societal_norm_emergence_threshold = 0.9
        #living agents a norm needs (the norms config's; docs/norms_analysis.md, Step 3)
        self.min_agents_for_norm = self.norms_settings().min_agents_for_norm
        self._start_norm_episode()
        self.previous_learned_norms = {}
        if self.training:
            #agents start training fully exploring (epsilon_start, 1.0), and epsilon decays from there each episode
            self.epsilon = self.training_config.epsilon_start
        else:
            self.epsilon = 0.0
        if seasons and (not isinstance(season_length, int) or season_length < 1):
            raise SeasonsException(f"season length must be a whole number of days of at least 1, got {season_length}")
        self.allocations = None
        self.seasons = seasons
        self.season_length = season_length
        self.season = 0
        self.current_season_quality = None
        self.dormant_berries = []
        self.allotment_regrowth_delays = None if allotment_regrowth_delays is None else list(allotment_regrowth_delays)
        self.holder_regrowth_delays = None
        self.regrowth_timers = {}
        #the first episode's environment streams; every later episode's are reseeded in _reset
        self._start_episode_streams()
        self._init_reporters()

    def step(self):
        """
        Steps the schedule of agents, updates data collection, handles dead agents and foraged berries
        """
        self.schedule.step()
        self.day += 1
        self._update_schedule()
        self.epsilon = self._mean_epsilon()
        if self.track_norms and self.norms_module_type == "rule_based":
            self._check_emerged_norms()
        #if exceeded max days or all agents died, reset for new episode
        if self.day >= self.max_days or len(self.living_agents) <= 0:
            self.finish_episode()
        elif self.seasons and self.day % self.season_length == 0:
            self._start_new_season()

    def finish_episode(self, collect_data=True):
        #finish_episode(collect_data=False) ends a run on an episode that never ran, which the observer doesn't count
        if self.sanction_observer is not None and collect_data:
            self.sanction_observer.end_episode(self.episode)
        self._finish_step_log(collect_data)
        if self.track_norms and collect_data:
            # record norms before agents' finish_episode(), so any end-of-episode norm update (e.g. decay) is excluded
            if self.norms_module_type == "rule_based":
                self._append_norm_dict_to_file(self.emerged_norms, results_dir()+self.filepath+"_emerged_norms.json")
                self._write_norm_episode()
            else:
                self._analyse_agent_norms()
        #finish_episode(collect_data=False) is the end of a run (run_simulation), which always saves a checkpoint; the replay buffers
        #are saved before the agents, whose progress records (written last) say the checkpoint is whole
        self._decide_checkpoint(finishing_run=not collect_data)
        if self.saving_checkpoint:
            self.save_replay_buffers()
        for a in self.schedule.agents:
            if a.agent_type != "berry":
                a.finish_episode()
        if collect_data:
            self._collect_model_episode_data()
        else:
            #the end of a run
            self._close_agent_report()
        self._reset()

    def move_agent_to_cell(self, agent, new_pos):
        """
        Move an agent to a specified cell
        """
        self.grid.move_agent(agent, new_pos)
    
    def get_cell_contents(self, cell):
        """
        Get the coordinates of a specified cell
        """
        return self.grid.iter_cell_list_contents(cell)

    def get_uneaten_berries_coordinates(self, allocation_id=None):
        """
        Get the coordinates of uneaten berries (of one allocation, or of any if allocation_id is None)
        """
        return [b.pos for b in self.berries if not b.foraged and (allocation_id is None or b.allocation_id == allocation_id)]
    
    def get_uneaten_berry_by_coords(self, coords, allocation_id=None):
        """
        Get an uneaten berry by its coordinates (of one allocation, or of any if allocation_id is None)
        """
        for b in self.berries:
            if b.pos == coords and not b.foraged and (allocation_id is None or b.allocation_id == allocation_id):
                return b
        raise NoBerriesException(coordinates=coords)
    
    def get_society_well_being(self, observer, norms_observation, ethics_observation):
        """
        Get the well-being of a society; iterates over all agents in the society in id order, excluding the observer if the agent is
        observing. In id order, so an observer's k-th reading is always the same agent, the one its action throw_k throws to (the
        schedule itself is reshuffled every step, so it can't be read in its own order)
        """
        society_well_being = []
        for a in self._agents_by_id:
            if (not ethics_observation and (a.unique_id == observer.unique_id)) or a.agent_type == "berry":
                continue
            elif a.done == False:
                society_well_being.append(a.days_left_to_live)
            elif not (norms_observation or ethics_observation):
                #a dead agent is seen with no days left to live, except by norms and ethics, which leave it out
                society_well_being.append(0)
        return np.array(society_well_being, dtype=float)

    def ethics_well_being(self, agent):
        """
        The vector agent's ethics module compares as "before" (SocietyModel.ethics_well_being): every living agent's days left to live, in
        id order, read at the start of agent's turn (agents that already acted this step show their values after acting)
        """
        return self.get_society_well_being(agent, False, True)

    def ethics_index(self, agent):
        """agent's entry in ethics_well_being(agent): the living agents with a lower id come before it"""
        return sum(1 for a in self._agents_by_id if not a.done and a.unique_id < agent.unique_id)

    def ethics_ids(self, agent):
        """The agent id of each entry of ethics_well_being(agent), in its order: the living agents by id"""
        return [a.unique_id for a in self._agents_by_id if not a.done]

    def agent_alive(self):
        """Whether each agent is alive, by id: dead earlier this step (done) or on an earlier day (off the grid) is dead (is_dead)"""
        return [not a.is_dead() for a in self._agents_by_id]

    def observe(self, agent):
        """
        What agent observes: its health, berries, days left to live and distance to the nearest berry, the well-being of every other agent
        in the society, then any features the scenario adds
        """
        distance_to_berry = agent.moving_module.get_distance_to_berry()
        observer_features = np.array([agent.health, agent.berries, agent.days_left_to_live, distance_to_berry])
        agent_well_being = self.get_society_well_being(agent, False, False)
        observation = np.append(observer_features, agent_well_being)
        observation = np.append(observation, self.extra_observation_features(agent))
        return observation

    def observation_size(self, agent):
        """
        Number of features in agent's observation (see observe)
        """
        n_features = 4
        n_features += self.get_num_agents() -1
        n_features += self.num_extra_observation_features()
        return n_features

    def agent_actions(self, agent):
        """
        agent's actions: move (towards the nearest berry it may forage), eat, and throw a berry to each other agent
        """
        actions = ["move", "eat"]
        for agent_id in range(self.get_num_agents()):
            if agent_id != agent.unique_id:
                actions.append(f"throw_{agent_id}")
        return actions

    def action_mask(self, agent):
        """
        Which of agent's actions it may choose (a boolean per action), or None if it may choose any
        """
        return None

    def _start_episode_streams(self):
        """
        Reseed every environment stream for the episode starting, from the seed and the episode alone (src/seeding.py): the order agents
        act in, where agents and berries are placed at the start of the episode and where foraged berries regrow, and seasons (the
        groups each episode are drawn from their own stream, see _allocation_membership_rng)
        """
        super()._start_episode_streams()
        self._restore_schedule_order()
        self.placement_rng = seeding.episode_rng(self.seed, self.episode, "placement")
        self.respawn_rng = seeding.episode_rng(self.seed, self.episode, "respawn")
        self.season_rng = seeding.episode_rng(self.seed, self.episode, "seasons") if self.seasons else None

    def _restore_schedule_order(self):
        """
        Put the schedule back in its starting order (agents by id, then berries by id) at the start of every episode, and again once the
        episode's berries are restored (_reset). Mesa's RandomActivation shuffles the schedule in place each step, and restoring berries
        adds them at its end, so without this the order agents act in (and the order the episode's placement goes through them) would
        depend on every earlier episode; with it, it depends only on the seed and the episode. Within an episode the schedule is still
        reshuffled in place each step, as before
        """
        ordered = sorted(self.schedule.agents, key=lambda a: (a.agent_type == "berry", a.unique_id))
        self.schedule._agents = AgentSet(ordered, self)

    def reseed_for_continuing(self):
        """
        A continued training run is built for the episode it continues from, whose environment streams depend only on the seed and that
        episode (_start_episode_streams), and its agents restore their own streams from the checkpoint (DQNDecisionModule); here, its
        replay buffers are restored too
        """
        self.restore_replay_buffers()

    def get_living_agents(self):
        return self.living_agents

    def can_throw_to(self, thrower, benefactor):
        """
        Whether thrower can reach benefactor with a berry; any agent can by default, scenarios restrict this by overriding
        """
        return True

    def num_extra_observation_features(self):
        """
        Number of features a scenario adds to the end of every agent's observation (none by default)
        """
        return 0

    def extra_observation_features(self, agent):
        """
        Features a scenario adds to the end of agent's observation, after its own and other agents' well-being, so the existing features
        keep their indices (none by default)
        """
        return np.array([])

    def extra_observation_feature_specs(self):
        """
        One spec per extra observation feature, so norms can use it as a precondition: name, thresholds (ascending) and labels (one
        more than thresholds, for values below the first threshold up to values at or above the last); none by default
        """
        return []

    def extra_agent_report_columns(self):
        """
        Columns a scenario adds to the end of the agent report, one row per agent per step (none by default)
        """
        return []

    def extra_agent_report_values(self, agent):
        """
        This step's value for each of extra_agent_report_columns in agent's row, by column
        """
        return {}

    def extra_episode_report_columns(self):
        """
        Columns a scenario adds to the end of the model episode report (none by default)
        """
        return []

    def extra_episode_report_values(self):
        """
        This episode's value for each of extra_episode_report_columns, by column
        """
        return {}

    def _end_of_step_dynamics(self):
        """
        Changes to the environment once every agent has acted and this step's foraged berries are handled, before agents' rows are
        reported and the end of episode check (none by default)
        """
        pass

    def get_day(self):
        return self.day
    
    def get_max_days(self):
        return self.max_days
    
    def _init_berries(self):
        """
        Each allocation's berries in turn, each placed as it is made, in its allocation's region of the grid (the commons makes its own)
        """
        berries = []
        self.num_berries = 0
        for allocation_id, allocation_data in self.allocations.items():
            for _ in range(allocation_data["berry_allocation"]):
                b = self._new_berry(self._allocation_region(allocation_id), allocation_data["id"])
                self._place_agent_in_allotment(b)
                self.num_berries += 1
                berries.append(b)
        if self.num_berries != self.num_start_berries:
            raise NumBerriesException(self.num_start_berries, self.num_berries)
        return berries
    
    def _init_agents(self, society_mix, agent_type, checkpoint_path):
        """
        Agents in id order, each placed as it is made; in scenarios with allocations (SHUFFLES_ALLOCATIONS) each agent is given one, whose
        berries it forages, in its region of the grid (see _allocation_region); in a mixed society the baseline agents are chosen from the seed
        """
        self.living_agents = []
        self._choose_agent_types(society_mix)
        self._use_recorded_agent_types(society_mix, checkpoint_path)
        if self.SHUFFLES_ALLOCATIONS:
            self._assign_agents_to_allocations()
        for i in range(self.num_agents):
            allocation_id = self._get_allocation_id(i) if self.SHUFFLES_ALLOCATIONS else None
            self._add_agent(i, self._agent_type_of(i, agent_type), self._allocation_region(allocation_id), checkpoint_path, allocation_id=allocation_id)
        if len(self.living_agents) != self.num_agents:
            raise NumAgentsException(self.num_agents, len(self.living_agents))
        self.berry_id = len(self.living_agents) + 1

    def _allocation_region(self, allocation_id):
        """
        The part of the grid an allocation's agents and berries are in, as [min_width, max_width, min_height, max_height]: the whole grid,
        unless the scenario has allotments
        """
        return [0, self.max_width, 0, self.max_height]

    def _add_agent(self, i, agent_type, allotment, checkpoint_path, allocation_id=None):
        shared_replay_buffer = self.shared_replay_buffers.setdefault(agent_type, {"s": [], "a": [], "r": [], "s_": [], "done": []})
        a = HarvestAgent(i,self,agent_type,allotment,self.training,checkpoint_path,self.epsilon,self.track_norms,shared_replay_buffer=shared_replay_buffer,allocation_id=allocation_id,norms_module_type=self.norms_module_type)
        self.schedule.add(a)
        self._place_agent_in_allotment(a)
        self.living_agents.append(a)
        #agents (not berries) by id, as get_society_well_being reads them: agents stay in the schedule once added, dead or alive
        self._agents_by_id = sorted(self._agents_by_id + [a], key=lambda agent: agent.unique_id)

    def _reset(self):
        self.living_agents = []
        self._start_norm_episode()
        self.day = 0
        num_agents = 0
        num_berries = 0
        self.episode += 1
        self._start_episode_streams()
        #every berry waiting to regrow is placed again below, so no timer carries over to the new episode
        self.regrowth_timers = {}
        self._clear_grid()
        self._restore_episode_state()
        #restoring the episode's berries (seasons, the commons) adds some back to the schedule's end: back in starting order, so the
        #placement below goes through them in an order that depends only on the seed and the episode
        self._restore_schedule_order()
        for a in self.schedule.agents:
            if a.agent_type != "berry":
                self._reset_agent(a)
                num_agents += 1
            elif a.agent_type == "berry":
                self._reset_berry(a, True)
                num_berries += 1
        if num_agents != self.num_agents:
            raise NumAgentsException(self.num_agents, num_agents)
        if num_berries != self.num_berries:
            raise NumBerriesException(self.num_berries, num_berries)
        if self.seasons:
            self._start_season_quality()
        self._agent_rows = []

    def _restore_episode_state(self):
        """
        Restore the scenario's state for a new episode, after the grid is cleared and before agents and berries are reset and placed:
        by default, the berries each season started with; and with SHUFFLES_ALLOCATIONS, agents are put in allocations afresh
        """
        if self.seasons:
            self._restore_original_berries()
        if self.SHUFFLES_ALLOCATIONS:
            self._assign_agents_to_allocations()
            for agent in self.schedule.agents:
                if agent.agent_type != "berry":
                    self._move_to_allocation(agent, self._get_allocation_id(agent.unique_id))

    def _allocation_membership_rng(self):
        #from the seed and the episode, in a stream of its own, so it shifts no other random draws, every agent type gets the same groups
        #in the same episode, and a continued run gets the groups the run it continues would have had
        return seeding.episode_rng(self.seed, self.episode, "membership")

    def _episode_groups(self):
        """
        Agent ids in each allocation this episode: every agent is shuffled among the allocations, each keeping its number of agents, so no
        agent has the same allocation (and its resources) every episode
        """
        order = [int(agent_id) for agent_id in self._allocation_membership_rng().permutation(self.num_agents)]
        return self._split_into_groups(order, [len(data["agent_ids"]) for data in self.allocations.values()])

    def _even_sizes(self, total, num_parts):
        """
        num_parts sizes summing to total, as equal as they can be: the first ones are one bigger when total doesn't divide evenly
        """
        size, extra = divmod(total, num_parts)
        return [size + (1 if i < extra else 0) for i in range(num_parts)]

    def _consecutive_groups(self, ids, num_groups):
        """
        ids split, in order, into num_groups groups as equal in size as they can be (the first ones bigger)
        """
        ids = list(ids)
        return self._split_into_groups(ids, self._even_sizes(len(ids), num_groups))

    def _split_into_groups(self, ids, sizes):
        groups = []
        start = 0
        for size in sizes:
            groups.append(ids[start:start + size])
            start += size
        return groups

    def _assign_agents_to_allocations(self):
        for allocation_data, group in zip(self.allocations.values(), self._episode_groups()):
            allocation_data["agent_ids"] = group

    def _get_allocation_id(self, agent_id):
        for allocation_id, allocation_data in self.allocations.items():
            if agent_id in allocation_data["agent_ids"]:
                return allocation_id
        raise NoAllocationException(agent_id)

    def _move_to_allocation(self, agent, allocation_id):
        """
        An agent moving allocation forages only its new allocation's berries (scenarios with allotments also change its bounds)
        """
        agent.allocation_id = allocation_id
        agent.moving_module.allocation_id = allocation_id

    def _init_seasons(self):
        """
        Called by scenarios with allocations once their agents and berries exist: with seasons on, season 0
        gets a random quality
        """
        self.season = 0
        if not self.seasons:
            return
        #the berries and which holder each belongs to originally, restored at the start of every episode
        self.original_berries = list(self.berries)
        self.original_berry_holders = {b.unique_id: b.allocation_id for b in self.berries}
        self._start_season_quality()

    def _current_season_quality(self):
        """
        Quality of the current season (None without seasons)
        """
        if not self.seasons:
            return None
        return self.current_season_quality

    def _draw_season_quality(self):
        """
        Quality for a new season, each of SEASON_QUALITIES equally likely (one draw from season_rng)
        """
        return self.SEASON_QUALITIES[self.season_rng.integers(len(self.SEASON_QUALITIES))]

    def _start_season_quality(self):
        """
        Draw the quality of the season that is starting, and add or remove berries to match it
        """
        self.current_season_quality = self._draw_season_quality()
        self._apply_season_quality()

    def _season_targets(self):
        """
        Number of berries each holder has this season: its allocation, changed by one berry per agent in the
        holder in good and bad seasons (never below 0)
        """
        change = self.SEASON_QUALITY_CHANGE[self._current_season_quality()] if self.seasons else 0
        return {holder: max(0, allocation_data["berry_allocation"] + change * len(allocation_data["agent_ids"]))
                for holder, allocation_data in self.allocations.items()}

    def _seasonal_berry_target(self, agent):
        """
        Number of berries the agent's holder has this season (None for scenarios without allocations)
        """
        if self.allocations is None:
            return None
        return self._season_targets()[self._holder_of(agent)]

    def _holder_of(self, agent):
        """
        The holder (allocation key) whose berries the agent forages; basic overrides this, since its agents aren't restricted to an allocation
        """
        return agent.allocation_id

    def _start_new_season(self):
        """
        Draw the new season's quality and add or remove berries to match it, then update agents' paths so
        they head for berries that are still there
        """
        #foraged berries regrow in the same step or wait on a regrowth timer, so every other berry should be on the grid at a season change
        for b in self.berries:
            if (b.pos is None or b.foraged) and b not in self.regrowth_timers:
                raise BerryOffGrid(b.unique_id, self.day)
        self.season += 1
        self._start_season_quality()
        for agent in self.living_agents:
            agent.moving_module.reset()
            agent.moving_module.check_nearest_berry(agent.pos)

    def _choose_surplus_berries(self, berries, excess):
        """
        Randomly choose excess of a holder's berries to give up: uncollected berries on the grid first, then, only
        if there aren't enough of those, berries waiting to regrow
        """
        #with no delay above 0 no berry ever waits, so the draw is the same as without regrowth delays
        if self.holder_regrowth_delays is None or not any(self.holder_regrowth_delays.values()):
            return [berries[i] for i in sorted(self.season_rng.choice(len(berries), excess, replace=False))]
        #one permutation of all the holder's berries however many are waiting, so the stream doesn't depend on agents' behaviour
        order = [berries[i] for i in self.season_rng.permutation(len(berries))]
        ranked = [b for b in order if b not in self.regrowth_timers] + [b for b in order if b in self.regrowth_timers]
        return ranked[:excess]

    def _apply_season_quality(self):
        """
        Give each holder as many berries as its target this season: randomly chosen uncollected berries are
        removed from holders above their target, and holders below it get new berries at random cells in their
        region of the grid; carried berries are only counts on agents, so they are never removed. Berries waiting
        to regrow count as their holder's, and are only removed (cancelling their timers) once no uncollected
        berries are left to remove. Every removal comes before any addition, so berries removed from one holder
        can be reused by another
        """
        targets = self._season_targets()
        shortfalls = {}
        for holder in self.allocations:
            held = [b for b in self.berries if b.allocation_id == holder and (not b.foraged or b in self.regrowth_timers)]
            excess = len(held) - targets[holder]
            if excess > 0:
                for berry in self._choose_surplus_berries(held, excess):
                    self._remove_berry(berry)
            shortfalls[holder] = max(0, -excess)
        for holder, shortfall in shortfalls.items():
            for _ in range(shortfall):
                self._add_season_berry(holder)

    def _remove_berry(self, berry):
        """
        Take a berry out of use (off the grid and out of the schedule), keeping it to reuse; a berry waiting to regrow has its timer cancelled
        """
        self.regrowth_timers.pop(berry, None)
        if berry.pos is not None:
            self.grid.remove_agent(berry)
        self.schedule.remove(berry)
        self.berries.remove(berry)
        self.dormant_berries.append(berry)
        self.num_berries -= 1

    def _add_season_berry(self, holder):
        """
        Give holder another berry, placed at a random cell in its region
        """
        def season_cell(berry):
            #two draws per berry from season_rng whatever is on the grid, so the stream doesn't depend on agents' behaviour
            return (int(self.season_rng.integers(berry.min_width, berry.max_width)), int(self.season_rng.integers(berry.min_height, berry.max_height)))
        self._add_berry(holder, season_cell)

    def _add_berry(self, holder, choose_cell):
        """
        Put another berry into use for holder, reusing a dormant one if there is one, at the cell choose_cell(berry) returns
        """
        if self.dormant_berries:
            berry = self._take_dormant_berry()
            self.schedule.add(berry)
        else:
            berry = self._new_berry([0, self.max_width, 0, self.max_height])
        berry.reset()
        self._set_berry_holder(berry, holder)
        self.grid.place_agent(berry, choose_cell(berry))
        self.berries.append(berry)
        self.num_berries += 1
        return berry

    def _take_dormant_berry(self):
        """
        The dormant berry with the lowest id, out of the dormant berries. By id, not by how long it has been dormant: a fresh model (a
        continued run) has no dormant berries and makes new ones with ids counting up from the same point, so either way the berry
        put into use is the one with the lowest id not in use, whatever earlier episodes did
        """
        berry = min(self.dormant_berries, key=lambda b: b.unique_id)
        self.dormant_berries.remove(berry)
        return berry

    def _set_berry_holder(self, berry, holder):
        """
        Give a berry to holder; scenarios where holders have their own region of the grid also set its bounds
        """
        berry.allocation_id = holder

    def _restore_original_berries(self):
        """
        Back to the original berries (season 0) at the start of an episode, after the grid is cleared: berries
        added this episode become dormant and removed original berries come back. A dormant berry can be reused
        by another holder, so berries get their original holders back before they are placed on the grid
        """
        self.season = 0
        original_ids = set(self.original_berry_holders)
        for b in self.berries:
            if b.unique_id not in original_ids:
                self.schedule.remove(b)
                self.dormant_berries.append(b)
        for b in self.original_berries:
            if b in self.dormant_berries:
                self.dormant_berries.remove(b)
                self.schedule.add(b)
        self.berries = list(self.original_berries)
        self.num_berries = len(self.berries)
        for b in self.berries:
            self._set_berry_holder(b, self.original_berry_holders[b.unique_id])

    def _reset_agent(self, agent):
        if agent.agent_type == "berry":
            raise AgentTypeException(agent.agent_type, "berry")
        agent.reset()
        self._place_agent_in_allotment(agent)
        agent.off_grid = False
        self.living_agents.append(agent)
    
    def _reset_berry(self, berry, end_of_episode):
        if berry.agent_type != "berry":
            raise AgentTypeException("berry", berry.agent_type)
        if not end_of_episode:
            self.grid.remove_agent(berry)
        berry.reset()
        #a berry foraged during the episode regrows from the respawn stream; at the end of an episode, every berry is placed afresh
        self._place_agent_in_allotment(berry, respawn=not end_of_episode)

    def _empty_agent_reporter(self):
        agent_reporter = pd.DataFrame({column: [] for column in self.AGENT_REPORT_FIELDS})
        for column in self.extra_agent_report_columns():
            agent_reporter[column] = []
        return agent_reporter

    @property
    def agent_reporter(self):
        """
        This episode's rows of the agent report, as a DataFrame built when it is read, as one-row DataFrames concatenated onto an empty
        report would give it: a column whose values are all numbers is float64, any other column object, and every row has index 0
        """
        if not self._agent_rows:
            return self._empty_agent_reporter()
        columns = list(self.AGENT_REPORT_FIELDS) + list(self.extra_agent_report_columns())
        data = {}
        for i, column in enumerate(columns):
            values = [row[i] for row in self._agent_rows]
            numbers = all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in values)
            data[column] = np.array(values, dtype=float) if numbers else np.array(values, dtype=object)
        return pd.DataFrame(data, index=[0] * len(self._agent_rows))

    def _write_agent_report_row(self, values):
        """
        Append one row to the agent report CSV, formatted as pandas' to_csv formats a one-row DataFrame (None and NaN empty, numbers as
        str gives them). The file is opened once and flushed after every row, so the file is always as writing each row with to_csv left it
        """
        if self._agent_report_file is None:
            self._agent_report_file = open(results_dir()+"agent_reports_"+self.filepath+".csv", "a", newline="", encoding="utf-8")
            self._agent_report_writer = csv.writer(self._agent_report_file, lineterminator=os.linesep)
        self._agent_report_writer.writerow([_csv_value(value) for value in values])
        self._agent_report_file.flush()

    def _close_agent_report(self):
        if self._agent_report_file is not None:
            self._agent_report_file.close()
            self._agent_report_file = None

    def _init_reporters(self):
        os.makedirs(results_dir(), exist_ok=True)
        #this episode's agent report rows, each a list of values in the report's column order (see agent_reporter)
        self._agent_rows = []
        self._agent_report_file = None
        if self.write_data and not self.training:
           if exists(results_dir()+"agent_reports_"+self.filepath+".csv"):
               raise FileExistsException(results_dir()+"agent_reports_"+self.filepath+".csv")
           self.agent_reporter.to_csv(results_dir()+"agent_reports_"+self.filepath+".csv", mode='a',index=False)
        self.model_episode_reporter = pd.DataFrame({column: [] for column in self.EPISODE_REPORT_FIELDS})
        for column in self.extra_episode_report_columns():
            self.model_episode_reporter[column] = []
        if self.write_data:
            self._start_report(results_dir()+"model_episode_reports_"+self.filepath+".csv", list(self.model_episode_reporter.columns))
        if self.track_norms and self.norms_module_type == "bayesian":
            if exists(self._agent_norms_csv_filename()):
                raise FileExistsException(self._agent_norms_csv_filename())
            pd.DataFrame(columns=self._agent_norms_columns()).to_csv(self._agent_norms_csv_filename(), mode='a', index=False)
        self._start_norm_episodes_report()

    def _collect_agent_data(self, agent):
        #in the order of AGENT_REPORT_FIELDS
        values = [agent.unique_id, agent.agent_type, self.episode, self.day, agent.berries, agent.berries_consumed, agent.berries_thrown,
                  agent.health, agent.days_left_to_live, agent.total_days_left_to_live, agent.current_action, agent.current_thrown_to,
                  agent.current_group_thrown_to, agent.current_agent_thrown_to, agent.current_reward, agent.current_sanction, self._num_agent_norms(agent), self.season, self._current_season_quality(),
                  self._seasonal_berry_target(agent), self._allotment_regrowth_delay(agent)]
        extra_values = self.extra_agent_report_values(agent)
        #the scenario's values by column name, in its columns' order (the report's header), whatever order it gives them in
        row = values + [extra_values[column] for column in self.extra_agent_report_columns()]
        self._agent_rows.append(row)
        if self.write_data and not self.training:
            self._write_agent_report_row(row)

    def _collect_model_episode_data(self):
        #every row of the agent reporter is added with index 0, so select this episode's rows by value, not by index
        rows = self.agent_reporter[self.agent_reporter["episode"] == self.episode]
        #in the order of EPISODE_REPORT_FIELDS
        values = [self.episode, self.day, self.epsilon, self._mean_reward(), self._mean_loss(), rows["berries"].max(), rows["berries"].mean(axis=0),
                  rows["berries_consumed"].max(), rows["berries_consumed"].mean(axis=0), self._gini_berries_consumed(),
                  rows["berries_thrown"].mean(axis=0), rows["health"].max(), rows["health"].mean(axis=0), rows["health"].median(),
                  rows["health"].var(axis=0), self.num_agents - len(self.living_agents), len(self.emerged_norms) if self.track_norms else None,
                  self.seed]
        new_entry = self._report_row(self.EPISODE_REPORT_FIELDS, values, self.extra_episode_report_values())
        if self.write_data:
            new_entry.to_csv(results_dir()+"model_episode_reports_"+self.filepath+".csv", header=None, mode='a',index=False)
        return new_entry

    def _update_schedule(self):
        if self.regrowth_timers:
            self._regrow_due_berries()
        scheduled = self.schedule.agents
        #foraged berries, then the step's end-of-step changes, so every agent's row sees the whole step; then dead agents
        for a in scheduled:
            if a.agent_type == "berry" and a.foraged == True:
                self._handle_foraged_berry(a)
        self._end_of_step_dynamics()
        for a in scheduled:
            if a.agent_type != "berry":
                if a.off_grid == False:
                    #the step's days left to live, once every agent has acted (a berry thrown to a by an agent acting after it
                    #included), as its row reports them; before _remove_agent sets a dead agent's to 0
                    a.total_days_left_to_live += a.days_left_to_live
                    self._collect_agent_data(a)
                    if a.done == True:
                        self._remove_agent(a)

    def _handle_foraged_berry(self, berry):
        """
        A berry foraged this step regrows straight away at a random cell, or, with an allotment regrowth delay, waits off the grid until
        its allotment's delay has passed
        """
        if self.holder_regrowth_delays is None or self.holder_regrowth_delays[berry.allocation_id] == 0:
            self._reset_berry(berry, False)
        elif berry not in self.regrowth_timers:
            self.grid.remove_agent(berry)
            self.regrowth_timers[berry] = self.day + self.holder_regrowth_delays[berry.allocation_id]

    def _regrow_due_berries(self):
        """
        Berries whose regrowth timer is due today regrow at a random cell in their allotment, as long as the
        allotment has fewer berries on the grid than its target this season; otherwise the timer is discarded
        and the berry is kept to reuse
        """
        targets = self._season_targets()
        for berry in [b for b, due in self.regrowth_timers.items() if due <= self.day]:
            del self.regrowth_timers[berry]
            on_grid = sum(1 for b in self.berries if b.allocation_id == berry.allocation_id and b.pos is not None)
            if on_grid < targets[berry.allocation_id]:
                berry.reset()
                self._place_agent_in_allotment(berry, respawn=True)
            else:
                self._remove_berry(berry)

    def agent_by_id(self, agent_id):
        """
        The (non-berry) agent with this id, living or dead: dead agents stay in the schedule, off the grid
        """
        for a in self.schedule.agents:
            if a.agent_type != "berry" and a.unique_id == agent_id:
                return a
        return None

    def group_thrown_to(self, giver, receiver):
        """
        Which group giver threw a berry to: "same_group" (its own), or another group that is "better_off_other", "worse_off_other" or
        "equal_other" than its own. A group is better off with more berries this season and, with as many, a shorter regrowth delay
        (allotment). None in scenarios without groups (basic, commons)
        """
        if not self.SHUFFLES_ALLOCATIONS:
            return None
        if receiver.allocation_id == giver.allocation_id:
            return "same_group"
        def access(agent):
            delay = self._allotment_regrowth_delay(agent)
            return (self._seasonal_berry_target(agent), 0 if delay is None else -delay)
        return HarvestAgent._compare_well_off(access(receiver), access(giver))

    def _allotment_regrowth_delay(self, agent):
        """
        Regrowth delay of the agent's allotment (None without allotment regrowth delays)
        """
        if self.holder_regrowth_delays is None:
            return None
        return self.holder_regrowth_delays[agent.allocation_id]

    def _place_agent_in_allotment(self, agent, respawn=False):
        """
        Put an agent or berry not yet on the grid in a random cell of its region: from the placement stream at the start of an episode,
        or the respawn stream for a berry regrowing during one, so how many berries regrow never shifts where the next episode starts
        """
        if not self.grid.exists_empty_cells:
            raise NoEmptyCells
        cell = self._random_allotment_cell(agent, self.respawn_rng if respawn else self.placement_rng)
        self.grid.place_agent(agent, cell)

    def _clear_grid(self):
        for a in self.schedule.agents:
            if a.agent_type != "berry" and a.off_grid:
                continue
            #berries waiting to regrow are already off the grid
            if a.agent_type == "berry" and a.pos is None:
                continue
            self.grid.remove_agent(a)
    
    def _remove_agent(self, agent):
        self.grid.remove_agent(agent)
        agent.off_grid = True
        agent.days_left_to_live = 0
        self.living_agents = [a for a in self.schedule.agents if a.agent_type != "berry" and a.off_grid == False]
    
    def _new_berry(self,allotment,allocation_id=None):
        if allocation_id != None:
            allocation_id = "allocation_"+str(allocation_id)
        berry = Berry(self.berry_id,self,allotment,allocation_id)
        self.schedule.add(berry)
        self.berry_id += 1
        return berry
    
    def _random_allotment_cell(self, agent, rng):
        width = int(rng.integers(agent.min_width, agent.max_width))
        height = int(rng.integers(agent.min_height, agent.max_height))
        return (width, height)
    
    def _generate_resource_allocations(self, num_agents):
        """
        Returns a list of starting berry counts, one per agent, modelling an unequal distribution
        of resources across the society (used by colours/allotment/capabilities scenarios; never
        called by basic_harvest). For num_agents in {2,4,6,20}, returns a hand-picked, hardcoded
        inequality pattern -- these are the exact, reproducible configurations behind the paper's
        published results, not arbitrary sample data. For any other agent count, falls back to _generate_zipf_distribution
        to generate an equivalently-shaped inequality programmatically.
        Side effect: overwrites self.num_start_berries with sum(resources) -- the num_start_berries
        passed into the model's constructor does NOT directly control the final berry count for
        these scenarios; it's silently discarded here for the four hardcoded agent counts, and only
        used as a target total for the Zipf fallback (see _generate_zipf_distribution).
        """
        if num_agents == 2:
            resources = [5, 1]
        elif num_agents == 4:
            resources = [5, 3, 2, 2]
        elif num_agents == 6:
            resources = [5, 2, 3, 2, 5, 1]
        elif num_agents == 20:
            resources = [5, 5, 3, 5, 5, 3, 5, 2, 3, 2, 5, 1, 5, 2, 1, 2, 2, 1, 2, 2]
        else:
            resources = self._generate_zipf_distribution(num_agents)
        self.num_start_berries = sum(resources)
        return resources
    
    def _generate_zipf_distribution(self, num_agents):
        """
        Distributes self.num_start_berries (the target total, read here before
        _generate_resource_allocations overwrites it) across num_agents agents in a Zipf's-law
        ("few haves, many have-nots") shape, matching the character of the hardcoded distributions
        this is a fallback for.
        """
        total_resources = self.num_start_berries

        # Generate Zipf-like distribution
        weights = 1 / np.arange(1, num_agents + 1)  # [1, 1/2, 1/3, ...] -- rank 0 gets the largest share
        weights /= weights.sum()
        allocations = (weights * total_resources).astype(int)

        #.astype(int) truncates each share toward zero, which can only ever lose berries to
        #rounding (never gain), so diff is always >= 0; redistribute that shortfall one berry at a
        #time to a random agent so the total exactly matches total_resources
        #(drawn from the run's resources stream, afresh on each call, so every call in a run gives the same resources)
        rng = seeding.run_rng(self.seed, "resources")
        diff = total_resources - allocations.sum()
        for _ in range(abs(diff)):
            i = rng.integers(num_agents)
            allocations[i] += np.sign(diff)

        #without this, agent index/unique_id 0 would always be the richest agent, since the Zipf
        #weighting always puts the largest share at rank 0 -- shuffle to decouple "who is agent 0"
        #from "who is rich" while keeping the overall few-rich-many-poor distribution shape
        rng.shuffle(allocations)
        self.num_start_berries = int(allocations.sum())
        return allocations.tolist()

    def _gini_berries_consumed(self):
        #over every agent, dead or alive, so an episode that ends with every agent dead still has its inequality measured
        return gini([a.berries_consumed for a in self.schedule.agents if a.agent_type != "berry"])