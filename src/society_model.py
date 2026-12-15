from mesa import Model
import pandas as pd
import numpy as np
import json
import os
import tensorflow
from tensorflow import keras
from . import seeding
from .checkpoints import recorded_agent_types
from .output_paths import results_dir
from .exceptions import FileExistsException
from .exceptions import MixedSocietyException
from .agent.modules.norms_module import antecedent_of, consequent_of
from .norms_config import DEFAULT as DEFAULT_NORMS_CONFIG
from os.path import exists

class SocietyModel(Model):
    """
    What every society of learning agents shares, whatever its environment: seeding, choosing the baseline half of a mixed society,
    reports written one episode (or step) at a time, norm bookkeeping, and means over agents. HarvestModel and FruitMarketModel build on it.

    run_simulation drives a model through step(), finish_episode(collect_data), training, epsilon, min_epsilon, episode, max_episodes and
    _mean_reward(). Agents ask their model for observe(agent), observation_size(agent), agent_actions(agent), action_mask(agent) and
    get_society_well_being(observer, norms_observation, ethics_observation).
    Subclasses set seed (via _set_seed), num_agents, schedule, training, filepath, episode, day, living_agents, previous_learned_norms,
    societal_norm_emergence_threshold and min_agents_for_norm, and start each episode's norm bookkeeping (emerged_norms, norm_window_end)
    with _start_norm_episode.
    """

    #a test run's per-step log (src/step_log.py), attached by run.py's --log-steps; None: off
    step_log = None
    #the rule-based norms' settings (src/norms_config.py), read by each agent as it builds its NormsModule, so it must be set before the
    #agents are built; None: the defaults (the legacy antecedent, λ = 0.95)
    norms_config = None
    #the norm labels (consequents) the environment counts as cooperative, for the per-episode norms file's first_cooperative_step; compared
    #exactly with a norm's consequent (consequent_of), so a changed label is never silently counted
    COOPERATIVE_NORM_LABELS = frozenset()
    #the per-episode norms file, <filepath>_norm_episodes.csv beside <filepath>_emerged_norms.json (docs/norms_analysis.md, Step 3)
    NORM_EPISODES_SUFFIX = "_norm_episodes.csv"

    def get_num_agents(self):
        return self.num_agents

    def norms_settings(self):
        """The run's NormsConfig: norms_config, or the defaults when none is set"""
        return self.norms_config or DEFAULT_NORMS_CONFIG

    def ethics_well_being(self, agent):
        """
        The society's well-being as agent's ethics module compares it this step, as "before": one entry per living agent, agent's own
        included, in the environment's fixed order. Read-only (no random draws), so reading it for any agent, baseline included, changes
        nothing a run does. LearningAgent reads it once per step and hands the same vector to the ethics module, the norms' antecedent
        and the step log (docs/norms_analysis.md, Well-being scale)
        """
        raise NotImplementedError

    def ethics_index(self, agent):
        """agent's position in ethics_well_being(agent)"""
        raise NotImplementedError

    def agent_alive(self):
        """Whether each agent is alive, by agent id (0 to num_agents - 1): the step log's alive_<id> columns"""
        raise NotImplementedError

    def _finish_step_log(self, collect_data):
        """The step log's episode is written when the episode ends; finish_episode(collect_data=False) ends a run on an episode that never ran"""
        if self.step_log is not None:
            if collect_data:
                self.step_log.flush()
            else:
                self.step_log.discard()

    def _set_seed(self, seed):
        """
        Record the run seed every random stream is derived from (src/seeding.py), and make TensorFlow's ops deterministic (process-wide,
        so it stays on for any later models in the same process: a run is meant to have a process of its own). The global seeds
        (python's random, numpy's global RNG, tensorflow's) are set too, only so that any draw not given a stream of its own is still
        reproducible; none is relied on. Must run before any agents are created. seed=None leaves the run unseeded.
        """
        self.seed = seed
        if seed is None:
            return
        keras.utils.set_random_seed(seed)
        tensorflow.config.experimental.enable_op_determinism()
        self.reset_randomizer(seed)

    #a training run saves its checkpoint every this many episodes, and at the end of the run (set by run.py's --checkpoint-every)
    checkpoint_every = 1
    REPLAY_BUFFER_FILE = "replay_buffer.npz"

    def _decide_checkpoint(self, finishing_run):
        """
        Whether the episode being finished saves a checkpoint (read by each agent's finish_episode): every checkpoint_every episodes,
        and when the run finishes
        """
        self.saving_checkpoint = self.training and (finishing_run or self.episode % self.checkpoint_every == 0)

    def _replay_buffer_paths(self):
        #one per agent type (agents of a type share one buffer), kept in the folder of the type's lowest-id agent:
        #<checkpoint folder>/<type>/agent_<id>/replay_buffer.npz
        paths = {}
        for agent in sorted(self.schedule.agents, key=lambda a: a.unique_id):
            module = getattr(agent, "decision_module", None)
            if module is not None and hasattr(module, "q_checkpoint_path") and agent.agent_type in self.shared_replay_buffers:
                paths.setdefault(agent.agent_type, os.path.join(os.path.dirname(module.q_checkpoint_path), self.REPLAY_BUFFER_FILE))
        return paths

    def save_replay_buffers(self):
        """
        Save each agent type's replay buffer with the checkpoint, so a continued run learns from the experiences the run it continues had
        """
        for agent_type, path in self._replay_buffer_paths().items():
            buffer = self.shared_replay_buffers[agent_type]
            writing = path[:-len(".npz")] + ".writing.npz"
            np.savez(writing, **{key: np.asarray(values) for key, values in buffer.items()})
            os.replace(writing, path)

    def restore_replay_buffers(self):
        """
        A continued run's replay buffers, as its checkpoint saved them (left empty for a checkpoint saved without them)
        """
        for agent_type, path in self._replay_buffer_paths().items():
            if os.path.exists(path):
                with np.load(path) as saved:
                    buffer = self.shared_replay_buffers[agent_type]
                    for key in buffer:
                        buffer[key][:] = list(saved[key])

    def _start_episode_streams(self):
        """
        Reseed the environment streams for the episode starting (self.episode), from the seed and the episode alone; here, Mesa's
        model RNG, which decides the order agents act in. Models with other environment streams add theirs
        """
        if self.seed is not None:
            self.reset_randomizer(seeding.episode_seed(self.seed, self.episode, "activation"))

    def _choose_agent_types(self, society_mix):
        """
        Choose which agents are baseline: none in a homogeneous society; in a mixed society, half the agents, chosen from the seed (see
        _choose_baseline_ids), since agent ids decide resources in some scenarios and neither type should always get the better ones
        """
        self.baseline_ids = set() if society_mix == "homogeneous" else self._choose_baseline_ids(self._mixed_society_rng())

    def _use_recorded_agent_types(self, society_mix, checkpoint_path):
        """
        A test of a mixed society trained together has the agent types its training recorded (beside its checkpoints), not ones chosen
        from this run's seed: a test run is seeded from the test seed, which needn't choose the agents its training did
        """
        if self.training or society_mix == "homogeneous" or not checkpoint_path:
            return
        recorded = recorded_agent_types(checkpoint_path)
        if recorded:
            self.baseline_ids = {int(name.split("_")[1]) for name, agent_type in recorded.items() if agent_type == "baseline"}

    def _mixed_society_rng(self):
        #its own stream from the seed, so choosing the baseline agents doesn't shift any other random draws
        return seeding.run_rng(self.seed, "mixed_society")

    def _choose_baseline_ids(self, rng):
        """
        A random half of the agent ids (scenarios with layouts that must keep both types together or apart override this)
        """
        return {int(agent_id) for agent_id in rng.choice(self.num_agents, self._half_population(), replace=False)}

    def _agent_type_of(self, agent_id, agent_type):
        return "baseline" if agent_id in self.baseline_ids else agent_type

    def _half_population(self):
        """
        Size of each half of a mixed society (agent_type and baseline), which needs an even number of agents
        """
        if self.num_agents % 2 != 0:
            raise MixedSocietyException(f"half the agents are baseline, so the number of agents must be even, got {self.num_agents}")
        return self.num_agents // 2

    def _start_report(self, report_path, columns):
        """
        Start a report written one episode (or step) at a time with its header, never overwriting one, unless a continued training run
        is carrying on its report
        """
        if self.training and self.episode > 1 and exists(report_path):
            self._continue_report(report_path, columns)
        else:
            if exists(report_path):
                raise FileExistsException(report_path)
            pd.DataFrame(columns=columns).to_csv(report_path, mode='a', index=False)

    def _continue_report(self, report_path, columns=None):
        """
        A continued training run carries on its report, without the episodes it is about to train again, and with the report's current
        columns (empty in earlier rows for any it didn't have); written beside it and moved over it, so stopping now leaves the report whole
        """
        reports = pd.read_csv(report_path)
        keep = (reports["episode"] < self.episode).to_numpy()
        writing_path = report_path+".writing"
        with open(report_path, newline="") as file:
            lines = file.read().splitlines(keepends=True)
        if (columns is None or list(reports.columns) == list(columns)) and len(lines) == len(keep) + 1:
            #the rows kept as they were written (rewriting them through pandas would change how some numbers are written), so a
            #continued run's report is the same as an uninterrupted run's
            with open(writing_path, "w", newline="") as file:
                file.write(lines[0] + "".join(line for line, kept in zip(lines[1:], keep) if kept))
        else:
            reports = reports[keep]
            if columns is not None and list(reports.columns) != list(columns):
                reports = reports.reindex(columns=columns)
            reports.to_csv(writing_path, index=False)
        os.replace(writing_path, report_path)

    def _report_row(self, fields, values, extra_values):
        """One report row: each field's value, then each column a scenario adds"""
        return pd.DataFrame({**{column: [value] for column, value in zip(fields, values, strict=True)},
                             **{column: [value] for column, value in extra_values.items()}})

    def _num_agent_norms(self, agent):
        """
        Size of an agent's norm base: behaviours in its behaviour base (rule-based), or behaviours
        it has learned (Bayesian, whose candidate set is fixed). None if norms aren't tracked.
        """
        if not self.track_norms:
            return None
        if self.norms_module_type == "rule_based":
            return len(agent.norms_module.behaviour_base)
        return agent.norms_module.num_learned_behaviours()

    def _append_norm_dict_to_file(self, norm_dictionary, filename):
        """
        Persists the current episode's emerged norms into filename, keyed by episode number
        Rewrites the whole file from a full in-memory dict each call so the file on disk is always valid,
        complete JSON, rather than relying on the run reaching its final episode to write a closing brace.
        Once this model has written the file, a new episode is appended instead (see _append_norm_episode), which gives the same text
        """
        if self._append_norm_episode(norm_dictionary, filename):
            return
        if exists(filename):
            with open(filename, "r") as file:
                try:
                    all_episodes = json.load(file)
                except json.JSONDecodeError:
                    print(f"Warning: {filename} was not valid JSON (likely left over from an interrupted run); starting a new norms file")
                    all_episodes = {}
        else:
            all_episodes = {}
        norm_list = [{key: value} for key, value in norm_dictionary.items()]
        all_episodes[str(self.episode)] = norm_list
        with open(filename, "w") as file:
            json.dump(all_episodes, file, indent=4)
        self._norms_file_written = (filename, set(all_episodes), os.stat(filename))

    def _append_norm_episode(self, norm_dictionary, filename):
        """
        Add this episode to a norms file this model wrote last (unchanged since: same size and modification time) without reading and
        rewriting it: json.dump(..., indent=4) writes each episode of the dict as the same text whatever else is in it, so the episode's
        text goes in before the closing "\\n}" and the file is exactly what the full rewrite would write. Returns False (nothing written)
        when the file isn't the one this model last wrote, or already has this episode (which the full rewrite replaces in place)
        """
        written = getattr(self, "_norms_file_written", None)
        key = str(self.episode)
        if written is None or written[0] != filename or key in written[1] or not exists(filename):
            return False
        before = os.stat(filename)
        if (before.st_size, before.st_mtime_ns) != (written[2].st_size, written[2].st_mtime_ns):
            return False
        norm_list = [{name: value} for name, value in norm_dictionary.items()]
        #'{\n    "<episode>": [...]\n}' without its braces: the episode's text as it appears in the whole dict
        episode_text = json.dumps({key: norm_list}, indent=4)[1:-2]
        with open(filename, "rb+") as file:
            file.seek(before.st_size - 2)
            if file.read(2) != b"\n}":
                return False
            file.seek(before.st_size - 2)
            file.write(("," + episode_text + "\n}").encode())
        written[1].add(key)
        self._norms_file_written = (filename, written[1], os.stat(filename))
        return True

    def _analyse_agent_norms(self):
        """
        Collects one row per agent summarising the norms it has learned by the end of this episode and
        appends them to agent_norms_<filepath>.csv. Gained/lost compare against the behaviours the same
        agent had learned at the end of the previous episode (posteriors decay between episodes, so
        behaviours can be lost as well as gained). Cooperative norms are learned commitments to throw a
        berry to another agent ("IF ... THEN throw"); uncooperative norms are learned prohibitions on
        throwing ("IF ... THEN NOT throw"). Agents' throw_X actions are collapsed to "throw" for norms.
        """
        rows = []
        for agent in self.schedule.agents:
            if agent.agent_type == "berry":
                continue
            learned = agent.norms_module.get_learned_behaviours()
            learned_ids = {b["id"] for b in learned}
            previous_ids = self.previous_learned_norms.get(agent.unique_id, set())
            rows.append({"episode": self.episode,
                         "agent_id": agent.unique_id,
                         "agent_type": agent.agent_type,
                         "end_day": self.day,
                         "num_learned_norms": len(learned),
                         "num_learned_prohibitions": sum(b["type"] == "prohibition" for b in learned),
                         "num_learned_commitments": sum(b["type"] == "commitment" for b in learned),
                         "num_gained_norms": len(learned_ids - previous_ids),
                         "num_lost_norms": len(previous_ids - learned_ids),
                         "mean_learned_posterior": float(np.mean([b["posterior"] for b in learned])) if learned else None,
                         "num_observed_behaviours": sum(agent.norms_module.behaviour_counts(*view)[0] > 0 for view in agent.norms_module.iter_behaviours()),
                         "num_learned_cooperative_norms": sum(b["type"] == "commitment" and b["action"] == "throw" for b in learned),
                         "num_learned_uncooperative_norms": sum(b["type"] == "prohibition" and b["action"] == "throw" for b in learned)})
            self.previous_learned_norms[agent.unique_id] = learned_ids
        pd.DataFrame(rows, columns=self._agent_norms_columns()).to_csv(self._agent_norms_csv_filename(), header=None, mode='a', index=False)

    def _agent_norms_csv_filename(self):
        return results_dir()+"agent_norms_"+self.filepath+".csv"

    def _agent_norms_columns(self):
        return ["episode", "agent_id", "agent_type", "end_day", "num_learned_norms", "num_learned_prohibitions",
                "num_learned_commitments", "num_gained_norms", "num_lost_norms", "mean_learned_posterior",
                "num_observed_behaviours", "num_learned_cooperative_norms",
                "num_learned_uncooperative_norms"]

    def _start_norm_episode(self):
        """
        Start an episode's rule-based norm bookkeeping: no norm has emerged, and the window in which one can emerge is open
        (norm_window_end None) until living agents fall below min_agents_for_norm or the episode ends
        """
        self.emerged_norms = {}
        self.norm_window_end = None

    def _check_emerged_norms(self):
        """
        function to check the current emerged norms at this step and update the norms that have emerged across the whole episode
        for each living agent, add the behaviours it holds (NormsModule.held_behaviours) to society_norms_snapshot
        filter society_norms_snapshot by emergence threshold
        update norms emerged across the whole episode with the norms emerged at this step
        A norm needs at least min_agents_for_norm living agents (3 by default; docs/norms_analysis.md, Step 3): with 2, the 90% threshold is
        met by two policies agreeing. The step living agents first fall below it closes the episode's norm window (norm_window_end): agents
        don't come back within an episode, so no later step can have a norm. A society that starts below it never opens the window (0)
        No norm emerges in the burn-in, the episode's first norm_burn_in_days steps, and only uses after it count towards holding
        (NormsModule.held); the norm window never ends before the first step a norm could emerge on
        Agents record a use at the model's day as they act, one less than self.day here, so their holding is read at self.day - 1
        """
        if len(self.living_agents) < self.min_agents_for_norm:
            if self.norm_window_end is None:
                self.norm_window_end = self._norm_window_end(self.day) if self.num_agents >= self.min_agents_for_norm else 0
            return
        if self.day <= self.norms_settings().norm_burn_in_days:
            return
        emergence_threshold = len(self.living_agents) * self.societal_norm_emergence_threshold
        society_norms_snapshot = {}
        for agent in self.schedule.agents:
            if agent.agent_type != "berry" and not agent.off_grid:
                for norm_name, norm_value in agent.norms_module.held_behaviours():
                    #the society's totals at this step: reward, numerosity (times used by individual agents) and fitness summed over agents,
                    #and adoption, the number of agents holding the behaviour. Fitness is read now, at this step (after the model's day has
                    #been incremented, so this step's uses already carry one factor of λ: docs/norms_analysis.md, Step 2). steps_held is
                    #summed over holders too, and active_holders counts those that used it within the last hold_window steps
                    totals = society_norms_snapshot.setdefault(norm_name, {"reward": 0, "numerosity": 0, "fitness": 0, "adoption": 0,
                                                                          "steps_held": 0, "active_holders": 0, "antecedent_labels": None})
                    for key in ["reward", "numerosity"]:
                        totals[key] += norm_value[key]
                    totals["fitness"] += agent.norms_module.fitness(norm_value, self.day)
                    totals["adoption"] += 1
                    totals["steps_held"] += agent.norms_module.steps_held_at(norm_value, self.day - 1)
                    totals["active_holders"] += agent.norms_module.actively_held(norm_value, self.day - 1)
                    if totals["antecedent_labels"] is None:
                        totals["antecedent_labels"] = agent.norms_module.antecedent_labels.get(antecedent_of(norm_name))
        for norm_name, totals in society_norms_snapshot.items():
            if totals["adoption"] >= emergence_threshold:
                self._update_episode_emerged_norm(norm_name, totals, totals["active_holders"] >= emergence_threshold)

    def _norm_window_end(self, day):
        """An episode's norm window ending at day, never before the first step a norm could emerge on, the one after the burn-in"""
        return max(day, self.norms_settings().norm_burn_in_days + 1)

    def _update_episode_emerged_norm(self, norm_name, norm_value, active):
        """
        Overwrite an emerged norm's statistics with the society's current totals (agents' behaviour
        bases already hold running totals for the episode) and track when the norm was held:
        first and last day above the emergence threshold, and number of days held; and, if enough agents actively hold it now (active),
        the number of such days and the last one (None: it never was). What the norm says is stored in fields beside its name, its
        consequent and its antecedent's labels in order, so the analysis never parses the name
        """
        norm = self.emerged_norms.setdefault(norm_name, {"consequent": consequent_of(norm_name),
                                                         "antecedent_labels": norm_value["antecedent_labels"],
                                                         "first_day_held": self.day, "days_held": 0, "days_active": 0, "last_active_day": None})
        #adoption: the number of living agents with the norm in their behaviour base on the last day it was held, of living_agents alive
        for key in ["reward", "numerosity", "fitness", "adoption", "steps_held"]:
            norm[key] = norm_value[key]
        norm["living_agents"] = len(self.living_agents)
        norm["last_day_held"] = self.day
        norm["days_held"] += 1
        if active:
            norm["days_active"] += 1
            norm["last_active_day"] = self.day

    def _norm_episodes_path(self):
        return results_dir()+self.filepath+self.NORM_EPISODES_SUFFIX

    def _norm_episodes_columns(self):
        return (["episode", "norm_window_end", "min_agents_for_norm", "first_norm_step", "first_cooperative_step"]
                + [f"behaviours_clipped_{agent_id}" for agent_id in range(self.num_agents)])

    def _start_norm_episodes_report(self):
        """
        Start <filepath>_norm_episodes.csv when rule-based norms are tracked, with its header, never overwriting one (a continued training
        run carries its own on, as for the episode report). A file of its own, not columns of the episode report, so a run without norms
        writes exactly what it did before (docs/norms_analysis.md, Step 2)
        """
        if self.track_norms and self.norms_module_type == "rule_based":
            self._start_report(self._norm_episodes_path(), self._norm_episodes_columns())

    def _norm_episode_values(self):
        """
        This episode's row of the per-episode norms file, read before agents reset their behaviour bases:
            norm_window_end -- the step living agents fell below min_agents_for_norm, or the episode's last step if they never did (0 if the
                society never had that many), and never before the first step after the burn-in; the censoring time of the emergence
                curves (Step 5). Steps count from 1, as first_day_held does
            min_agents_for_norm -- the minimum this run used
            first_norm_step -- the first step any norm emerged (first_day_held), empty if none did
            first_cooperative_step -- the first step a norm whose consequent is one of COOPERATIVE_NORM_LABELS emerged, empty if none did
            behaviours_clipped_<agent id> -- behaviours each agent's clipping removed this episode (NormsModule.behaviours_clipped)
        """
        firsts = [(norm["first_day_held"], consequent_of(name)) for name, norm in self.emerged_norms.items()]
        clipped = {agent.unique_id: agent.norms_module.behaviours_clipped for agent in self.schedule.agents if agent.agent_type != "berry"}
        return ([self.episode, self._norm_window_end(self.day) if self.norm_window_end is None else self.norm_window_end, self.min_agents_for_norm,
                 min((step for step, _ in firsts), default=None),
                 min((step for step, consequent in firsts if consequent in self.COOPERATIVE_NORM_LABELS), default=None)]
                + [clipped[agent_id] for agent_id in range(self.num_agents)])

    def _write_norm_episode(self):
        """Append this episode's row to <filepath>_norm_episodes.csv (see _norm_episode_values)"""
        pd.DataFrame([self._norm_episode_values()], columns=self._norm_episodes_columns()).to_csv(
            self._norm_episodes_path(), header=None, mode="a", index=False)

    def _mean_loss(self):
        return self._mean_over_agents(lambda agent: agent.get_mean_loss()) if self.training else 0

    def _mean_reward(self):
        return self._mean_over_agents(lambda agent: agent.total_episode_reward)

    def _mean_epsilon(self):
        return self._mean_over_agents(lambda agent: agent.get_epsilon())

    def _mean_over_agents(self, value):
        """
        Mean of value(agent) over every agent, dead or alive (summed in schedule order); 0 when they sum to 0
        """
        m = 0
        for agent in self.schedule.agents:
            if agent.agent_type != "berry":
                m += value(agent)
        if m == 0:
            return 0
        return m / self.num_agents
