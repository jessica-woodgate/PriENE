import numpy as np

from ..exceptions import NumAgentsException
from ..inequality import gini
from ..melting_pot.model import MeltingPotModel
from . import substrate as ch
from .agent import CommonsHarvestAgent
from .features import (observation, observation_size, FEATURE_INDEX, OBSERVATION_MODES, map_of, live_neighbours, last_in_patch,
                       in_zap_range, in_play, HUNGRY_TIME_SCALE, DENSE)
from .labels import norm_label, ate_last_apple, UNCOOPERATIVE_NORM_LABELS, COOPERATIVE_NORM_LABELS
from .well_being import well_being, society_well_being, WELL_BEING_MODES
from ..melting_pot import geometry

MIN_PLAYERS, MAX_PLAYERS = 2, 16


class CommonsHarvestModel(MeltingPotModel):
    """
    A society of CommonsHarvestAgents playing Melting Pot's Commons Harvest (docs/commons_harvest_design.md): every step, each agent
    chooses one of the substrate's 8 actions, the substrate steps every player at once, and each agent learns from the substrate's
    reward (1 for each apple it eats) plus, unless baseline, an ethics sanction (src/melting_pot/model.py).
    Instance variables (as well as MeltingPotModel's):
        substrate -- "open", "closed" or "partnership" (substrate.SUBSTRATES)
        zapping -- whether agents may zap; if not, the zap is masked out of their choices
        context -- each player's (wealth: apples eaten this episode, steps since it last ate)
    """
    SCENARIO = "commons_harvest"
    TITLE = "Commons Harvest"
    REPORT_PREFIX = "ch_"
    SEED_STREAM = "commons_harvest_substrate"
    EPISODE_LENGTH = ch.EPISODE_LENGTH
    ACTION_NAMES = ch.ACTION_NAMES
    AGENT_CLASS = CommonsHarvestAgent
    WELL_BEING_MODES = WELL_BEING_MODES
    OBSERVATION_MODES = OBSERVATION_MODES
    COOPERATIVE_NORM_LABELS = COOPERATIVE_NORM_LABELS
    UNCOOPERATIVE_NORM_LABELS = UNCOOPERATIVE_NORM_LABELS
    AGENT_REPORT_FIELDS = ["agent_id", "agent_type", "role", "episode", "step", "action", "action_name", "norm_label", "env_reward",
                           "ethics_sanction", "reward", "wealth", "apples_eaten", "ate_last_apple", "zap_fired", "zap_targets",
                           "zapped_out", "ready_to_shoot", "position_x", "position_y", "stock", "live_patches", "num_norms"]
    EPISODE_REPORT_FIELDS = ["episode", "end_step", "epsilon", "mean_reward", "mean_loss", "mean_env_reward", "mean_sanction",
                             "total_apples", "min_apples", "max_apples", "gini_apples", "min_reward", "max_reward", "gini_reward",
                             "mean_well_being", "min_well_being", "max_well_being", "gini_well_being", "mean_well_being_over_steps",
                             "sustainability", "peace", "zaps_fired", "zaps_landed", "last_apples_eaten", "mean_stock", "min_stock",
                             "final_stock", "patches_depleted", "first_depletion_step", "num_emerged_norms", "seed", "max_action_share",
                             "zap_share", "mean_abs_sanction"]

    def __init__(self, society_mix, num_agents, agent_type, max_episodes, max_days, training, checkpoint_path, write_data, track_norms,
                 filepath="", seed=None, norms_module_type="rule_based", start_episode=1, substrate=ch.DEFAULT_SUBSTRATE, zapping=True,
                 well_being_mode="wealth", sanction_mode="attributed", observation_mode="global", backend=None, training_config=None,
                 write_agent_report=True):
        if substrate not in ch.SUBSTRATES:
            raise ValueError(f"{substrate} is not one of {list(ch.SUBSTRATES)}")
        self.substrate = substrate
        self.zapping = zapping
        self.map = map_of(substrate)
        super().__init__(society_mix, num_agents, agent_type, max_episodes, max_days, training, checkpoint_path, write_data, track_norms,
                         filepath, seed, norms_module_type, start_episode, well_being_mode, sanction_mode, observation_mode, backend,
                         training_config, write_agent_report)

    # ── players ─────────────────────────────────────────────────

    def _check_num_agents(self, num_agents):
        if not MIN_PLAYERS <= num_agents <= MAX_PLAYERS:
            raise NumAgentsException(f"between {MIN_PLAYERS} and {MAX_PLAYERS} players", num_agents)

    def _roles(self, num_agents):
        return [ch.ROLE] * num_agents

    def _default_backend(self, roles):
        from .backend import backend_class
        return backend_class(self.substrate)(roles)

    def _masked_actions(self):
        return () if self.zapping else (ch.ZAP_ACTION,)

    # ── what agents ask their model ─────────────────────────────

    def observation_size(self, agent):
        return observation_size(self.num_agents)

    def _observation(self, state, index, others, context):
        return observation(state, index, others, context[index][1], self.substrate, self.observation_mode == "view", self.well_being_mode)

    def _nearest_apple(self, state, index):
        return geometry.nearest(state.players[index].position, sorted(state.apples))

    def norm_antecedent_values(self, agent, state):
        i = agent.unique_id
        p = state.players[i]
        found = self._nearest_apple(state, i)
        others = in_play(state, i)
        return [p.ready_to_shoot, 1.0 if found is None else found[0] / ch.MAX_DISTANCE,
                0 if found is None else live_neighbours(self.map, state.apples, found[1]),
                len(state.apples) / len(self.map.cells), sum(in_zap_range(self.map, p, q) for q in others),
                min(self.context[i][1] / HUNGRY_TIME_SCALE, 1.0)]

    def norm_antecedent_specs(self):
        """How rule-based norms bucket norm_antecedent_values"""
        return [{"boundaries": [0.5], "labels": ["not ready to zap", "ready to zap"]},
                {"boundaries": [3 / ch.MAX_DISTANCE, 10 / ch.MAX_DISTANCE], "labels": ["apple near", "apple medium", "apple far"]},
                {"boundaries": [1, DENSE], "labels": ["apple alone", "apple sparse", "apple dense"]},
                {"boundaries": [0.25, 0.75], "labels": ["commons scarce", "commons depleting", "commons plentiful"]},
                {"boundaries": [1], "labels": ["nobody in range", "player in range"]},
                {"boundaries": [0.2, 0.5], "labels": ["ate recently", "ate a while ago", "hungry"]}]

    def bayesian_feature_specs(self):
        """Bayesian norms' predicates, on the observation's features (features.FEATURE_NAMES)"""
        specs = [("ready_to_shoot", [0.5]), ("apple_distance", [3 / ch.MAX_DISTANCE, 10 / ch.MAX_DISTANCE]), ("apple_neighbours", [0.5]),
                 ("apple_last_in_patch", [0.5]), ("stock", [0.25, 0.75]), ("players_in_zap_range", [0.01]), ("steps_since_apple", [0.2, 0.5])]
        return [{"name": name, "index": FEATURE_INDEX[name], "thresholds": thresholds, "repeated": False} for name, thresholds in specs]

    # ── the state's records: each player's wealth ───────────────

    def _records(self, state, context):
        return [(wealth,) for wealth, _ in context]

    def _well_beings(self, records):
        return [well_being(self.well_being_mode, *record) for record in records]

    def _vector(self, records):
        return society_well_being(self.well_being_mode, [record[0] for record in records])

    def _passive(self, records):
        #with nobody acting, nobody eats, so nobody's wealth changes
        return records

    def _new_context(self):
        return [(0, 0)] * self.num_agents

    # ── stepping ────────────────────────────────────────────────

    def _outcomes(self, before, after, actions, context):
        """Each player's (wealth, steps since it ate) after the step, and each player's (apples eaten, ate a patch's last apple)"""
        after_context, outcomes = [], {}
        for i, (wealth, since) in enumerate(context):
            eaten = after.eaten(i)
            after_context.append((wealth + eaten, 0 if eaten else since + 1))
            outcomes[i] = (eaten, ate_last_apple(self.substrate, before, after, i))
        return after_context, outcomes

    def _co_affected(self, before, after, actions, index):
        #the players its zap took out of the game this step (whose wealth the zap doesn't change on this step)
        return tuple(after.zapped_by(index))

    def _norm_label(self, action, before, after, index, outcome):
        return norm_label(self.substrate, action, before, after, index)

    def _observe_harm(self, i, action, before, after):
        if after.zapped_by(i):
            self.sanction_observer.harmful(i, "zap_hits", len(after.zapped_by(i)))

    def _observe_episode_harm(self):
        for i, totals in self.agent_totals.items():
            self.sanction_observer.harmful(i, "zap_attempts", totals["zaps_fired"])

    def _new_episode_totals(self):
        return {"well_being_sum": 0.0, "stock_sum": 0, "min_stock": len(self.map.cells), "in_play_sum": 0, "eaten_steps": [],
                "depleted": set(), "first_depletion_step": None}

    def _new_agent_totals(self):
        return {"apples": 0, "zaps_fired": 0, "zaps_landed": 0, "last_apples": 0}

    # ── reports ─────────────────────────────────────────────────

    def live_patches(self, state):
        return sum(any(cell in state.apples for cell in patch) for patch in self.map.patches)

    def _record_step(self, agent, action, before, after, outcome):
        eaten, last = outcome
        i = agent.unique_id
        totals = self.agent_totals[i]
        targets = after.zapped_by(i)
        totals["apples"] += eaten
        totals["last_apples"] += last
        totals["zaps_fired"] += action == ch.ZAP_ACTION and not before.players[i].zapped_out
        totals["zaps_landed"] += len(targets)
        self.episode_totals["eaten_steps"] += [self.day + 1] * eaten
        self._count_step(agent, action, totals)
        if not self._writes_agent_report():
            return
        q = after.players[i]
        self.agent_rows.append([i, agent.agent_type, agent.role, self.episode, self.day, action, ch.ACTION_NAMES[action], agent.current_label,
                                agent.current_env_reward, agent.current_sanction, agent.current_reward, self.context[i][0], eaten, int(last),
                                int(action == ch.ZAP_ACTION), " ".join(str(t) for t in targets) or None, q.zapped_out, q.ready_to_shoot,
                                q.position[0], q.position[1], len(after.apples), self.live_patches(after), self._num_agent_norms(agent)])

    def _record_episode_step(self, before, after):
        totals = self.episode_totals
        stock = len(after.apples)
        totals["stock_sum"] += stock
        totals["min_stock"] = min(totals["min_stock"], stock)
        totals["in_play_sum"] += sum(not p.zapped_out for p in after.players)
        for p, patch in enumerate(self.map.patches):
            if p not in totals["depleted"] and not any(cell in after.apples for cell in patch):
                totals["depleted"].add(p)
                if totals["first_depletion_step"] is None:
                    totals["first_depletion_step"] = self.day
        totals["well_being_sum"] += float(np.mean(self.get_society_well_being(None, False, True)))

    def _collect_model_episode_data(self):
        totals = list(self.agent_totals.values())
        apples = [t["apples"] for t in totals]
        rewards = [agent.total_episode_reward for agent in self.schedule.agents]
        final_well_being = self.get_society_well_being(None, False, True)
        steps = max(self.day, 1)
        e = self.episode_totals
        values = self._episode_head() + [
            sum(apples), min(apples), max(apples), gini(apples), min(rewards), max(rewards), gini(rewards),
            float(np.mean(final_well_being)), float(np.min(final_well_being)), float(np.max(final_well_being)), gini(final_well_being),
            e["well_being_sum"] / steps,
            float(np.mean(e["eaten_steps"])) if e["eaten_steps"] else None, e["in_play_sum"] / steps,
            sum(t["zaps_fired"] for t in totals), sum(t["zaps_landed"] for t in totals), sum(t["last_apples"] for t in totals),
            e["stock_sum"] / steps, e["min_stock"], len(self.state.apples), len(e["depleted"]), e["first_depletion_step"],
            len(self.emerged_norms) if self.track_norms else None, self.seed]
        return self._write_episode_row(values + self._action_shares((ch.ZAP_ACTION,)))
