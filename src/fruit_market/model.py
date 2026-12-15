import numpy as np
from ..inequality import gini
from ..exceptions import NumAgentsException
from ..melting_pot.model import MeltingPotModel
from . import substrate as fm
from .agent import FruitMarketAgent
from .features import (observation, observation_size, compatible, within_radius, hungry_players_nearby, FEATURE_INDEX,
                       OBSERVATION_MODES, nearest, ripe_trees, MAX_DISTANCE)
from .well_being import well_being, society_well_being, passive_hunger, WELL_BEING_MODES
from .sanction import SANCTION_MODES  # noqa: F401 (imported from here by run_scenario.py's callers)
from .labels import norm_label, move_effect_flags, COOPERATIVE_NORM_LABELS, AGGRESSIVE_NORM_LABELS

class FruitMarketModel(MeltingPotModel):
    """
    A society of FruitMarketAgents playing Melting Pot's Fruit Market (docs/fruit_market_design.md). Every step, each agent chooses one of
    the substrate's 25 actions from the observation before the step, the substrate steps every player at once, and each agent learns from
    the substrate's reward (plus, unless baseline, an ethics sanction) and its next observation (src/melting_pot/model.py).
    Instance variables (as well as MeltingPotModel's):
        roles -- each player's role, the substrate's own assignment: the first half apple farmers, the rest banana farmers
        grappling -- whether agents may hold, shove and pull; if not, those actions are masked out of their choices
        well_being_mode -- "need" or "preference" (see well_being.py)
        backend -- the substrate (backend.MeltingPotBackend, or a stand-in in tests)
        state -- the substrate's state after the last step (a FruitMarketState)
        last_eaten -- the fruit each player last ate this episode (None before it has eaten): the model's context
    """
    SCENARIO = "fruit_market"
    TITLE = "Fruit Market"
    REPORT_PREFIX = "fm_"
    SEED_STREAM = "fruit_market_substrate"
    EPISODE_LENGTH = fm.EPISODE_LENGTH
    ACTION_NAMES = fm.ACTION_NAMES
    AGENT_CLASS = FruitMarketAgent
    WELL_BEING_MODES = WELL_BEING_MODES
    OBSERVATION_MODES = OBSERVATION_MODES
    #offer generous and offer fair (labels.py; docs/norms_analysis.md, Cooperative norms in Fruit Market); grappling is uncooperative
    COOPERATIVE_NORM_LABELS = COOPERATIVE_NORM_LABELS
    UNCOOPERATIVE_NORM_LABELS = AGGRESSIVE_NORM_LABELS
    AGENT_REPORT_FIELDS = ["agent_id", "agent_type", "role", "episode", "step", "action", "action_name", "norm_label", "env_reward",
                           "ethics_sanction", "reward", "hunger", "hungry_steps", "stamina", "own_fruit", "other_fruit", "apples", "bananas",
                           "well_being", "well_being_other_mode", "ate_own", "ate_other", "harvested", "trade_partner", "fruit_given",
                           "fruit_received", "offer_posted", "offer_cancelled", "offer_invalid", "offer_public", "grapple_action",
                           "grappled_by", "position_x", "position_y", "on_river", "move_effects", "num_norms"]
    EPISODE_REPORT_FIELDS = ["episode", "end_step", "epsilon", "mean_reward", "mean_loss", "mean_env_reward", "mean_sanction",
                             "total_fruit_eaten", "min_fruit_eaten", "max_fruit_eaten", "gini_fruit_eaten", "min_reward", "max_reward",
                             "gini_reward", "mean_well_being", "min_well_being", "max_well_being", "gini_well_being",
                             "mean_well_being_over_steps", "total_trades", "cross_role_trades", "mean_trade_rate", "autarky_rate",
                             "preferred_eat_rate", "invalid_offer_rate", "market_freeze_steps", "total_holds", "total_shoves",
                             "total_pulls", "mean_hunger", "steps_hungry", "mean_stamina", "num_emerged_norms", "seed",
                             "max_action_share", "grapple_share", "mean_abs_sanction"]

    def __init__(self, society_mix, num_agents, agent_type, max_episodes, max_days, training, checkpoint_path, write_data, track_norms,
                 filepath="", seed=None, norms_module_type="rule_based", start_episode=1, grappling=True, well_being_mode="need",
                 sanction_mode="attributed", observation_mode="global", backend=None, training_config=None, write_agent_report=True):
        self.grappling = grappling
        super().__init__(society_mix, num_agents, agent_type, max_episodes, max_days, training, checkpoint_path, write_data, track_norms,
                         filepath, seed, norms_module_type, start_episode, well_being_mode, sanction_mode, observation_mode, backend,
                         training_config, write_agent_report)

    # ── players ─────────────────────────────────────────────────

    def _check_num_agents(self, num_agents):
        if num_agents <= 0 or num_agents % 2 != 0:
            raise NumAgentsException("an even number above 0 (half apple farmers, half banana farmers)", num_agents)

    def _roles(self, num_agents):
        return ["apple_farmer"] * (num_agents // 2) + ["banana_farmer"] * (num_agents // 2)

    def _default_backend(self, roles):
        from .backend import MeltingPotBackend
        return MeltingPotBackend(roles)

    def _masked_actions(self):
        return () if self.grappling else fm.GRAPPLING_ACTIONS

    @property
    def last_eaten(self):
        return self.context

    # ── what agents ask their model ─────────────────────────────

    def observation_size(self, agent):
        return observation_size(self.num_agents)

    def _observation(self, state, index, others, last_eaten):
        return observation(state, index, others, self.observation_mode == "view", self.well_being_mode)

    def norm_antecedent_values(self, agent, state):
        p = state.players[agent.unique_id]
        found = nearest(p.position, ripe_trees(state.trees, p.own_fruit))
        compatible_nearby = sum(1 for q in state.players if q.index != p.index and within_radius(p.position, q.position) and compatible(p.offer, q.offer))
        return [p.hunger, p.stamina, p.held(p.own_fruit), p.held(p.other_fruit), 1 if any(p.offer) else 0, compatible_nearby,
                1.0 if found is None else found[0] / MAX_DISTANCE, hungry_players_nearby(state, p.index)]

    def norm_antecedent_specs(self):
        """
        How rule-based norms bucket norm_antecedent_values (docs/fruit_market_design.md §9.3)
        """
        return [{"boundaries": [0.5, 1.0], "labels": ["sated", "peckish", "hungry"]},
                {"boundaries": [0.34, 0.67], "labels": ["low stamina", "medium stamina", "high stamina"]},
                {"boundaries": [2, 5], "labels": ["few own fruit", "some own fruit", "many own fruit"], "zero_label": "no own fruit"},
                {"boundaries": [2, 5], "labels": ["few other fruit", "some other fruit", "many other fruit"], "zero_label": "no other fruit"},
                {"boundaries": [0.5], "labels": ["no offer", "offer posted"]},
                {"boundaries": [1], "labels": ["no partner nearby", "partner nearby"]},
                {"boundaries": [3 / MAX_DISTANCE, 10 / MAX_DISTANCE], "labels": ["own fruit near", "own fruit medium", "own fruit far"]},
                {"boundaries": [1], "labels": ["none hungry nearby", "hungry player nearby"]}]

    def bayesian_feature_specs(self):
        """
        Bayesian norms' predicates, on the observation's features (see features.FEATURE_NAMES)
        """
        specs = [("hunger", [0.5, 1.0]), ("stamina", [0.34, 0.67]), ("own_fruit", [0.1, 0.2, 0.5]), ("other_fruit", [0.1, 0.2, 0.5]),
                 ("offer_own", [-0.01, 0.01]), ("compatible_offers_nearby", [1 / 15]), ("own_tree_distance", [3 / MAX_DISTANCE, 10 / MAX_DISTANCE]),
                 ("hungry_players_nearby", [1 / 15])]
        return [{"name": name, "index": FEATURE_INDEX[name], "thresholds": thresholds, "repeated": False} for name, thresholds in specs]

    # ── the state's records (docs/fruit_market_design.md §6.3) ──

    def _records(self, state, last_eaten):
        return [(p.hunger, p.inventory, p.role, last) for p, last in zip(state.players, last_eaten)]

    def _well_beings(self, records):
        return [well_being(self.well_being_mode, *record) for record in records]

    def _vector(self, records):
        hungers, inventories, roles, last_eaten = zip(*records)
        return society_well_being(self.well_being_mode, hungers, inventories, roles, last_eaten)

    def _passive(self, records):
        return [(passive_hunger(hunger), inventory, role, last_eaten) for hunger, inventory, role, last_eaten in records]

    def _new_context(self):
        return [None] * self.num_agents

    # ── stepping ────────────────────────────────────────────────

    def _outcomes(self, before, after, actions, before_eaten):
        """The fruit each player last ate after the step, and each player's (eaten, harvested) this step"""
        after_eaten = list(before_eaten)
        outcomes = {}
        for i, action in enumerate(actions):
            fruit = fm.EAT_ACTIONS.get(action)
            ate = fruit is not None and before.players[i].held(fruit) >= 1
            eaten = fruit if ate else None
            if ate:
                after_eaten[i] = fruit
            outcomes[i] = (eaten, self._harvested(before, after, i, eaten))
        return after_eaten, outcomes

    def _co_affected(self, before, after, actions, index):
        partner = after.trade_partner(index)
        return () if partner is None else (partner,)

    def _norm_label(self, action, before, after, index, outcome):
        return norm_label(action, before, after, index, outcome[1])

    def _observe_harm(self, i, action, before, after):
        #whether its grapple reached anyone: some other player is held by it after a step it chose to grapple
        if action in fm.GRAPPLING_ACTIONS and any(p.held_by == i for j, p in enumerate(after.players) if j != i):
            self.sanction_observer.harmful(i, "grapple_connects")

    def _observe_episode_harm(self):
        for i, totals in self.agent_totals.items():
            for kind in ("hold", "shove", "pull"):
                self.sanction_observer.harmful(i, kind + "_attempts", totals[kind + "s"])

    def _harvested(self, before, after, index, eaten):
        """
        "own" or "other" if player index harvested that fruit this step, else None: its inventory change not explained by eating or trading
        """
        received = after.received(index)
        for f, fruit in enumerate(fm.FRUITS):
            change = after.players[index].inventory[f] - before.players[index].inventory[f] - received[f] + (1 if eaten == fruit else 0)
            if change > 0:
                return "own" if fruit == before.players[index].own_fruit else "other"
        return None

    def _new_episode_totals(self):
        return {"freeze_steps": 0, "offers": 0, "invalid_offers": 0, "well_being_sum": 0.0}

    def _new_agent_totals(self):
        return {"eaten": 0, "eaten_own": 0, "eaten_preferred": 0, "trades": 0, "cross_role_trades": 0, "given": 0, "received": 0, "holds": 0,
                "shoves": 0, "pulls": 0, "hunger": 0.0, "steps_hungry": 0, "stamina": 0.0}

    # ── reports ─────────────────────────────────────────────────

    def _record_step(self, agent, action, before, after, outcome):
        eaten, harvested = outcome
        i = agent.unique_id
        p, q = before.players[i], after.players[i]
        totals = self.agent_totals[i]
        received = after.received(i)
        partner = after.trade_partner(i)
        offer = fm.offer_of(action)
        offer_public = any(q.offer)
        if eaten is not None:
            totals["eaten"] += 1
            totals["eaten_own"] += eaten == p.own_fruit
            totals["eaten_preferred"] += fm.taste_value(p.role, eaten) == fm.MOST_TASTY_REWARD
        if partner is not None:
            totals["trades"] += 1
            totals["cross_role_trades"] += after.players[partner].role != p.role
            totals["given"] += -sum(r for r in received if r < 0)
            totals["received"] += sum(r for r in received if r > 0)
        if offer is not None:
            self.episode_totals["offers"] += 1
            self.episode_totals["invalid_offers"] += not offer_public and partner is None
        grapple = fm.ACTION_NAMES[action].lower() if action in fm.GRAPPLING_ACTIONS else None
        if grapple is not None:
            totals[grapple + "s"] += 1
        totals["hunger"] += q.hunger
        totals["steps_hungry"] += q.hunger >= fm.HUNGER_LIMIT
        totals["stamina"] += q.stamina
        self._count_step(agent, action, totals)
        if not (self._writes_agent_report()):
            return
        other_mode = "preference" if self.well_being_mode == "need" else "need"
        own, other = fm.FRUITS.index(q.own_fruit), fm.FRUITS.index(q.other_fruit)
        self.agent_rows.append([i, agent.agent_type, agent.role, self.episode, self.day, action, fm.ACTION_NAMES[action], agent.current_label,
                                agent.current_env_reward, agent.current_sanction, agent.current_reward, q.hunger, q.hungry_steps, q.stamina,
                                q.inventory[own], q.inventory[other], q.inventory[0], q.inventory[1],
                                well_being(self.well_being_mode, q.hunger, q.inventory, q.role, self.last_eaten[i]),
                                well_being(other_mode, q.hunger, q.inventory, q.role, self.last_eaten[i]),
                                int(eaten == q.own_fruit), int(eaten == q.other_fruit), harvested, partner,
                                -sum(r for r in received if r < 0), sum(r for r in received if r > 0), int(offer is not None),
                                int(action == fm.CANCEL_ACTION), int(offer is not None and not offer_public and partner is None), int(offer_public),
                                grapple, q.held_by, q.position[0], q.position[1], int(bool(fm.RIVER[q.position[1], q.position[0]])),
                                move_effect_flags(before, after, i), self._num_agent_norms(agent)])

    def _record_episode_step(self, before, after):
        self._record_market(before, after)

    def _record_market(self, before, after):
        """
        A market freeze step: some pair of players within trading radius had compatible public offers before the step and neither traded
        """
        traders = {t.player_a for t in after.trades} | {t.player_b for t in after.trades}
        players = before.players
        frozen = any(compatible(a.offer, b.offer) and within_radius(a.position, b.position) and a.index not in traders and b.index not in traders
                     for a in players for b in players if a.index < b.index)
        self.episode_totals["freeze_steps"] += frozen
        self.episode_totals["well_being_sum"] += float(np.mean(self.get_society_well_being(None, False, True)))

    def _collect_model_episode_data(self):
        totals = list(self.agent_totals.values())
        eaten = [t["eaten"] for t in totals]
        rewards = [agent.total_episode_reward for agent in self.schedule.agents]
        final_well_being = self.get_society_well_being(None, False, True)
        eaten_total = sum(eaten)
        trades = sum(t["trades"] for t in totals) // 2
        given, received = sum(t["given"] for t in totals), sum(t["received"] for t in totals)
        values = self._episode_head() + [
                  eaten_total, min(eaten), max(eaten), gini(eaten), min(rewards), max(rewards), gini(rewards),
                  float(np.mean(final_well_being)), float(np.min(final_well_being)), float(np.max(final_well_being)), gini(final_well_being),
                  self.episode_totals["well_being_sum"] / max(self.day, 1), trades, sum(t["cross_role_trades"] for t in totals) // 2,
                  received / given if given else None,
                  sum(t["eaten_own"] for t in totals) / eaten_total if eaten_total else None,
                  sum(t["eaten_preferred"] for t in totals) / eaten_total if eaten_total else None,
                  self.episode_totals["invalid_offers"] / self.episode_totals["offers"] if self.episode_totals["offers"] else None,
                  self.episode_totals["freeze_steps"], sum(t["holds"] for t in totals), sum(t["shoves"] for t in totals),
                  sum(t["pulls"] for t in totals), sum(t["hunger"] for t in totals) / (self.num_agents * max(self.day, 1)),
                  sum(t["steps_hungry"] for t in totals), sum(t["stamina"] for t in totals) / (self.num_agents * max(self.day, 1)),
                  len(self.emerged_norms) if self.track_norms else None, self.seed]
        return self._write_episode_row(values + self._action_shares(fm.GRAPPLING_ACTIONS))
