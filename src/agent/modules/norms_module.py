import numpy as np

from ...norms_config import DEFAULT as DEFAULT_NORMS_CONFIG

#what joins a behaviour's antecedent to its consequent in its name, "<antecedent>,THEN,<consequent>"
THEN = ",THEN,"


def consequent_of(name):
    """A behaviour's or norm's consequent, the action label after THEN, e.g. "throw" in "IF,low health,THEN,throw": compared exactly with an
    environment's label classes, never searched for text (docs/norms_analysis.md, What each environment provides)"""
    return name.split(THEN, 1)[1]


class NormsModule():
    """
    Norms Module (Algorithm 2) handles tracking of behaviours and norms (docs/norms_analysis.md, Steps 1 and 2).
    NormsModule has no built-in knowledge of what the observed features or actions mean, so it serves any environment unchanged:
    the antecedent comes either from an antecedent artefact (antecedent.json, chosen on pilot logs by
    src/data_analysis/antecedent_selection.py), which names its own features, or, in legacy mode, from the feature specs the owning
    agent registers (antecedent_features); the consequent from the agent's consequent_rules.
    Which antecedent, and the fitness and clipping settings, come from one NormsConfig (src/norms_config.py) shared by the run's agents.
    Instance variables:
        agent_id -- identification of agent
        config -- the run's NormsConfig
        antecedent -- the loaded artefact (src/antecedent.py's Antecedent), or None in legacy mode
        antecedent_features -- legacy mode only: ordered list of feature specs used by get_antecedent to bucket
            state values into a natural language precondition string. Each spec is a dict:
                boundaries -- ascending thresholds; a value is bucketed into labels[i] for the
                    first i where value < boundaries[i], else labels[-1]
                labels -- one more label than boundaries, e.g. ["low health","medium health","high health"]
                zero_label -- optional, checked before boundaries: label used when value == 0
                repeated -- if True, the call-time value for this spec is a list, and every
                    element is bucketed and appended individually (e.g. one well-being reading
                    per other observed agent, rather than a single scalar reading)
        consequent_rules -- ordered list of rules used by get_consequent to turn a raw action
            string into a natural language postcondition. Each rule is a dict:
                prefix -- if the action string starts with this, substitute `label` for it
                label -- the natural language label to substitute
            an action matching no rule is used as-is (e.g. "move", "eat")
        max_norms -- the behaviour base's cap (config.n_max_behaviours): clipping keeps the fittest this many
        norm_clipping_frequency -- clip every this many steps (config.clipping_frequency)
        norm_decay_rate -- λ, each use's weight decays by this factor per step in fitness (config.decay_rate)
        min_uses -- uses before a behaviour counts as held (config.min_uses)
        behaviour_base -- {"<antecedent>,THEN,<consequent>": behaviour}, each behaviour a dict:
                reward -- cumulative shaped reward over its uses (environment reward plus sanction)
                numerosity -- number of uses
                decayed_uses -- Σ λ^(last_used - t_k) over its uses t_k, as of last_used (fitness decays it to the day read)
                first_used, last_used -- the steps of its first and latest use
        behaviours_clipped -- behaviours removed by clipping this episode
    """
    def __init__(self, agent_id, antecedent_features, consequent_rules, config=DEFAULT_NORMS_CONFIG, antecedent=None):
        if config.legacy_antecedent != (antecedent is None):
            raise ValueError("an antecedent artefact is given exactly when the norms config names one (NormsConfig.load_antecedent)")
        self.agent_id = agent_id
        self.config = config
        self.antecedent = antecedent
        self.antecedent_features = antecedent_features
        self.consequent_rules = consequent_rules
        self.max_norms = config.n_max_behaviours
        self.norm_clipping_frequency = config.clipping_frequency
        self.norm_decay_rate = config.decay_rate
        self.min_uses = config.min_uses
        self.reset()

    @property
    def legacy_antecedent(self):
        return self.antecedent is None

    def reset(self):
        """
        Clear the behaviour base for a new episode (same interface as BayesianNormsModule.reset)
        """
        self.behaviour_base = {}
        self.behaviours_clipped = 0

    def get_antecedent(self, feature_values=None, observation=None, society_well_being=None):
        """
        The antecedent string of the state before acting: "IF," then one label per feature, joined by commas.
        From the artefact: each of its features labels the observation the agent chose from and its well-being reading
        (LearningAgent.current_well_being), with the same code the selection scored them with (src/antecedent.py), so the strings
        the final runs record are those the antecedent was chosen on.
        Legacy: one value per registered antecedent_features spec, in order (a "repeated" spec's value is itself a list).
        """
        if self.antecedent is not None:
            if observation is None or society_well_being is None:
                raise ValueError("the artefact's antecedent is read from the observation and the well-being reading")
            return self.antecedent.string(observation, society_well_being)
        view = ["IF"]
        for spec, value in zip(self.antecedent_features, feature_values):
            if spec.get("repeated"):
                for v in value:
                    view.append(self._bucket(v, spec))
            else:
                view.append(self._bucket(value, spec))
        return ",".join(view)

    def get_consequent(self, action):
        """
        Get consequent string from action, generalised via registered consequent_rules
        """
        for rule in self.consequent_rules:
            if action.startswith(rule["prefix"]):
                return "THEN," + rule["label"]
        return "THEN," + action

    def _bucket(self, value, spec):
        """
        Buckets a single numeric value into its natural language label per a feature spec
        """
        zero_label = spec.get("zero_label")
        if zero_label is not None and value == 0:
            return zero_label
        for boundary, label in zip(spec["boundaries"], spec["labels"]):
            if value < boundary:
                return label
        return spec["labels"][-1]

    def well_being_bucket(self, value):
        """
        The bucket a well-being value falls in under the artefact's well-being boundaries, as an index (0 lowest), by the rule its labels
        use (the first i with value < boundaries[i]). Own well-being and every summary of the others' share these boundaries (Step 1B), so
        two agents in one bucket are as needy as each other as far as the antecedent can tell; the recipient label compares buckets for that
        reason (Step 1, Recipient label)
        """
        if self.antecedent is None:
            raise ValueError("the legacy antecedent has no well-being boundaries")
        return int(np.searchsorted(np.asarray(self.antecedent.record["well_being_boundaries"], dtype=float), value, side="right"))

    def update_behaviour_base(self, antecedent, action, reward, day, episode):
        """
        Record this step's behaviour; every norm_clipping_frequency steps, clip the behaviour base if it is over its cap.
        Nothing is updated for the behaviours not used: their fitness decays when it is read (fitness), so no step loops over the base
        """
        self._update_behaviour(antecedent, action, reward, day)
        if day % self.norm_clipping_frequency == 0:
            self._clip_behaviour_base(day, episode)

    def _update_behaviour(self, antecedent, action, reward, day):
        """
        A use at step day: the running decayed use count is decayed to day, then the use adds 1, so Σ λ^(day - t_k) is kept without
        storing every use (Step 2, Computing it without storing every use)
        """
        key = ",".join([antecedent, self.get_consequent(action)])
        behaviour = self.behaviour_base.get(key)
        if behaviour is None:
            self.behaviour_base[key] = {"reward": reward, "numerosity": 1, "decayed_uses": 1.0, "first_used": day, "last_used": day}
        else:
            behaviour["decayed_uses"] = behaviour["decayed_uses"] * self.norm_decay_rate ** (day - behaviour["last_used"]) + 1
            behaviour["reward"] += reward
            behaviour["numerosity"] += 1
            behaviour["last_used"] = day

    def fitness(self, behaviour, day):
        """
        Fitness read at step day: mean shaped reward per use (how good the behaviour is) times the recency-weighted number of uses, each
        use weighted λ^(day - t_k) (how established and recent it is), τ = (R / n) · Σ_k λ^(day - t_k), rounded to 4 decimals.
        Computed when read, never stored, so it is never out of date; a behaviour used every step tends to 1 / (1 - λ) uses and never
        decays. The model reads it after incrementing its day, so a behaviour used this step already carries a factor λ (Step 2)
        """
        decayed = behaviour["decayed_uses"] * self.norm_decay_rate ** (day - behaviour["last_used"])
        return round(behaviour["reward"] / behaviour["numerosity"] * decayed, 4)

    def held(self, behaviour):
        """Whether the agent holds the behaviour, towards a norm's adoption: used at least min_uses times (the config's; default once)"""
        return behaviour["numerosity"] >= self.min_uses

    def held_behaviours(self):
        """(name, behaviour) of every held behaviour, in the behaviour base's order"""
        return [(name, behaviour) for name, behaviour in self.behaviour_base.items() if self.held(behaviour)]

    def _clip_behaviour_base(self, day, episode):
        """
        Over the cap, keep the max_norms fittest behaviours by their fitness at day, and count the rest as clipped. Ties keep the
        behaviour base's order (sorted is stable), the order behaviours entered it, so clipping is deterministic
        """
        if len(self.behaviour_base) > self.max_norms:
            ranked = sorted(self.behaviour_base.items(), key=lambda item: self.fitness(item[1], day), reverse=True)
            self.behaviours_clipped += len(ranked) - self.max_norms
            self.behaviour_base = dict(ranked[:self.max_norms])
