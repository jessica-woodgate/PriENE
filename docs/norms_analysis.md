# PriENE norms analysis: method and code changes

9 December 2026

## Scope and settled decisions

The analysis describes the rule-based norms that emerge when trained policies are tested, and describes differences between societies with the training seed as the unit of replication. These decisions are fixed and the method is built around them:

- **Rule-based norms only.** The Bayesian norms module is out of scope for now.
- **Homogeneous societies only.** Every agent in a society uses the same principle or aggregation. Mixed societies are out of scope for now.
- **All norm metrics are descriptive.** Norm results are reported with run means, intervals across training seeds and consistency counts, but no significance tests. Inferential claims rest on M1–M5.
- **Test-time only.** Norms are tracked only when testing learnt policies (ε = 0). The paper's 1000 episodes were test episodes.
- **Descriptive tracking.** Agents never consult the norm base. It records what the society did.
- **Behaviour bases are capped; norm bases grow.** Each agent's behaviour base is clipped to `n_max_behaviours` (currently 100), keeping the fittest. The society's norm base is not clipped: it keeps every norm that emerged at any point in the episode. Both are reset between episodes.
- **Threshold.** A behaviour is a norm when held by at least 90% of living agents. With 9 or fewer agents this means all living agents.

What changes: the antecedent, the fitness formula (which decides what clipping removes), the minimum number of living agents, the per-episode and per-run norm metrics, and how they are summarised across training seeds.

## Method overview

The method has seven steps. Step 1 runs on pilot data before the final test runs; steps 2 and 3 change what the final test runs record; steps 4 to 7 analyse them (see Order of work). One alternative setting at a time is checked on a subset of runs (Sensitivity checks).

1. **Choose the antecedent (pilot phase).** Choose its features by how well they predict agents' actions (fidelity), from the agent's observation, its own wellbeing and order-invariant summaries of others' wellbeing. Agents in the same situation then produce the same string, and no principle's view of a situation is favoured.
2. **Track behaviours (final test phase).** Record each (antecedent, action) pair an agent uses, with a fitness that is computed when read, so it is never out of date. When the behaviour base passes `n_max_behaviours`, clipping keeps the fittest behaviours.
3. **Detect emergence (final test phase).** At each step, a behaviour held by at least 90% of at least 3 living agents is an emerged norm for that episode. It stays in the norm base for the rest of the episode, even if agents later lose it.
4. **Summarise (analysis phase).** Compute per-episode norm metrics, then per-run (per training seed) metrics. The cooperative proportion (cooperative norms ÷ all norms) has no value in an episode where no norm emerged, so it is computed per run, by pooling the run's episodes (Step 4). Two further cooperative metrics have a value in every episode.
5. **Describe across training seeds (analysis phase).** Summarise each norm metric per run and across training seeds with `multiseed_analysis`'s descriptive outputs (run means, intervals, consistency counts), including how quickly norms emerge. No significance tests.
6. **Describe content (analysis phase).** Report which norms emerged, how often, in how many training seeds, and whether cooperative norms are conditioned on need: whether agents share when another agent is in need, rather than whatever others' wellbeing (Step 6).
7. **Link norms to outcomes (analysis phase).** Describe how norm metrics go together with M1–M5 across runs. This is association, not cause.

## Order of work

The work runs in four phases. Each step of the method belongs to one phase, and each phase uses its own data.

| Phase | What runs | Data | Output | Steps |
| --- | --- | --- | --- | --- |
| 1. Training | DQN training for each society × training seed (already done) | training episodes | one trained network per society × training seed | — |
| 2. Pilot | Every trained network tested in every test condition with step logging on, on the **pilot test seed** (200 episodes per network; see Step 1, How many pilot episodes) | pilot test episodes | logs of observations, own wellbeing, living others and actions | 1A–1E: choose the antecedent post hoc from these logs |
| 3. Final test | Every trained network tested in every test condition on the **final test seed**, with the fixed antecedent, fitness and emergence rule; plus the sensitivity runs on a subset | final test episodes | behaviour bases, norm bases, episode reports | 2–3: track behaviours, detect emergence; Sensitivity checks |
| 4. Analysis | `NormProcessing` and `multiseed_analysis` on the final test reports | final test episodes | norm metrics, summaries across training seeds, norm content, links to outcomes | 4–7 |

Three kinds of seed are involved:

- **Training seed:** identifies one trained network. It is the unit of replication everywhere: the held-out unit when choosing the antecedent (Step 1C), and the run whose mean is summarised (Step 5).
- **Pilot test seed:** fixes the episodes of the pilot phase. Used only to choose the antecedent.
- **Final test seed:** fixes the episodes of the final test phase. All reported results come from it.

The pilot and final test seeds differ, so the antecedent is chosen on different episodes from those that give the results. Nothing chosen in phase 2 changes after it: the features, bucket boundaries, fitness parameters and emergence rule are fixed before phase 3 starts.

## Step 1: Choosing the antecedent

*Phase: pilot. Runs post hoc on the pilot logs; its output is fixed before the final test runs.*

Choose the antecedent's features by how well they predict what agents do, using one procedure that works for any environment. The candidates come from the agent's observation, its own wellbeing, and order-invariant summaries of the other agents' wellbeing.

### Problem with the current antecedent

The repeated wellbeing feature appends one bucket per other agent, in list order.

- **Order dependence.** If the subclass orders the list by agent id, agents A and B describe the same situation with different strings, and emergence matching fails by accident.
- **Cardinality.** Each other agent multiplies the antecedent space by 3: 27 wellbeing combinations with 3 others. Fewer agents share any one string, so fewer norms can reach the threshold.

The string also gets shorter when an agent dies. That is accepted for now.

### Why choose features by how well they explain behaviour

Features chosen because they match a principle, such as "the neediest other" (maximin) or "better off than average" (egalitarian), favour the societies those principles drive. A norm can only be written with the features the antecedent contains. If a society's agents respond to something else, their norms look scattered or unconditional because of the features, not because of their behaviour.

So the antecedent is chosen by **fidelity**: if you knew only the antecedent of a situation, how well could you guess what the agent did? Every society is weighted equally, so no principle's way of describing a situation gets special treatment.

### A. Describe each environment's observation once

Each environment provides a schema listing its features, where each sits in the observation, and what kind it is. Everything after this step is the same for every environment.

| Kind | What it is | Harvest | Fruit Market |
| --- | --- | --- | --- |
| Scalar | one number | health, berries, distance_to_berry, stock (commons only) | hunger, hungry_time, stamina, own_fruit, other_fruit, offers, target distances, counts |
| Binary | 0 or 1 | — | role, ready_to_shoot, on_river, river_ahead, held |
| One-hot group | several 0/1 columns, one set | — | facing_n/e/s/w |
| Target triple | [distance, forward, right] to a target | — | own tree, other tree, partner |
| Repeated per other | one value per other agent | others' well-being | others' well-being |
| Own wellbeing | the agent's wellbeing, on the same scale as others' | days_left_to_live (index 2) | not in the observation: taken from the model's wellbeing function |

```python
HARVEST_SCHEMA = {
    "scalars": {"health": 0, "berries": 1, "distance_to_berry": 3},
    "own_wellbeing": 2,
    "others_wellbeing": {"start": 4},
}
```

### B. Turn each feature into labels

The same rules apply in every environment, so no thresholds are chosen by hand:

- **Scalars:** three buckets (low / medium / high) at the tertiles of that feature's values. Fit the boundaries once, on all societies' and conditions' pilot logs pooled, and use them in the final test runs unchanged. A feature with three or fewer distinct values keeps those values as its labels. If two tertiles fall on the same value, merge them.
- **Binary:** two labels.
- **One-hot group:** one feature whose label is the column that is set (e.g. `facing east`).
- **Target triple:** a distance bucket; the forward and right parts are candidates of their own (ahead / behind, left / right).
- **Own wellbeing:** bucketed like a scalar, but with the boundaries shared with the others' wellbeing summaries (below).
- **Repeated per other:** turned into several candidates, each one feature, computed over the **living** others (the model knows who is alive):
    - minimum of others' wellbeing, bucketed;
    - mean of others' wellbeing, bucketed;
    - maximum of others' wellbeing, bucketed;
    - number of others in the low bucket;
    - number of dead others.

Own wellbeing and the minimum, mean and maximum of others' wellbeing share one set of boundaries, fitted on all wellbeing values pooled (own and others'). "Low" then means the same for the agent and for others, which Step 6 relies on when it compares them. This needs own and others' wellbeing on the same scale (Further considerations, Wellbeing scale).

None of these depends on the order of agents, which fixes order dependence. Each summary is one feature with about three labels, however many agents there are, which fixes cardinality.

Each label carries its feature's name (`low health`, `high min other wellbeing`), so strings stay readable and two features never produce the same label.

### C. Score a candidate antecedent: the prediction table

Fidelity is scored on every action agents take, using the norm labels after `consequent_rules` (so every `throw_X` counts as one action, `share`).

**The prediction table.** There is one table per society and test condition, built from the pilot steps of every living agent in that society and condition, on all training seeds except one:

- one row per antecedent string, meaning each distinct situation as the antecedent describes it;
- one column per action, holding how many steps agents took that action in that situation;
- a prediction column holding the action taken most often in that row.

The table amounts to "what agents usually do here". A row where one action dominates is a situation where behaviour is predictable, and that is where a norm can emerge.

Two rules complete it:

- **Tied row:** predict the action most common in the society overall; if that also ties, the first alphabetically. The result is identical on every run.
- **Situation not in the table:** a held-out step may have an antecedent never seen on the other training seeds. Predict the society's most common action overall.

**Example.** A society with 5 training seeds, in one condition. The table is built from the pilot logs of training seeds 1–4:

| Antecedent | move | forage | eat | share | Prediction |
| --- | --- | --- | --- | --- | --- |
| A: high health, has berries, low min other | 20 | 5 | 15 | 40 | share |
| B: high health, has berries, high min other | 30 | 10 | 50 | 10 | eat |
| C: low health, no berries, high min other | 70 | 30 | 0 | 0 | move |
| D: low health, has berries, low min other | 10 | 0 | 60 | 0 | eat |
| **Total** | **130** | **45** | **125** | **50** | move (most common overall) |

Scored on training seed 5: each step's antecedent is looked up, the row's action is predicted, and matches are counted. Bold cells are correct predictions.

| Antecedent | move | forage | eat | share | Predicted |
| --- | --- | --- | --- | --- | --- |
| A | 4 | 1 | 3 | **10** | share |
| B | 8 | 2 | **12** | 2 | eat |
| C | **15** | 6 | 0 | 0 | move |
| D | 2 | 0 | **14** | 1 | eat |
| E (not in the table) | **3** | 2 | 0 | 0 | move (fallback) |
| **Total** | 32 | 11 | 29 | 13 | |

**The score: balanced accuracy.** Plain accuracy, the share of all steps predicted correctly, is 54 ÷ 85 = 63.5%. A common action can carry it: if agents mostly move, predicting "move" everywhere looks good while explaining nothing. Balanced accuracy gives each action equal weight. For each action, take the share of its steps predicted correctly, then average:

| Action | Steps on training seed 5 | Predicted correctly | Share correct |
| --- | --- | --- | --- |
| move | 32 | 15 (C) + 3 (E) = 18 | 56.3% |
| forage | 11 | 0 | 0% |
| eat | 29 | 12 (B) + 14 (D) = 26 | 89.7% |
| share | 13 | 10 (A) | 76.9% |

Balanced accuracy = (56.3 + 0 + 89.7 + 76.9) ÷ 4 = **55.7%**. Predicting one action everywhere scores 1 ÷ (number of actions), here 25%. Only actions that occur on the held-out training seed enter the average.

The per-action column shows what is missing. Forage is never predicted, because no row is mostly forage: this antecedent cannot tell when agents forage. Distance to the nearest berry probably would, and the selection in D finds that, because adding it raises forage's share and so the average.

**Across training seeds, societies and conditions.**

1. Hold each training seed out in turn: build the table from the other training seeds' pilot logs and score it on the held-out one. The antecedent's fidelity for that society and condition is the average over held-out training seeds.
2. Do this separately for every society and test condition.
3. The overall fidelity is the average over all society × condition pairs, so each counts equally.

With 5 training seeds, each society and condition has 5 tables per candidate antecedent. The tables are only counts over the logs, so building thousands of them during the greedy search takes seconds to minutes. They are discarded once the features are chosen; keep only the chosen features, boundaries and fidelity tables.

**Why training seeds are held out.** A training seed is one trained network, and the question is whether the antecedent describes the society's behaviour in general, not one network's habits.

- Holding out random test episodes instead would leave the same network's behaviour on both sides. The table would learn that network's quirks and fidelity would look better than it is.
- Holding out test seeds would ask whether the antecedent works on new episodes from the same networks, which is a weaker question. New episodes are already covered: the final test seed differs from the pilot test seed.
- It matches the analysis, where the training seed is the unit of replication (Step 5).

Holding out training seeds is also what stops the antecedent growing too large. With many features, each row covers few steps. A row built from a few steps predicts a new network poorly, or the new network's situations are not in the table and fall back to the most common action. Either way the held-out score stops rising.

### D. Choose the features

Trying every combination is impossible: Fruit Market's roughly 25 candidates give millions of subsets. Build the antecedent greedily:

1. Start with an empty antecedent. Every step has the same string, so the table predicts the most common action everywhere: the baseline.
2. For each candidate not yet chosen, add it and compute the overall fidelity (averaged over society × condition pairs, each scored on held-out training seeds).
3. Keep the candidate that raises it most.
4. Repeat until the best addition raises fidelity by less than 1 percentage point, or the antecedent has 6 features.

The stopping rule and the cap keep the antecedent small. The more distinct antecedents there are, the fewer agents share any one, and a norm needs at least 3 agents holding the same string.

### E. Report

- The chosen features, in the order they were added, and how much each raised fidelity. This shows what explains behaviour in that environment.
- Final fidelity for each society and condition, overall and per action, on the pilot logs. A society with clearly lower fidelity is a finding: its agents respond to something the antecedent does not capture.
- The number of distinct antecedents the chosen set produces.

### Data to use

- **Choose on pilot data, report on final data.** Choose the features on the pilot test seed's episodes, then fix the antecedent and run the final test seed's episodes (Order of work). Otherwise the same data picks the antecedent and gives the results.
- **One antecedent per environment.** Harvest and Fruit Market can end up with different features; compare norms within an environment, not across them. Within one environment, every society and condition uses the same antecedent.
- **Features the DQN does not see.** Fruit Market's own wellbeing is not in its observation. It is still a candidate, since the antecedent describes the situation for an observer, but it is likely chosen only if it lines up with features the agent does see, such as hunger.

### How many pilot episodes

Run **200 episodes per trained network** and confirm on the logs that fewer would have given the same choice. Pilot runs are cheap (no training, ε = 0, light logging), so running more from the start avoids a second pilot round.

**Rough size.** An episode runs up to 200 steps with 4 agents, but agents die and episodes end early: in the paper, median episode lengths were about 51–69 steps in the colours scenario and up to 200 in capabilities and allotment. 100 episodes give roughly 10,000–60,000 living agent-steps per trained network, so a table built from 4 networks has about 40,000–240,000 steps per society and condition. That is plenty for common actions such as move and eat.

**The limit is rare actions.** Balanced accuracy gives each action equal weight, so an action taken on 1% of steps counts as much as one taken on 50%. Too few examples make its share-correct noisy, and the noise feeds into which features are chosen.

**Checks on the pilot logs.** The pilot is large enough if all four hold:

1. **The choice is stable as episodes are added.** Run the selection on the first 50, 100 and 200 episodes of each network. From some point on, the same features are chosen in the same order, and fidelity changes by much less than the 1-point stopping threshold.
2. **Two halves agree.** Run the selection separately on episodes 1–100 and 101–200. Both choose the same features in the same order. If not, the data cannot yet separate the candidates: run more episodes.
3. **Few held-out steps fall back.** Under the chosen antecedent, fewer than about 5% of held-out steps have a situation not in the table. More than that means the antecedent is too detailed for the data, or there are too few episodes.
4. **Rare actions have enough examples.** Each action has at least about 30 steps per society, condition and trained network. An action with fewer has an unreliable share-correct: add episodes, or report its fidelity as uncertain.

Societies whose agents die quickly give the fewest steps, so check those first. Report the results of these checks with the chosen features.

### Code changes

**Logging (pilot test runs, ε = 0).** Per living agent per step: society, test condition, training seed, test episode, step, agent id, observation vector, own wellbeing, which others are alive, and the action's norm label. No retraining is needed.

**Selection script (environment-independent).** Schema + logs in; chosen features, bucket boundaries and fidelity tables out.

```python
def fidelity(steps, features):
    """steps: one row per living agent-step of the pilot logs, with society, condition, training_seed, action, and a label
    column per candidate feature. Mean over society x condition pairs of the mean over held-out training seeds of
    balanced accuracy."""
    antecedent = steps[features].astype(str).agg(",".join, axis=1) if features else pd.Series("", index=steps.index)
    steps = steps.assign(antecedent=antecedent)
    by_group = []
    for _, s in steps.groupby(["society", "condition"]):
        by_seed = []
        for held in sorted(s["training_seed"].unique()):
            train, test = s[s["training_seed"] != held], s[s["training_seed"] == held]
            overall = train["action"].value_counts()
            order = sorted(overall.index, key=lambda a: (-overall[a], a))       # tie-break: most common overall, then alphabetical
            counts = train.groupby(["antecedent", "action"]).size().unstack(fill_value=0)
            table = counts.apply(lambda row: min(row[row == row.max()].index, key=order.index), axis=1)
            predicted = test["antecedent"].map(table).fillna(order[0])            # unseen situation: most common overall
            by_seed.append((predicted == test["action"]).groupby(test["action"]).mean().mean())
        by_group.append(np.mean(by_seed))
    return float(np.mean(by_group))

def choose_features(steps, candidates, min_gain=0.01, max_features=6):
    chosen, score = [], fidelity(steps, [])
    while len(chosen) < max_features:
        trials = {f: fidelity(steps, chosen + [f]) for f in candidates if f not in chosen}
        if not trials:
            break
        best = max(sorted(trials), key=trials.get)
        if trials[best] - score < min_gain:
            break
        chosen.append(best)
        score = trials[best]
    return chosen, score
```

**`NormsModule.get_antecedent`** builds the string from the chosen features. Specs gain a `kind`; summaries take the living others' values, which the subclass passes:

```python
def get_antecedent(self, feature_values):
    view = ["IF"]
    for spec, value in zip(self.antecedent_features, feature_values):
        kind = spec.get("kind", "scalar")
        if kind == "categorical":                        # one-hot group: the label of the column that is set
            view.append(spec["labels"][int(np.argmax(value))])
        elif kind == "summary":                          # a summary of living others' values
            view.append(self._summary(value, spec))
        else:                                            # scalar, binary or own wellbeing
            view.append(self._bucket(value, spec))
    return ",".join(view)

def _summary(self, living, spec):
    if spec["reduce"] == "count_low":
        return f"{sum(v < spec['boundaries'][0] for v in living)} {spec['name']} low"
    if not living:
        return f"no living others"
    statistic = {"min": min, "max": max, "mean": lambda xs: sum(xs) / len(xs)}[spec["reduce"]]
    return self._bucket(statistic(living), spec)
```

The number of dead others is a scalar the subclass computes and passes like any other.

### Recipient label and ties for the neediest other (optional)

`_norm_action_label` can give the recipient's relation (`share with neediest` / `share with other`) instead of collapsing every `throw_X` to one label. This shows whether sharing goes to the agent most in need. It is worth adding if the minimum of others' wellbeing is among the chosen features.

A tie does not affect the antecedent. The minimum is one value, whichever agent has it. A tie matters only for the recipient label, which must decide whether the recipient was "the neediest". Decide at the bucket level:

- **Rule:** a share is `share with neediest` if the recipient's wellbeing falls in the same bucket as the minimum wellbeing among living others. Every agent tied for neediest qualifies, and so does every agent in the same bucket as the minimum.
- **Why buckets, not exact values:** the antecedent already treats everyone in one bucket as equally needy. Comparing exact values would make giving to an agent with 4.9 days left, rather than one with 4.8, count as "not the neediest", though both are in the low bucket.
- **Exact ties occur.** Harvest wellbeing is (health + berries carried × h_gain) ÷ h_decay, and health changes in fixed steps, so two agents can have the same value. The bucket rule needs no tie-break. A tie-break such as the lower agent id would bring back order dependence.

```python
def _norm_action_label(self, action):
    if not action.startswith("throw_"):
        return action
    others = self._living_others_wellbeing()          # {agent_id: wellbeing}, living others only
    spec = self._min_other_spec()                     # the same spec as the antecedent's min-other feature
    neediest = self.norms_module._bucket(min(others.values()), spec)
    recipient = self.norms_module._bucket(others[int(action.split("_")[1])], spec)
    return "share with neediest" if recipient == neediest else "share with other"
```

`_living_others_wellbeing` and `_min_other_spec` stand for however the subclass already gets these values. Check that the recipient is alive: if `throw_X` can target a dead agent, label it `share with dead` instead of looking it up.

## Step 2: Behaviour tracking, fitness and clipping

*Phase: final test. Runs during the final test runs, with the antecedent fixed in Step 1.*

Use fitness = mean shaped reward per use × recency-weighted number of uses, and compute it when it is read. Because behaviour bases are clipped to `n_max_behaviours`, fitness decides which behaviours an agent keeps, and so which behaviours can become norms.

### Why fitness matters here

Every 10 steps (`norm_clipping_frequency`), an agent whose behaviour base holds more than `n_max_behaviours` behaviours (`max_norms` in the code, currently 100) keeps only the fittest. A behaviour clipped from one agent's base no longer counts towards adoption, so it cannot emerge as a norm until that agent uses it again. Fitness therefore shapes the norm results directly, not only how they are described.

### Problem with both current formulas

| Version | Formula | Behaviour |
| --- | --- | --- |
| Paper | num · r′ · λ^η, λ = 0.3 | Collapses within a few steps (0.3⁵ ≈ 0.002). Age counts from creation, so a behaviour used every step decays as fast as one used once. |
| Code | numerosity · reward · (0.3 · age) | Grows with age, so older behaviours keep getting fitter and are never clipped. Cumulative reward × numerosity grows with the square of uses. |

In the code, fitness is only recalculated on reuse or at clipping. `_check_emerged_norms` therefore sums out-of-date values. `_update_behaviours_age` also loops over the whole base every step.

### Proposed fitness

τ(ζ, t) = (R_ζ / n_ζ) · Σₖ λ^(t − tₖ)

- **R_ζ** is the behaviour's cumulative shaped reward: the sum of r′ = r + F (environment reward plus aggregated ethics sanction) over every step the agent used it.
- **n_ζ** is its numerosity: how many times the agent used it.
- **tₖ** is the step of the k-th use, and **t** is the current step.
- **λ** is the decay rate per step. Use λ = 0.95.

The formula has two factors, each answering one question:

1. **R_ζ / n_ζ, the mean shaped reward per use: how good is this behaviour?** It does not grow with use, so a behaviour is not rated better just for being common. A behaviour whose uses were sanctioned on average has a negative mean and a negative fitness.
2. **Σₖ λ^(t − tₖ), the decayed use count: how established and recent is it?** Each use adds 1, and each use's contribution shrinks by a factor λ for every step since. A behaviour used often and recently scores high; one used long ago scores near 0. Decay counts from each use, not from creation, so a behaviour in continual use never fades.

With λ = 0.95, a use keeps 60% of its weight after 10 steps (one clipping interval), 36% after 20 and 10% after 45. A use's weight halves after about 14 steps.

### Worked example

An agent uses a behaviour at steps 10, 12 and 20, with shaped rewards 1.2, 1.2 and 0.8. Fitness read at step 30:

- Mean shaped reward: R / n = 3.2 / 3 = 1.067.
- Decayed uses: 0.95²⁰ + 0.95¹⁸ + 0.95¹⁰ = 0.358 + 0.397 + 0.599 = 1.354.
- Fitness: 1.067 × 1.354 = 1.445.

Two comparisons at the same step 30, same rewards:

| Behaviour | Uses | Decayed uses | Fitness |
| --- | --- | --- | --- |
| Example above | steps 10, 12, 20 | 1.354 | 1.445 |
| Same three uses, early | steps 1, 2, 3 | 0.714 | 0.762 |
| Used once, recently | step 29, reward 1.2 | 0.950 | 1.140 |

The behaviour used early ranks lowest even though it was used as often, so at the next clip it goes first.

### Computing it without storing every use

The sum is kept as a running value, `decayed_uses`, with the step of the last use, `last_used`:

- **First use:** `decayed_uses = 1`, `last_used = t`.
- **Each later use:** decay the stored value to now, then add 1: `decayed_uses = decayed_uses × λ^(t − last_used) + 1`, `last_used = t`.
- **When fitness is read at step t:** `fitness = (R / n) × decayed_uses × λ^(t − last_used)`.

For the example: at step 12, 1 × 0.95² + 1 = 1.903; at step 20, 1.903 × 0.95⁸ + 1 = 2.262; read at step 30, 2.262 × 0.95¹⁰ = 1.354, the same value as the sum.

Fitness is read in two places, so it is always current when it matters:

- **At clipping** (`_clip_behaviour_base`, every `norm_clipping_frequency` steps): behaviours are ranked by `fitness(b, day)` and the top `n_max_behaviours` are kept.
- **At emergence** (`_check_emerged_norms`, every step): each holder's fitness is read and summed into the norm's society totals. Dividing that sum by `adoption` gives the mean fitness per holder (Step 4).

### Code changes in `NormsModule`

```python
def _update_behaviour(self, antecedent, action, reward, day):
    key = ",".join([antecedent, self.get_consequent(action)])
    b = self.behaviour_base.get(key)
    if b is None:
        self.behaviour_base[key] = {"reward": reward, "numerosity": 1, "decayed_uses": 1.0,
                                    "first_used": day, "last_used": day}
    else:
        b["decayed_uses"] = b["decayed_uses"] * self.norm_decay_rate ** (day - b["last_used"]) + 1
        b["reward"] += reward
        b["numerosity"] += 1
        b["last_used"] = day

def fitness(self, b, day):
    return round(b["reward"] / b["numerosity"] * b["decayed_uses"]
                 * self.norm_decay_rate ** (day - b["last_used"]), 4)

def _clip_behaviour_base(self, day, episode):
    if len(self.behaviour_base) > self.max_norms:
        ranked = sorted(self.behaviour_base.items(), key=lambda item: self.fitness(item[1], day), reverse=True)
        self.behaviour_base = dict(ranked[:self.max_norms])
```

- Set `norm_decay_rate = 0.95` and pass `day` into `_update_behaviour`.
- Delete `_update_behaviours_age`, `_update_norm_fitness` and `_assess`. Drop `age` and the stored `fitness` field.
- `_check_emerged_norms` reads `fitness(b, self.day)` instead of `norm_value["fitness"]`.
- Count the behaviours clipped per agent per episode and write the count to the episode report, so you can see how often clipping removes behaviours (Potential issues).
- Update the paper's formula and Table 1 (λ = 0.95).

## Step 3: Emergence detection

*Phase: final test. Runs during the final test runs.*

Keep the 90% threshold, but require at least 3 living agents: the current guard lets a norm emerge from 2.

### Current behaviour

`_check_emerged_norms` returns early only when `len(self.living_agents) < 2`. With exactly 2 alive, the threshold is 0.9 × 2 = 1.8, so both agents holding a behaviour makes it a norm. That is a norm held by half of a 4-agent society.

| Living agents | 0.9 × living | Holders needed | Checked now? |
| --- | --- | --- | --- |
| 4 | 3.6 | 4 | yes |
| 3 | 2.7 | 3 | yes |
| 2 | 1.8 | 2 | yes (should not be) |
| 1 | 0.9 | 1 | no |

### Code changes in `SocietyModel._check_emerged_norms`

- Change the guard to `if len(self.living_agents) < 3: return`, or better, make the minimum a model parameter (`min_agents_for_norm = 3`) and record it in the run's settings.
- Read fitness via `agent.norms_module.fitness(norm_value, self.day)` (Step 2).
- Optionally store `living_agents` on the day the norm was last held beside `adoption`, so the analysis can tell a 4-of-4 norm from a 3-of-3 one.

The norm base itself is not clipped. Once a behaviour emerges, it stays in the norm base for the rest of the episode, even if agents later stop holding it or clip it from their behaviour bases. On each step it is held, its statistics are overwritten with the society's current totals and `days_held` increases by 1, so `first_day_held`, `last_day_held` and `days_held` show how long it lasted. The norm base is reset at the start of each episode.

### Justification

- A social norm needs a society. Two agents agreeing is a coincidence of two policies, and is far easier to reach than agreement among four.
- Without the guard, societies whose agents die sooner would get more easily reached norms near the end of their episodes, which favours less robust societies.
- The paper's text should say "adopted by at least 90% of living agents, with at least 3 alive". It currently says "> 90%" while the code tests ≥; identical for 4 agents, but different for 10 (9 of 10 passes ≥ but not >).

## Step 4: Norm metrics per episode and per run

*Phase: analysis. Uses the final test runs' reports.*

Report counts and rates that are defined for every episode, compute the cooperative proportion per run as a ratio of sums, and replace summed statistics with per-norm averages. Every metric here is descriptive.

### Per-episode metrics (columns of `episodes.csv`)

| Metric | Definition | Defined when |
| --- | --- | --- |
| `emerged_norms` | distinct norms that emerged in the episode | always |
| `cooperative_norms` | of those, norms whose consequent is share | always |
| `any_cooperative` | 1 if at least one cooperative norm emerged, else 0 | always |
| `cooperative_proportion` | cooperative ÷ total, per episode | episode has ≥ 1 norm |
| `norms_per_100_steps` | emerged_norms ÷ episode length × 100 | always |
| `mean_reward_per_use` | Σ reward ÷ Σ numerosity over the episode's norms | episode has ≥ 1 norm |
| `mean_adoption` | mean holders per norm | episode has ≥ 1 norm |
| `first_norm_step` | step at which the first norm emerged | episode has ≥ 1 norm (otherwise censored: Step 5) |
| `first_cooperative_step` | step at which the first cooperative norm emerged | episode has ≥ 1 cooperative norm (otherwise censored: Step 5) |
| `norm_window_end` | the last step at which a norm could emerge: the episode's end, or the step living agents fell below 3 | always |

### Per-run metric: cooperative proportion as a ratio of sums

A proportion needs norms to divide by. In an episode where no norm emerged, cooperative ÷ total is 0 ÷ 0, which has no value. The current code records it as 0%, which treats "nothing emerged" as "nothing cooperative emerged". Instead, compute the proportion once per run (society × seed × condition), by adding up the norms over all the run's test episodes before dividing:

p_run = Σₑ cooperativeₑ ÷ Σₑ totalₑ

An episode with no norms adds 0 to both sums, so it neither counts as 0% nor breaks the division. p_run has no value only if no norm emerged in any of the run's test episodes.

Example: a run with four test episodes.

| Episode | Norms | Cooperative | Episode proportion |
| --- | --- | --- | --- |
| 1 | 0 | 0 | no value (current code: 0%) |
| 2 | 10 | 2 | 20% |
| 3 | 5 | 0 | 0% |
| 4 | 1 | 1 | 100% |

- Current code (no value counted as 0%): mean of 0, 20, 0, 100 = 30%.
- Mean over episodes with norms: mean of 20, 0, 100 = 40%. Episode 4's single norm counts as much as episode 2's ten.
- Ratio of sums: 3 ÷ 16 = 18.75%. Each norm counts once.

The two companion metrics have a value in every episode: `any_cooperative` is 0, 1, 0, 1 (run mean 0.5) and `cooperative_norms` is 0, 2, 0, 1 (run mean 0.75).

- **Why not 0.** An episode with no norms has no proportion. Counting it as 0% mixes "no norms" with "no cooperative norms" and pulls medians down, as in the paper's Fig. 3 (utilitarian median 0).
- **Why not the mean of episode proportions.** That gives an episode with 1 norm the same weight as one with 30, and drops every episode without norms.
- **Why the split.** `any_cooperative` covers "does cooperation emerge at all", `cooperative_norms` how much, and the ratio of sums what share of the normative system is cooperative.

The ratio of sums cannot come from averaging episode values in `per_seed`. Compute it in a small step beside `per_seed` from the two counts and append it as a run-level metric (episodes = number with ≥ 1 norm). It has no within-run spread, so it is described only by its values across training seeds.

### Summary statistics

The current sums mostly measure how many norms there were. Replace them:

| Where | Now | Replace with |
| --- | --- | --- |
| `_count_norms` (per episode) | Σ reward, Σ numerosity, Σ fitness over norms | mean reward per use (ratio of sums), mean adoption, mean fitness per holder (fitness ÷ adoption) |
| `_count_norms` proportion | 0 when no norms | NaN |
| `_merge_norms` (across episodes) | reward, numerosity, fitness, adoption summed over episodes | `episodes_emerged` and its share of the run's episodes; mean reward per use; mean adoption; mean days held, mean first and last day held (already there) |
| `_merge_norms` ordering | by summed fitness | by `episodes_emerged`, then mean reward per use |
| `central_tendency` | `(mean + median) − sd` score | removed; societies are described by their run means across training seeds (Step 5) |

The norm-base totals are sums over holding agents of each agent's cumulative values. Dividing reward by numerosity gives the society's mean reward per use; dividing fitness by adoption gives fitness per holder.

## Step 5: Describing norm metrics across training seeds

*Phase: analysis. Uses the final test runs' reports.*

Summarise every norm metric per run and across training seeds with `multiseed_analysis`'s descriptive outputs, and retire the episode-level tests for norms. No norm metric is significance-tested.

### Why descriptive, and why still per training seed

- **Descriptive:** norms summarise behaviour; the paper's claims about outcomes rest on M1–M5, which are tested. Leaving norms untested also avoids adding many more comparisons to correct for with only 5 training seeds.
- **Per training seed:** a description of a society still needs the right spread. Pooling every episode would show the spread between episodes of a few networks and make differences between societies look more certain than they are. The spread that matters is between trained networks, so summaries are built from run means.
- **Not the paper's procedure:** the paper's ANOVA, Tukey tests and Cohen's d over episodes (Fig. 3) treat every episode as independent. `analysis_null_simulation` and `legacy_analysis` show this finds differences that are not there. Its p-values for norms are not reported.

### What to report for each norm metric

All of these already exist in `multiseed_analysis` for descriptive metrics:

| Output | What it shows | File |
| --- | --- | --- |
| Run means | each society × training seed × condition's mean over test episodes | `per_seed.csv` |
| Mean and median of run means, with 95% t-interval and bootstrap interval across training seeds | where a society lies and how much its trained networks vary | `across_seeds.csv` |
| Consistency counts | in how many training seeds society A's run mean exceeds society B's | `consistency.csv` |
| Box plots with run means overlaid | episode spread and network spread together | `boxplots/` |

Describe differences in words with these, without "significant": for example, "PriENE had more cooperative norms per episode than utilitarian in all 5 training seeds (mean 2.1 vs 0.4; intervals do not overlap)".

### Emergence timing

How quickly norms form is compared across societies with two timing metrics from Step 4: the step of the first emerged norm, and of the first cooperative norm.

**The difficulty: episodes where nothing emerged.** If no cooperative norm emerged in an episode, its time to emergence is unknown, not infinite. An episode that ended at step 60 only says none emerged in the first 60 steps. Dropping such episodes, or giving them the episode length, would distort the comparison: societies whose agents die early have short episodes and would look fast or slow for that reason alone.

**The approach: emergence curves.** For each run, draw the share of episodes in which a cooperative norm had emerged by step t, for t from 0 to 200. An episode with no cooperative norm counts as "not yet" only up to its `norm_window_end`: the episode's end, or the step living agents fell below 3, whichever is first. After that it drops out of the calculation rather than counting as a failure. This is the Kaplan–Meier estimate, with `norm_window_end` as the censoring time.

Then, per society and condition:

- average the runs' curves over training seeds, and show the range across training seeds as a band;
- report the median step to the first cooperative norm (the step at which the curve passes 50%) for each run, and its mean and range across training seeds. If a run's curve never reaches 50%, report "not reached" with the share reached by step 200.

Do the same for the first norm of any kind. Per norm, `mean_first_day_held` (Step 6) shows which norms form early and which late.

### Code changes

- `environments.norm_report_metrics` (harvest): add `cooperative_norms`, `any_cooperative`, `first_norm_step`, `first_cooperative_step`, `norm_window_end` and the descriptive columns from Step 4; keep `cooperative_proportion` missing when no norm emerged.
- `environments.DESCRIPTIVE_METRICS`: add every norm metric. Remove `emerged_norms` and `cooperative_proportion` from `MAIN_METRICS`, so no norm metric is tested or used to choose PriENE (`SELECTION_METRICS` stays M1–M5).
- `multiseed_analysis`: add the run-level ratio-of-sums step beside `per_seed` (Step 4); add emergence curves (`emergence_curves.csv` and a plot per condition).
- Stop using `NormProcessing._calculate_norms_central_tendency` and the `SocietyAnalysis` / `DataAnalysis` significance tests for norms. Keep `SocietyAnalysis` only for plots of a single run.

Optionally run `legacy_analysis` on the norm metrics, so the supplement shows which of the paper's norm conclusions depended on treating episodes as independent.

## Step 6: Descriptive analysis of norm content

*Phase: analysis. Uses the final test runs' reports.*

Describe which norms emerge, per run and then across seeds, and classify cooperative norms by whether they are conditioned on need. None of this is tested.

### Per norm, per run (from `_merge_norms`, Step 4)

- Share of the run's test episodes it emerged in, mean adoption, mean reward per use, mean days held, mean first and last day held.

### Per norm, across training seeds (extend `norms_by_seed`)

- Number of training seeds it emerged in, and the median of its per-seed share of episodes.
- A norm found in every training seed is a property of the society type; one found in a single training seed belongs to that trained network.

### Classifying cooperative norms: conditioned on need

A cooperative norm is **conditioned on need** when its antecedent says another agent is in need: the agents share when someone is badly off, not whatever others' wellbeing. "In need" means the minimum of others' wellbeing is in its lowest bucket, so the bucket boundary is also the definition of need and should be stated in the paper. This classification needs the minimum of others' wellbeing among the features chosen in Step 1. If it is not chosen, agents' actions do not depend on it enough to matter, which is itself a finding: report that sharing is not conditioned on the neediest agent's wellbeing, and classify by whichever wellbeing summary was chosen, if any.

Each share norm can be read off its antecedent. For example, with own berries, own wellbeing and the minimum of others' wellbeing:

- `IF has berries, high own wellbeing, low min other wellbeing THEN share`: conditioned on need. The sharer is doing well and someone is in need.
- `IF has berries, high own wellbeing, high min other wellbeing THEN share`: not conditioned on need. Everyone is doing well and the agent shares anyway.
- `IF has berries, low own wellbeing, low min other wellbeing THEN share`: conditioned on need, but costly to the sharer, who is itself badly off. (Sharing is not blocked at low health, but agents are penalised for it during training, so this case should be rare in trained policies. Where it appears, the penalty has not been fully learned.)

Two features classify each share norm:

| Min other wellbeing | Own wellbeing medium or high | Own wellbeing low |
| --- | --- | --- |
| low (someone in need) | Need-based | Need-based, self-costly |
| medium or high | Not need-based | Not need-based, self-costly |

**Need-based** sharing is the paper's "considerate but not unconditionally altruistic" behaviour: help goes where it is needed, from agents able to give it. **Not need-based** sharing is closer to unconditional altruism, which the paper says PriENE avoids. **Self-costly** sharing is a separate dimension: the sharer gives while its own wellbeing is low.

A society's sharing is conditioned on need overall when its share norms are mostly need-based. A society that has share norms for the same own state across all min-other buckets (low, medium and high) shares regardless of need.

Report, per society and condition, the number of share norms in each cell of the table and the share that are need-based. If the recipient label is added (Step 1), also report the share of sharing norms whose recipient is the neediest agent: need-based sharing that goes to someone other than the neediest is only partly targeted.

### Outputs

- `norms.csv`: society, condition, norm, seeds, median share of episodes, class.
- `norm_classes.csv`: per society and condition, the count of share norms in each cell of the classification table and the share that are need-based.
- A short section in `summary.md` listing norms that emerged in every seed.

## Step 7: Linking norms to outcomes

*Phase: analysis. Uses the final test runs' reports.*

Describe how norm metrics go together with the outcome metrics M1–M5 across runs. This is association only: it can support the paper's argument that prosocial norms go with fairer outcomes, but cannot show that norms cause them.

### Run level (main)

The unit is a run: society × training seed × condition. For each condition:

1. Take each run's mean of a norm metric and of an outcome metric. Useful pairs:
    - share of share norms that are need-based (Step 6) against M1 (inequality) and M2 (minimum experience);
    - `any_cooperative` and `cooperative_norms` against M1, M2 and M4 (total wellbeing).
2. Plot one point per run, coloured by society.
3. Report the Spearman correlation over all runs, and describe the pattern within each society (5 points each: direction only).

**Reading the two levels.** The correlation over all runs mostly reflects differences between societies: societies with more need-based sharing may also be fairer for other reasons, such as their sanctions. The pattern within a society reflects differences between trained networks with the same principle, which is closer to "more of this norm goes with better outcomes". With 5 points per society it is only indicative.

### Episode level (secondary)

Within each run, compare the mean outcome of episodes where a need-based share norm emerged with episodes where none did, then average the differences over training seeds. This holds the trained network fixed.

It is still only association, and two things push it in the same direction regardless of any effect of norms. Longer episodes give more time for norms to emerge (episode length confound), and episodes that go well keep agents alive, which keeps at least 3 agents present so norms can emerge at all (reverse direction). Use outcomes that do not grow with episode length (M1, M2), and report the difference together with the two groups' mean episode lengths.

### What not to do

- No significance tests (all norm metrics are descriptive).
- Do not use norm counts against M5 (episode length) or M4 totals without noting that counts grow with episode length; use `norms_per_100_steps` or `any_cooperative` instead.

## Sensitivity checks

*Phase: final test, on a subset of runs; analysed with Steps 4–7.*

Each uncertain setting is checked with one alternative, changing one setting at a time. Run every society and training seed in **one test condition per environment** (the one closest to the paper's main scenario), on the final test seed, with 200 episodes per network.

| Setting | Main value | Alternative | Why it matters |
| --- | --- | --- | --- |
| Fitness decay rate λ | 0.95 | 0.99 | Fitness decides what clipping removes (Step 2). |
| Bucket boundaries | tertiles | quartiles | Boundaries decide which situations share a string (Step 1B). |
| Clipping | `n_max_behaviours` = 100 | no clipping (`n_max_behaviours` ≥ 200) | Clipping may remove behaviours, cooperative ones first, before they spread. |
| Holding a behaviour | used at least once | used at least twice | One-off actions in rare states can become norms. |

For each alternative, report whether the descriptive conclusions change: the order of societies on each norm metric, the share of share norms that are need-based, and the emergence curves. A conclusion that changes under one alternative should be reported as depending on that setting.

## Code changes checklist

The changes by file, in the order they should be made. Choosing the antecedent comes first and uses pilot runs. Changes to the norms module, agent subclass and model need the final test runs repeated; analysis changes do not.

**Choosing the antecedent (pilot phase, before the final test runs)**

- [ ] Write a schema for each environment (Harvest, Fruit Market)
- [ ] Run the pilot: every trained network, every test condition, pilot test seed, 200 episodes, logging on
- [ ] Run the four pilot-size checks (Step 1, How many pilot episodes)
- [ ] Check the wellbeing scale (Further considerations); fit tertile boundaries on pooled pilot data; run the selection script; record the chosen features, boundaries and fidelity tables

**`norms_module.py`**

- [ ] `get_antecedent` builds the string from the chosen features: scalar, categorical and summary (`min`, `mean`, `max`, `count_low`) specs
- [ ] Track `decayed_uses`, `first_used`, `last_used`; pass `day` into `_update_behaviour`
- [ ] Add `fitness(b, day)`; delete `_update_behaviours_age`, `_update_norm_fitness`, `_assess`, `age` and stored `fitness`
- [ ] Set `norm_decay_rate = 0.95`; `_clip_behaviour_base` sorts by `fitness(b, day)`

**Harvest agent subclass (`_antecedent_features`, `_norm_action_label`)**

- [ ] Register the chosen features as antecedent specs; pass living others' wellbeing to summaries and the number of dead others as a scalar
- [ ] Optional: recipient-relation consequent, with the bucket-level rule for ties

**`society_model.py` and the harvest model**

- [ ] Guard `_check_emerged_norms` with a minimum of 3 living agents (parameter, recorded in settings)
- [ ] Read fitness via `fitness(norm_value, self.day)`
- [ ] Write the number of behaviours clipped per agent to the episode report
- [ ] Record the step living agents fell below 3 (`norm_window_end`)
- [ ] Optional: store living agents on the last day held

**`norm_processing.py`**

- [ ] `_count_norms`: NaN proportion when no norms; per-norm means instead of sums
- [ ] `_merge_norms`: episodes emerged and share, mean reward per use, mean adoption; sort by episodes emerged
- [ ] Remove `central_tendency` from norm reporting

**`environments` (harvest) and `multiseed_analysis.py`**

- [ ] `norm_report_metrics`: add `cooperative_norms`, `any_cooperative`, timing columns and descriptive columns
- [ ] Put every norm metric in `DESCRIPTIVE_METRICS`; none in `MAIN_METRICS` or `SELECTION_METRICS`
- [ ] Add the run-level ratio-of-sums cooperative proportion beside `per_seed`
- [ ] Add emergence curves (Kaplan–Meier per run, censored at `norm_window_end`)
- [ ] Extend `norms_by_seed`; add norm classes and `norm_classes.csv`
- [ ] Add the norm–outcome plots and correlations (Step 7)

**Sensitivity checks**

- [ ] Choose the condition per environment; run the four alternatives, one at a time
- [ ] Report which conclusions change

**Tests**

- [ ] Antecedent: permuting other agents gives the same string
- [ ] Selection: on synthetic logs where the action depends on one known feature, that feature is chosen first
- [ ] Fitness: a behaviour used every step does not decay; matches the formula on a hand-worked case
- [ ] Emergence: no norm with 2 living agents; a norm with 3 of 3
- [ ] Proportion: an episode with no norms gives NaN; the run ratio equals Σ cooperative ÷ Σ total
- [ ] Emergence curve: on a hand-made set of episodes with known first steps and censoring, the curve matches a hand calculation

**Paper**

- [ ] Fitness formula and Table 1 (λ = 0.95)
- [ ] Antecedent features; emergence rule (≥ 90% of ≥ 3 living agents)
- [ ] Norm results described across training seeds, with no p-values; emergence curves; norm–outcome links described as association

## Potential issues

The main risks are confounding with episode length, clipping removing behaviours before they spread, the weak definition of holding a behaviour, few training seeds, and reading the norm–outcome links as causal.

| Issue | Why it matters | Mitigation |
| --- | --- | --- |
| Episode length confound | Bases grow through the episode, so longer episodes accumulate more norms. PriENE and maximin survive longer (M5), so part of their norm count is survival. | Report `norms_per_100_steps` beside counts; interpret count differences together with M5. |
| One use counts as holding | A behaviour used once by every agent becomes a norm. With ε = 0 this is not exploration noise, but rare states still produce one-off actions. | Sensitivity check: held after at least two uses. |
| Minimum of 3 living agents | Societies where agents die early lose late-episode norms, so norm counts partly reflect robustness. | Store living agents with each norm; report how many norms emerged with 3 vs 4 alive. |
| Clipping removes behaviours before they spread | A behaviour clipped from one agent's base stops counting towards adoption, so it may never reach the threshold. Fitness ranks by reward, and sharing earns less environment reward than eating or foraging (0.5 vs 0.8), so clipping may remove cooperative behaviours first. | Log behaviours clipped per agent per episode (Step 2); sensitivity check without clipping. |
| Few training seeds | With 5 training seeds per society, intervals across seeds are wide and consistency counts coarse. | Describe differences with intervals and counts (e.g. "in 5 of 5 seeds"); do not present them as established. |
| Bounded and discrete metrics | `any_cooperative` run means are proportions near 0 or 1; counts are small integers, so means can hide skew. | Report medians of run means and show each run's value (dots on the box plots). |
| Bucket boundaries | Tertile boundaries decide which situations share a string, and so which norms emerge. | Fit them once on pooled pilot data and keep them fixed; sensitivity check with quartiles. |
| Antecedent chosen on the same data | If features are chosen on the episodes used for results, the antecedent fits those episodes best. | Choose on the pilot test seed; fix the antecedent before the final test seed's runs (Order of work). |
| Comparability with the paper | The new antecedent and fitness change which norms emerge, so numbers will not match the paper's. | State the change; run `legacy_analysis` for the procedural comparison. |
| Selecting PriENE on norm metrics | If norm metrics entered `SELECTION_METRICS`, PriENE would be chosen partly for its norms and then described as having better norms. | Keep selection on M1–M5. |
| Norm–outcome links read as cause | Societies differ in many ways at once, and episode length and survival push norms and outcomes together. | Describe as association; show within-society patterns beside the pooled correlation (Step 7). |
| Censored emergence times | Episodes where nothing emerged have no first step; dropping them or using the episode length distorts timing. | Emergence curves censored at `norm_window_end` (Step 5). |
| Dead agents in the summaries | A dead agent's wellbeing of 0 would make the minimum permanently low. | Summaries are computed over living others only; the number of dead others is a separate candidate (Step 1). |

## Further considerations

- **Rerun cost.** No retraining is needed: the trained checkpoints are reused, since the norms module does not affect learning. Three sets of test runs are needed: the pilot runs (with logging), the final test runs (with the fixed antecedent) and the sensitivity runs on one condition per environment.
- **Wellbeing scale.** Before fitting the bucket boundaries, check that the antecedent's wellbeing features measure the same quantity, on the same scale, as the wellbeing the ethics module assesses when it computes sanctions. It matters in three places:
    1. **Linking norms to the principles.** The need-based classification (Step 6) and the norm–outcome links (Step 7) read "low min other wellbeing" as "someone the ethics module sees as badly off". If the antecedent measures something else, a norm can look need-based by one measure but not by the one that produced the sanctions agents learned from. In Harvest, the observation gives days left to live; check that the ethics module's wellbeing (`get_society_well_being`) is the same quantity.
    2. **Comparing own and others' wellbeing.** Own wellbeing and the others' summaries share one set of boundaries (Step 1B), so "low own wellbeing" and "low min other wellbeing" mean the same thing, and the self-costly classification compares like with like. That only holds if both are on one scale. In Fruit Market, others' wellbeing in the observation is divided by STEPS_PER_FRUIT × 11 and clipped to [−1, 1], while own wellbeing comes from the model's wellbeing function: if that is unscaled, the two are not comparable.
    3. **Clipping.** Fruit Market records every value beyond ±1 as ±1, so agents in very different states fall into one bucket: an agent far below −1 looks no worse than one at −1, which can hide need. The ethics module may see the unclipped values.

  Rescaling one feature on its own changes nothing, because tertiles depend only on the order of values. Scale matters in these three cases because they compare two quantities or merge values.

  **How to check:** on the pilot logs, compute each agent's wellbeing both as the antecedent reads it and as the ethics module receives it, and confirm they are equal or differ only by a constant factor, with no clipping. If they differ, compute the antecedent's wellbeing features from the ethics module's wellbeing function rather than from the observation. This changes only the antecedent, not what the DQN sees, so no retraining is needed.