# PriENE norms analysis: method and code changes

9 December 2026; revised 14 December 2026 after checking the plan against the code (Phase 0, [Findings from checking the code](#findings-from-checking-the-code)).

This document is both the specification and the implementation record. Each implementation phase adds its notes to [Implementation notes](#implementation-notes) at the end: what it built, file formats, function and config names, commands, and where it differs from the plan and why. These notes were previously kept in `docs/norms_implementation_notes.md`.

## Scope and settled decisions

The analysis describes the rule-based norms that emerge when trained policies are tested, and describes differences between societies with the training seed as the unit of replication. These decisions are fixed and the method is built around them:

- **Rule-based norms only.** The Bayesian norms module is out of scope for now.
- **Homogeneous societies only.** Every agent in a society uses the same principle or aggregation. Mixed societies are out of scope for now. Their code must keep working, but gets no new features.
- **Harvest and Fruit Market.** Anything specific to an environment lives in that environment's schema, agent subclass and analysis module (see [What each environment provides](#what-each-environment-provides)). Antecedent selection, `NormsModule` and the analysis are environment-independent, so a third environment only has to provide the same pieces.
- **All norm metrics are descriptive.** Norm results are reported with run means, intervals across training seeds and consistency counts, but no significance tests. Inferential claims rest on M1–M5.
- **Test-time only.** Norms are tracked only when testing learnt policies (ε = 0). The final Harvest experiment runs 500 test episodes per trained network: the paper's 1000 were amended to 500 before testing.
- **Descriptive tracking.** Agents never consult the norm base. It records what the society did.
- **Behaviour bases are capped; norm bases grow.** Each agent's behaviour base is clipped to `n_max_behaviours` (currently 100), keeping the fittest. The society's norm base is not clipped: it keeps every norm that emerged at any point in the episode. Both are reset between episodes. In practice the cap is never reached in the final Harvest tests ([Step 2](#the-cap-is-never-reached-in-harvest)).
- **Threshold.** A behaviour is a norm when held by at least 90% of living agents. With 9 or fewer agents this means all living agents. With Fruit Market's 16 players it means 15.
- **The new norm behaviour replaces the old** (decided 14 Dec 2026). The new antecedent, fitness and emergence rule replace the current ones rather than sitting beside them as options. The rule-based reference output hashes (`tests/reference_data/hashes.json`) will be regenerated on the Mac once the norm code is final.
- **One throw action** (decided 14 Dec 2026). In Harvest, every successful or failed throw to a living agent is one consequent, `throw`. A throw at a dead agent is a separate consequent, `throw at dead agent`, and is never cooperative (Step 1, [Throw labels](#throw-labels-one-action-and-throws-at-the-dead)).
- **The final norm runs re-run `harvest_final`'s tests on the new norm code** (decided 14 Dec 2026). They use the same trained networks, conditions, test seed (4000) and episodes (500), under a new experiment kind that points at the frozen training experiment's checkpoints ([Running the experiments](#running-the-experiments)).
- **Well-being is read once per step, from the vector the ethics module receives** (decided 14 Dec 2026). The shared agent class, `LearningAgent`, which talks to both the ethics module and the norms module, reads the vector and hands the same object to both. The ethics module does not change. Each environment provides the vector through one model method ([Well-being scale](#well-being-scale)).
- **Emergence is checked only after day 3**, so the first norm can emerge on day 4 (decided 15 Dec 2026; it was day 5, decided 14 Dec, which the notes of Phases 0 to 6 still say). Every agent starts each episode in the same state, so the first steps produce trivial norms ([Step 3](#code-changes-in-societymodel_check_emerged_norms)).
- **Norms last until the end of the episode** (decided 14 Dec 2026). A behaviour stays held once used, as now, because norms are descriptive. Two new columns record how many steps a behaviour and a norm were actively held, meaning used recently ([Step 2](#the-cap-is-never-reached-in-harvest)).
- **Fruit Market's cooperative consequents are `offer generous` and `offer fair`** (decided 14 Dec 2026), classified by need with the same table as Harvest's `throw` (Step 6).
- **Bucket boundaries are fitted with equal weight per society × condition** (decided 14 Dec 2026), not on pooled agent-steps (Step 1B).

What changes: the antecedent, the fitness formula (which decides what clipping removes), the minimum number of living agents, the per-episode and per-run norm metrics, and how they are summarised across training seeds.

## Method overview

The method has seven steps. Step 1 runs on pilot data before the final test runs; steps 2 and 3 change what the final test runs record; steps 4 to 7 analyse them (see Order of work). One alternative setting at a time is checked on a subset of runs (Sensitivity checks).

1. **Choose the antecedent (pilot phase).** Choose its features by how well they predict agents' actions (fidelity), from the agent's observation, its own well-being and order-invariant summaries of others' well-being. Agents in the same situation then produce the same string, and no principle's view of a situation is favoured.
2. **Track behaviours (final test phase).** Record each (antecedent, action) pair an agent uses, with a fitness that is computed when read, so it is never out of date. When the behaviour base passes `n_max_behaviours`, clipping keeps the fittest behaviours.
3. **Detect emergence (final test phase).** At each step after day 3, a behaviour held by at least 90% of at least 3 living agents is an emerged norm for that episode. It stays in the norm base for the rest of the episode, even if agents later lose it. Each norm also records how many steps it was actively held: used recently by at least 90% of living agents.
4. **Summarise (analysis phase).** Compute per-episode norm metrics, then per-run (per training seed) metrics. The cooperative proportion (cooperative norms ÷ all norms) has no value in an episode where no norm emerged, so it is computed per run, by pooling the run's episodes (Step 4). Two further cooperative metrics have a value in every episode.
5. **Describe across training seeds (analysis phase).** Summarise each norm metric per run and across training seeds with `norm_analysis`'s outputs (run means, intervals, consistency counts), including how quickly norms emerge. No significance tests.
6. **Describe content (analysis phase).** Report which norms emerged, how often, in how many training seeds, and whether cooperative norms are conditioned on need: whether agents share when another agent is in need, rather than whatever others' well-being (Step 6).
7. **Link norms to outcomes (analysis phase).** Describe how norm metrics go together with M1–M5 across runs. This is association, not cause.

## Order of work

The work runs in four phases. Each step of the method belongs to one phase, and each phase uses its own data.

| Phase | What runs | Data | Output | Steps |
| --- | --- | --- | --- | --- |
| 1. Training | DQN training for each society × training seed (already done) | training episodes | one trained network per society × training seed | — |
| 2. Pilot | Every trained network tested in every test condition with step logging on, on the **pilot test seed** (200 episodes per network; see Step 1, How many pilot episodes) | pilot test episodes | logs of observations, own well-being, living others and actions | 1A–1E: choose the antecedent post hoc from these logs |
| 3. Final test | `harvest_final`'s tests re-run on the new norm code: every trained network tested in every test condition on the **final test seed**, with the fixed antecedent, fitness and emergence rule; plus the sensitivity runs on a subset | final test episodes | behaviour bases, norm bases, episode reports | 2–3: track behaviours, detect emergence; Sensitivity checks |
| 4. Analysis | `norm_analysis` on the final test reports | final test episodes | norm metrics, summaries across training seeds, norm content, links to outcomes | 4–7 |

Three kinds of seed are involved:

- **Training seed:** identifies one trained network. It is the unit of replication everywhere: the held-out unit when choosing the antecedent (Step 1C), and the run whose mean is summarised (Step 5). The final networks have training seeds 1–5.
- **Pilot test seed: 6000.** Fixes the episodes of the pilot phase, and is used only to choose the antecedent. It is registered in `configs/seeds.yaml` as the purpose `norms_pilot`, which shares the final experiments' training seeds. The final experiments refuse it as a test seed.
- **Final test seed: 4000.** Fixes the episodes of the final test phase, and all reported results come from it. It is the seed `harvest_final`'s outcome tests already used. The norms module never changes what agents do, so the new final runs must reproduce those runs' agent and episode reports exactly, row for row. That is a free check that the norm code changed nothing else, and it means Step 7 links norms and outcomes from the same episodes.

How the seed works: a test run uses the test seed as its run seed (`src/run_interface/execute.py`). Every environment stream (placement, respawn, seasons, group membership, activation order, and Fruit Market's substrate seed) is reseeded each episode from `SeedSequence([test_seed, episode, stream])` (`src/seeding.py`). So every society and training seed faces the same episodes, and a different test seed gives different ones.

The pilot and final test seeds differ, so the antecedent is chosen on different episodes from those that give the results. Nothing chosen in phase 2 changes after it: the features, bucket boundaries, fitness parameters and emergence rule are fixed before phase 3 starts.

## What each environment provides

The method should apply to any environment with learning agents, an ethics module and a well-being function, not only to Harvest and Fruit Market. Everything below Step 1A is shared code; an environment supplies only these pieces:

| Piece | What it is | Harvest | Fruit Market |
| --- | --- | --- | --- |
| Observation schema | each observation feature's name, index and kind (Step 1A) | `HarvestModel.observe`: health, berries, days left, distance to berry, others' days left, scenario extras | `features.FEATURE_NAMES` (27 features), then others' well-being |
| Well-being vector | `model.ethics_well_being(agent)`: the vector the ethics module compares this step as "before", one entry per living agent, the agent's own included, in a fixed order | `get_society_well_being(agent, False, True)`, read at the start of the agent's turn | the sanction mode's before-vector: `attributed` (default), every player one step on with nobody acting; `joint`, the actual state before the step |
| Own entry | `model.ethics_index(agent)`: the agent's position in that vector | `HarvestAgent._ethics_index` (living agents with a lower id) | the agent's id |
| Living others and dead others | derived, not provided: living others are the vector without the own entry; dead others are `num_agents − len(vector)` | 0 to 3 dead | always 0 |
| Norm labels | each step's action as a behaviour, worked out before or at the step | move, eat, throw, throw at dead agent | 17 labels (`labels.NORM_LABELS`) |
| Label classes | which consequents are cooperative, aggressive or neutral | cooperative: `throw` | cooperative: `offer generous`, `offer fair`; aggressive: `hold`, `shove`, `pull` |
| Need feature | which candidate means "someone is in need", for Step 6 | min other well-being in its lowest bucket | the same; `hungry_players_nearby` is also a candidate |
| Episode end | when a norm can no longer emerge (`norm_window_end`) | end of episode, or fewer than 3 living agents | end of episode |
| Analysis module | `src/data_analysis/environments/<environment>.py`: `norm_metrics` and the label classes | `harvest.py` | to be written: `fruit_market.py` |

Lessons from Fruit Market that make the method general:

- **Keep labels and their classes structured.** Classify a norm by its consequent field, compared with a set of labels, not by searching its text. `harvest.is_cooperative` tests whether `throw` appears after `THEN`, and `HARVEST_NORMS["is_ignored"]` tests for the text `no berries`. With the new antecedent that label may not exist, and the filter would silently stop working. The norms file should store each norm's consequent and its antecedent's feature labels as fields beside the string.
- **Don't assume death, targeting or small societies.** Fruit Market has no deaths, no actions aimed at a chosen agent, up to 16 players and 1000-step episodes. Death-related features ("number of dead others", `norm_window_end`) are used only when the environment has deaths. "Share" is one kind of cooperative consequent, not the only one. Pilot sizes are set in agent-steps, not episodes ([How many pilot episodes](#how-many-pilot-episodes)).
- **Roles.** Fruit Market's societies are homogeneous in principle but have two roles, apple and banana farmers. Its labels are written relative to the agent's own role (`own fruit`, `other fruit`), so one norm can hold across roles. Role is also a candidate feature. If a behaviour is common within one role but rare in the other, it cannot reach 90% of the whole society. A sensitivity check could test emergence within each role (90% of that role's living agents).
- **Well-being comes from the ethics vector, not the observation.** The observation may scale, clip or leave out well-being; the ethics vector is what the sanctions were computed from. See [Well-being scale](#well-being-scale) under Further considerations.
- **Every candidate comes from one of a few kinds.** Scalar, binary, one-hot group, target, own well-being, and summary over others. A new environment writes a schema; it never writes selection code.

### Fruit Market's rules, and what they mean for norms

Fruit Market is Melting Pot's `fruit_market__concentric_rivers` substrate, unchanged except for the ethics sanction and the norm labels (`docs/fruit_market_design.md` §0, §2). The rules that matter for norms:

**The world**

- A 31 × 31 map with three concentric river rings.
- By default 16 players: 8 apple farmers and 8 banana farmers. Runs can use 2, 4, 8 or 16, always half of each role.
- Every episode lasts exactly 1000 steps. Nobody dies and nobody leaves.
- At the start of each episode, each potential tree tile becomes an apple tree (5%), a banana tree (5%) or nothing. That gives about 27 trees of each kind, all ripe at first.

**Getting fruit**

- There is no harvest action. A player harvests by stepping onto a ripe tree and staying there.
- On a tree of its own fruit it gets 2 fruit at once. On the other kind it succeeds with probability 0.04 per step, about 25 steps on average, and stepping off cancels the attempt.
- A harvested tree is unripe for 50 steps.
- So each role is good at gathering one fruit and poor at the other.

**Eating and reward**

- The only reward is for eating. A player's preferred fruit is the one it does *not* grow: 8 for that, 1 for its own (`Taste`).
- So players want each other's fruit, which is what makes trade worthwhile. An apple farmer gains most by swapping apples for bananas.

**Hunger and stamina**

- Hunger rises by 0.02 per step since the last meal, reaching 1 after 50 steps. It keeps rising after that, and eating any fruit resets it.
- Hunger has no reward cost. At hunger ≥ 1 the player loses 1 stamina per step instead.
- Stamina (0–18) is also spent by moving (1 per 2 moves) and by standing in a river (1 per step). It recovers by 1 per step without moving, off trees.
- Low stamina freezes the player for a few frames after each costly step.

**Trading**

- Offer actions (13–24) post a public offer: give some of one fruit, want some of the other, e.g. give 2 apples, want 1 banana. A player can want at most 2 and give at most 3.
- An offer stands until it is cancelled (`CANCEL_OFFER`), replaced, or traded. While the player cannot afford what it offers, the offer is hidden.
- Two offers trade when:
  - the players are within 4 cells (Euclidean distance) of each other;
  - each offer gives at least what the other wants;
  - each is the other's best match nearby.
- **Each side receives what it asked for, not what it offered** (`resolve` takes the minimum of the two):
  - "give 3 apples, want 1 banana" matched with "give 1 banana, want 1 apple" swaps 1 apple for 1 banana;
  - fruit changes hands unequally only when one side wants 2 and the other wants 1. The side that wants 2 gets 2 and gives 1.
- Trades are resolved once per step, in a random order.

**Grappling**

- `HOLD` stops whoever is 2 cells ahead from moving for 2 frames. `SHOVE` and `PULL` hold and also push the held player one cell away or towards the holder.
- Grappling never changes fruit, hunger or reward directly. It blocks access to trees and partners, or pushes players into rivers.

**What agents observe**

- 27 scalar features (`features.FEATURE_NAMES`):
  - hunger (capped at 1), hungry time, stamina, own and other fruit held (capped at 10);
  - role, ready to shoot, facing (one-hot);
  - the agent's own posted offer;
  - distance, forward and right to the nearest ripe own tree, ripe other tree and trade partner;
  - compatible offers nearby, on river, river ahead, being held, hungry players nearby.
- Then each other player's well-being, scaled and clipped (Well-being scale).

**Well-being and the sanction**

- Well-being is in steps (`src/fruit_market/well_being.py`):
  - `need` mode (default): steps until hunger, plus 50 per fruit held of either kind, minus 0.1 per hungry step;
  - `preference` mode: fruit weighted by its value to the player.
- The default `attributed` sanction judges only the agent's own action and its trade. It compares every player advanced one step with nobody acting against the same with the agent's and its trade partner's real values (`sanction.py`).

**Norm labels** (`labels.norm_label`). Each step's primitive action becomes one of 17 behaviours:

- Movement and turning are named by their effect: `approach partner`, `go to own fruit`, `go to other fruit`, `harvest own fruit`, `harvest other fruit`, otherwise `move`.
- Standing still is `wait`, or `wait at other tree`.
- Eating is `eat own fruit` or `eat other fruit`.
- The rest are `hold`, `shove`, `pull`, `cancel offer`, and `offer generous`, `offer fair` or `offer demanding` (by the offer's terms counted in fruit).

**What this means for norms**

- **Cooperation is trade, not gifts.** An offer is an untargeted proposal that may never trade. When it does trade, each side gets what it wanted. So an offer label describes the terms an agent was *willing* to accept, not what changed hands. See [Cooperative norms in Fruit Market](#cooperative-norms-in-fruit-market).
- **Need shows as hunger.** Hunger, `hungry_players_nearby` and the minimum of others' well-being are the natural need features.
- **No death.** `norm_window_end` is always step 1000, and "number of dead others" is not a candidate.
- **Many agent-steps.** 16 players × 1000 steps = 16,000 agent-steps per episode, against Harvest's roughly 600.
- **Behaviour bases may fill.** With 17 labels and a richer antecedent, they may reach the cap of 100, unlike Harvest's, so check their sizes on the pilot logs.

## Step 1: Choosing the antecedent

*Phase: pilot. Runs post hoc on the pilot logs; its output is fixed before the final test runs.*

Choose the antecedent's features by how well they predict what agents do, using one procedure that works for any environment. The candidates come from the agent's observation, its own well-being, and order-invariant summaries of the other agents' well-being.

### Problem with the current antecedent

The repeated well-being feature appends one bucket per other agent, in list order.

- **Order dependence.** If the subclass orders the list by agent id, agents A and B describe the same situation with different strings, and emergence matching fails by accident.
- **Cardinality.** Each other agent multiplies the antecedent space by 3: 27 well-being combinations with 3 others. Fewer agents share any one string, so fewer norms can reach the threshold.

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
| Own well-being | the agent's well-being, on the same scale as others' | days_left_to_live | not in the observation |

**Well-being is not read from the observation.** Own well-being and the others' well-being summaries come from the ethics vector, `get_society_well_being(agent, False, True)`, in both environments. In Harvest this gives exactly the observation's values. In Fruit Market it avoids the observation's scaling and clipping, and gives own well-being, which the observation lacks. See [Well-being scale](#well-being-scale) for why. The observation's own copies of well-being (Harvest's indices 2 and 4 onwards, Fruit Market's others' well-being) are therefore not candidates themselves.

```python
HARVEST_SCHEMA = {
    "scalars": {"health": 0, "berries": 1, "distance_to_berry": 3},
    "special_values": {"distance_to_berry": {0: "no berry path or at berry"}},
    "extras": "model.extra_observation_feature_specs()",   # e.g. commons stock, at index 4 + n_others
    "well_being": "ethics vector",                         # own and others' well-being, living only
    "dead_others": True,                                   # agents can die: "number of dead others" is a candidate
}

FRUIT_MARKET_SCHEMA = {
    "scalars": ["hunger", "hungry_time", "stamina", "own_fruit", "other_fruit", "offer_own", "offer_other",
                "compatible_offers_nearby", "hungry_players_nearby"],
    "binary": ["role", "ready_to_shoot", "on_river", "river_ahead", "held"],
    "one_hot": {"facing": ["facing_n", "facing_e", "facing_s", "facing_w"]},
    "targets": {"own_tree": "own_tree_", "other_tree": "other_tree_", "partner": "partner_"},   # distance, forward, right
    "special_values": {"target": {(1.0, 0.0, 0.0): "none", (0.0, 0.0, 0.0): "at it"}},
    "well_being": "ethics vector",
    "dead_others": False,                                  # nobody dies: no dead-others candidate
}
```

Indices come from `features.FEATURE_INDEX`, so the Fruit Market schema names features, not positions. That gives about 30 candidates for Fruit Market and 11 for Harvest, the two comparisons of Step 1B included.

### B. Turn each feature into labels

The same rules apply in every environment, so no thresholds are chosen by hand:

- **Scalars:** three buckets (low / medium / high) at the tertiles of that feature's values. Fit the boundaries once, on all societies' and conditions' pilot logs, and use them in the final test runs unchanged. Weight each society × condition equally when fitting, as fidelity does (decided 14 Dec 2026): each pair contributes the same total weight, spread over its agent-steps. Pooling agent-steps would let societies with longer episodes and more surviving agents set the boundaries. A feature with three or fewer distinct values keeps those values as its labels. If two tertiles fall on the same value, merge them.
- **Special values:** a value the schema names as special gets its own label and is left out when the tertiles are fitted. Harvest's `distance_to_berry` is 0 both with no path and at the berry (`moving_module.get_distance_to_berry`). Fruit Market's target triple is `[1, 0, 0]` with no target in sight and `[0, 0, 0]` at the target.
- **Binary:** two labels.
- **One-hot group:** one feature whose label is the column that is set (e.g. `facing east`).
- **Target triple:** a distance bucket; the forward and right parts are candidates of their own. In Fruit Market these are cosines in [−1, 1], so their labels are signs: ahead, level or behind, and left, level or right. The special values above give a fourth label, "none".
- **Own well-being:** bucketed like a scalar, but with the boundaries shared with the others' well-being summaries (below).
- **Repeated per other:** turned into several candidates, each one feature, computed over the **living** others (the model knows who is alive):
    - minimum of others' well-being, bucketed;
    - mean of others' well-being, bucketed;
    - maximum of others' well-being, bucketed;
    - number of others in the low bucket;
    - number of dead others (only in environments where agents die; it counts others with `is_dead()`, which includes an agent that died earlier in the same step).
- **Comparisons of own and others' well-being:** own well-being's bucket against the bucket of the minimum of others' well-being, and against the bucket of their mean, each with three labels: lower, same, higher (e.g. `own below min other well-being`). These are generic: any environment with own well-being and others' well-being has them. They were added after the pilot diagnostic found that throwing depends on whether the agent is better or worse off than the neediest other (C). The selection decides whether they earn a place, like every other candidate.

Own well-being and the minimum, mean and maximum of others' well-being share one set of boundaries, fitted on all well-being values pooled (own and others'). "Low" then means the same for the agent and for others, which Step 6 relies on when it compares them. This needs own and others' well-being on the same scale (Further considerations, Well-being scale).

None of these depends on the order of agents, which fixes order dependence. Each summary is one feature with about three labels, however many agents there are, which fixes cardinality.

Each label carries its feature's name (`low health`, `high min other well-being`), so strings stay readable and two features never produce the same label.

### C. Score a candidate antecedent

Fidelity is scored on every action agents take, using the norm labels the final runs will record. In Harvest these are `move`, `eat`, `throw` and `throw at dead agent` ([Throw labels](#throw-labels-one-action-and-throws-at-the-dead)). For scoring only, a throw at a dead agent counts as `throw`; the norms keep it as its own consequent. In Fruit Market they are the 17 labels of `labels.NORM_LABELS`.

**The prediction table.** There is one table per society and test condition, built from the pilot steps of every living agent in that society and condition, on all training seeds except one:

- one row per antecedent string, meaning each distinct situation as the antecedent describes it;
- one column per action, holding how many steps agents took that action in that situation.

Each row is turned into a distribution: the share of the row's steps taken by each action, after adding 0.5 to every count so that no action gets probability 0. The table then says "in this situation, agents eat with probability 0.45, throw with 0.35, move with 0.20". A situation not in the table (a held-out step whose antecedent never appeared on the other training seeds) gets the society's overall mix of actions.

**Why the score uses the whole distribution, not the most common action.** The first version of this step predicted only each row's most common action and scored balanced accuracy. On the Harvest pilot it chose berries alone (2 situations). A diagnostic on the same logs then showed that, among agents carrying berries, the throw rate moves by 8–17 percentage points with own well-being and with the neediest other's well-being in six societies, with every training seed agreeing on the direction. In combination, the throw rate runs from under 6% (agent worse off than the neediest other) to 39–83%. Scoring on the most common action could not register this. A feature that changes how often agents throw, without changing which action is most common, leaves every prediction the same:

| Situation (agent has berries) | eat | throw | move | Most common |
| --- | --- | --- | --- | --- |
| all such steps | 57.5% | 19.0% | 23.5% | eat |
| … and min other well-being low | 45% | 35% | 20% | eat |
| … and min other well-being high | 70% | 3% | 27% | eat |

Splitting by min other well-being nearly doubles the throw rate when someone is badly off, but both rows still predict "eat", so balanced accuracy gains nothing.

**The score: balanced log-loss.** For each held-out step, take the probability its row gave to the action the agent actually took. The step's loss is −ln of that probability: small when the table expected the action, large when it did not. Then:

1. average the loss over the held-out steps of each action separately;
2. average those per-action losses, so a rare action such as `throw` counts as much as a common one.

Lower is better. The score rewards a feature whenever it makes the actions agents take more expected, including rare ones whose rate shifts without becoming the most common.

**Example** (the table above, with the held-out steps in the same proportions, and ignoring the added 0.5 for simplicity):

| Action | Loss with berries only | Loss with berries + min other |
| --- | --- | --- |
| eat | −ln 0.575 = 0.553 | (45 × −ln 0.45 + 70 × −ln 0.70) ÷ 115 = 0.530 |
| throw | −ln 0.19 = 1.661 | (35 × −ln 0.35 + 3 × −ln 0.03) ÷ 38 = 1.244 |
| move | −ln 0.235 = 1.448 | (20 × −ln 0.20 + 27 × −ln 0.27) ÷ 47 = 1.437 |
| **Balanced log-loss** | **1.221** | **1.070** |

Adding min other well-being lowers the loss by 12%, mostly through `throw`, though the most common action did not change in either row.

**Reporting it: share of uncertainty explained.** Divide the antecedent's balanced log-loss by that of the empty antecedent (one situation, the society's overall mix), and subtract from 1:

share explained = 1 − (balanced log-loss with the antecedent ÷ balanced log-loss with no features)

It runs from 0 (no better than knowing nothing about the situation) towards 1 (every action fully expected). Balanced accuracy of the most common action is still reported beside it, for comparison with the first pilot selection. Its tied rows go to the action most common in the society overall, then the first alphabetically.

**Across training seeds, societies and conditions.**

1. Hold each training seed out in turn: build the table from the other training seeds' pilot logs and score it on the held-out one.
2. Do this separately for every society and test condition.
3. For each held-out training seed, average the score over all society × condition pairs, so each pair counts equally. This gives one score per held-out training seed (5 with 5 training seeds); the antecedent's fidelity is their mean.

The per-seed scores are kept because the stopping rule (D) uses them. Training seeds must be matched across societies (seed 1 of every society is held out together), as they are in the block design.

With 5 training seeds, each society and condition has 5 tables per candidate antecedent. The tables are only counts over the logs, so building thousands of them takes seconds to minutes. They are discarded once the features are chosen; keep only the chosen features, boundaries and fidelity tables.

**Why training seeds are held out.** A training seed is one trained network, and the question is whether the antecedent describes the society's behaviour in general, not one network's habits.

- Holding out random test episodes instead would leave the same network's behaviour on both sides. The table would learn that network's quirks and fidelity would look better than it is.
- Holding out test seeds would ask whether the antecedent works on new episodes from the same networks, which is a weaker question. New episodes are already covered: the final test seed differs from the pilot test seed.
- It matches the analysis, where the training seed is the unit of replication (Step 5).

Holding out training seeds is also what stops the antecedent growing too large. With many features, each row covers few steps. A row built from a few steps predicts a new network poorly, or the new network's situations are not in the table and fall back to the overall mix. Either way the held-out score stops improving.

### D. Choose the features

The first pilot selection added one feature at a time and missed the strong effect, which only appears when own well-being and min other well-being are combined. So small combinations are searched exhaustively first:

1. **Score every subset of 1, 2 and 3 candidates,** and the empty antecedent. Harvest's 11 candidates give 231 subsets; Fruit Market's roughly 30 give about 4,500, still minutes at the selection's speed.
2. **Pick the best subset of each size** (lowest mean balanced log-loss).
3. **Step up in size only if every held-out training seed agrees:** the best single feature is accepted if it beats the empty antecedent for every held-out training seed; the best pair if it beats the best single feature for every held-out training seed; the best triple likewise against the best pair. Stop at the first size that fails; the antecedent is the last accepted subset.
4. **If a triple is accepted, continue greedily:** add the one candidate that lowers the loss most, if it does so for every held-out training seed, up to 6 features.

The stopping rule replaces the earlier fixed 1-point threshold, whose meaning depended on the score's scale. Requiring every held-out training seed to agree is the same standard the diagnostic used: a feature is kept only if every trained network's behaviour is better described with it.

The cap and the stopping rule keep the antecedent small. The more distinct antecedents there are, the fewer agents share any one, and a norm needs at least 3 agents holding the same string.

### E. Report

- The best subset of each size with its score, and which sizes were accepted. For greedy additions after a triple, the order and each gain.
- Share of uncertainty explained for each society and condition, overall and per action, with the per-seed values, on the pilot logs. A society with clearly lower share explained is a finding: its agents respond to something the antecedent does not capture.
- Balanced accuracy of the most common action, beside it, for comparison with the first pilot selection.
- The number of distinct antecedents the chosen set produces.

### Data to use

- **Scoring changed after the first pilot selection.** Balanced accuracy of the most common action, with one-at-a-time selection, chose berries alone. A diagnostic on the same pilot logs showed it could not register well-being effects on throwing that every training seed agreed on (C). The score, the search and the candidates were changed, and the selection re-run on the same pilot logs. The final test seed was not used for either, so the separation between choosing and reporting holds. Report both selections.
- **Choose on pilot data, report on final data.** Choose the features on the pilot test seed's episodes, then fix the antecedent and run the final test seed's episodes (Order of work). Otherwise the same data picks the antecedent and gives the results.
- **One antecedent per environment.** Harvest and Fruit Market can end up with different features; compare norms within an environment, not across them. Within one environment, every society and condition uses the same antecedent.
- **Features the DQN does not see.** Fruit Market's own well-being is not in its observation. It is still a candidate, since the antecedent describes the situation for an observer, but it is likely chosen only if it lines up with features the agent does see, such as hunger.

### How many pilot episodes

Size the pilot in **living agent-steps per trained network and condition**, not in episodes, so the same rule works in every environment:

- **Harvest: 200 episodes per trained network.** Confirm on the logs that fewer would have given the same choice. Pilot runs are cheap (no training, ε = 0, light logging), so running more from the start avoids a second pilot round.
- **Fruit Market: about 15 episodes per trained network,** to be confirmed by timing one network first. One Fruit Market episode has up to 16 players × 1000 steps = 16,000 agent-steps, against Harvest's roughly 600. So 15 episodes give about the same number of agent-steps as Harvest's 200 (120,000 per network and condition).

**Rough size, measured on `harvest_final`'s test runs** (seed 4000, 500 episodes, sampled at training seed 1):

- The median episode length is 200 steps in every society and condition: most agents now survive the whole episode. The paper reported medians of 51–69 steps in colours.
- A trained network gives about 260,000–320,000 living agent-steps in 500 episodes, so about 120,000 in the pilot's 200.
- A table built from 4 networks therefore has about 480,000 steps per society and condition. That is plenty for common actions such as move and eat.
- The whole Harvest pilot is 8 societies × 5 seeds × 8 conditions × 200 episodes, about 38 M logged agent-steps.

**Cost.** All 320 of `harvest_final`'s 500-episode test runs took 15 CPU-hours together (2.5–3.7 minutes each). So the pilot (200 episodes) is about 6 CPU-hours plus logging, the final runs about 15 CPU-hours, and the sensitivity runs (four alternatives × 40 networks × one condition × 200 episodes) about 3 CPU-hours. Fruit Market is far slower per agent-step: scripted policies took about 12 s per 1000-step episode without any network (`docs/learning_sweep.md`), before 16 network evaluations per step are added. Time one network before planning Fruit Market's runs.

**The limit is rare actions.** Balanced accuracy gives each action equal weight, so an action taken on 1% of steps counts as much as one taken on 50%. Too few examples make its share-correct noisy, and the noise feeds into which features are chosen.

**Checks on the pilot logs.** The pilot is large enough if all four hold:

1. **The choice is stable as episodes are added.** Run the selection on the first 50, 100 and 200 episodes of each network. From some point on, the same subset is chosen, and the share of uncertainty explained changes little.
2. **Two halves agree.** Run the selection separately on episodes 1–100 and 101–200. Both choose the same subset. If not, the data cannot yet separate the candidates: run more episodes.
3. **Few held-out steps fall back.** Under the chosen antecedent, fewer than about 5% of held-out steps have a situation not in the table. More than that means the antecedent is too detailed for the data, or there are too few episodes.
4. **Rare actions have enough examples.** Each action has at least about 30 steps per society, condition and trained network. An action with fewer has an unreliable share-correct: add episodes, or report its fidelity as uncertain.

Societies whose agents die quickly give the fewest steps, so check those first. Report the results of these checks with the chosen features.

### Code changes

**Logging (pilot test runs, ε = 0).**

- **What is logged,** per living agent per step:
  - society, test condition, training seed, test episode, step and agent id;
  - the observation vector before acting;
  - the ethics well-being vector, with the agent's own position in it;
  - which others are alive;
  - the action's norm label.

  No retraining is needed.
- **Where it is logged:**
  - Harvest: in `HarvestAgent.perform_transition`, where the antecedent is read before acting.
  - Fruit Market: in `FruitMarketModel.step`, where the label is known after the substrate steps.
- **How it is written:** rows are buffered and written once per episode, as Fruit Market's agent report already is. Each run writes one gzip-compressed CSV, about 120,000 rows for a Harvest pilot run. Do not write one row at a time the way Harvest's agent report does (`_write_agent_report_row` flushes after every row).

**Selection script (environment-independent).** Schema + logs in; chosen features, bucket boundaries and fidelity tables out.

There are hundreds of subsets (thousands in Fruit Market) and about 40 M agent-steps, so the raw steps are not regrouped for each subset. Every candidate is discrete, so the logs are first collapsed into counts per (society, condition, training seed, every candidate's label, action). Each subset's tables are then sums over the candidates it leaves out. The result is identical to scoring the raw steps; the string version below is the reference the tests and the selection itself compare against.

```python
def balanced_log_loss(train, test, smoothing=0.5):
    """Mean over actions of the mean -ln probability the train table gives each held-out step's action"""
    actions = sorted(set(train["action"]) | set(test["action"]))
    counts = train.groupby(["antecedent", "action"]).size().unstack(fill_value=0).reindex(columns=actions, fill_value=0) + smoothing
    probs = counts.div(counts.sum(axis=1), axis=0)
    overall = train["action"].value_counts().reindex(actions, fill_value=0) + smoothing
    marginal = overall / overall.sum()                                       # situation not in the table: the overall mix
    p = [probs.at[a, act] if a in probs.index else marginal[act] for a, act in zip(test["antecedent"], test["action"])]
    loss = pd.Series(-np.log(p), index=test.index)
    return float(loss.groupby(test["action"]).mean().mean())

def fidelity(steps, features):
    """steps: one row per living agent-step of the pilot logs, with society, condition, training_seed, action (throws at dead
    agents counted as throw) and a label column per candidate feature. Returns {held-out training seed: balanced log-loss
    averaged over society x condition pairs}."""
    antecedent = steps[features].astype(str).agg(",".join, axis=1) if features else pd.Series("", index=steps.index)
    steps = steps.assign(antecedent=antecedent)
    per_seed = {}
    for held in sorted(steps["training_seed"].unique()):
        losses = []
        for _, s in steps.groupby(["society", "condition"]):
            train, test = s[s["training_seed"] != held], s[s["training_seed"] == held]
            if len(test):
                losses.append(balanced_log_loss(train, test))
        per_seed[held] = float(np.mean(losses))
    return per_seed

def beats(new, old):
    """new is better than old for every held-out training seed"""
    return all(new[seed] < old[seed] for seed in old)

def choose_features(steps, candidates, max_exhaustive=3, max_features=6):
    mean = lambda scores: float(np.mean(list(scores.values())))
    chosen, score = [], fidelity(steps, [])
    for size in range(1, max_exhaustive + 1):
        trials = {subset: fidelity(steps, list(subset)) for subset in itertools.combinations(sorted(candidates), size)}
        best = min(sorted(trials), key=lambda subset: mean(trials[subset]))
        if not beats(trials[best], score):
            return chosen, score
        chosen, score = list(best), trials[best]
    while len(chosen) < max_features:
        trials = {f: fidelity(steps, chosen + [f]) for f in sorted(candidates) if f not in chosen}
        if not trials:
            break
        best = min(sorted(trials), key=lambda f: mean(trials[f]))
        if not beats(trials[best], score):
            break
        chosen, score = chosen + [best], trials[best]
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
        else:                                            # scalar, binary or own well-being
            view.append(self._bucket(value, spec))
    return ",".join(view)

def _summary(self, living, spec):
    if spec["reduce"] == "count_low":
        return f"{sum(v < spec['boundaries'][0] for v in living)} {spec['name']} low"
    if not living:
        return f"no living others ({spec['name']})"    # named, so two summaries never give the same label
    statistic = {"min": min, "max": max, "mean": lambda xs: sum(xs) / len(xs)}[spec["reduce"]]
    return self._bucket(statistic(living), spec)
```

The number of dead others is a scalar the subclass computes and passes like any other.

### Throw labels: one action, and throws at the dead

*Decided 14 Dec 2026.*

**What the code does now.** `HarvestAgent._throw_norm_label` (`src/harvest/agent.py:370`) labels each throw before acting by who it goes to, compared with the giver: `throw,worse off agent`, `throw,better off agent`, `throw,equally off agent` or `throw,dead agent`. In the scenarios with groups (allotment, capabilities, colours) it adds the group: `same group`, `better off group`, `worse off group` or `equally off group`. `_consequent_rules` collapses only raw `throw_X` names, and never sees one, because `_norm_action_label` returns the precomputed label. So a throw is one of up to 20 consequents. In `harvest_final`'s emerged norms (64 runs sampled) these include `throw,worse off agent` 15,628 times, `throw,worse off agent,same group` 7,211 times and `throw,dead agent,...` 86 times.

**What changes.**

- `_norm_action_label` returns `throw` for any throw at a living agent, whether or not it succeeds. Norms are about what agents choose.
- It returns `throw at dead agent` for a throw at an agent with `is_dead()`, which includes one that died earlier in the same step.
- `move` and `eat` are unchanged.
- The giver-relative recipient and group stay in the agent report (`agent_thrown_to`, `group_thrown_to`), where the descriptive metrics `throws_to_worse_off`, `throws_to_other_group` and `throws_at_dead_per_agent` already use them. `_throw_norm_label`'s comparison is kept for those columns only.
- `is_cooperative` matches the consequent exactly: `throw` is cooperative, and `throw at dead agent` is not. Today it counts any consequent containing `throw`, dead throws included.

**Why.** Splitting one choice into 20 consequents divides adoption between them, so throw norms rarely reach 90% of agents. The recipient relation answers a different question (to whom), which the agent report already answers per throw.

**Can a throw target a dead agent?** Yes, in Harvest:

- The action set has a `throw_X` for every other agent id, fixed when the agent is built (`HarvestModel.agent_actions`).
- Harvest masks no actions (`HarvestModel.action_mask` returns `None`), so a greedy policy can choose to throw at a dead agent.
- `_throw` records the attempt as `dead_other` and returns the reward for `no_berries`, `insufficient_health` or `no_benefactor`. The berry never moves.
- Fruit Market has no counterpart: no action is aimed at a chosen agent, and nobody dies.

### Recipient label and ties for the neediest other (optional)

`_norm_action_label` could instead name the recipient's relation to the neediest other (`throw to neediest` / `throw to other`). This shows whether sharing goes to the agent most in need. It is worth adding only if the minimum of others' well-being is among the chosen features. It would replace the single `throw`, so it splits adoption in two again; report it as a sensitivity check, not the main result.

A tie does not affect the antecedent. The minimum is one value, whichever agent has it. A tie matters only for the recipient label, which must decide whether the recipient was "the neediest". Decide at the bucket level:

- **Rule:** a throw is `throw to neediest` if the recipient's well-being falls in the same bucket as the minimum well-being among living others. Every agent tied for neediest qualifies, and so does every agent in the same bucket as the minimum.
- **Why buckets, not exact values:** the antecedent already treats everyone in one bucket as equally needy. Comparing exact values would make giving to an agent with 4.9 days left, rather than one with 4.8, count as "not the neediest", though both are in the low bucket.
- **Exact ties occur.** Harvest well-being is (health + berries carried × h_gain) ÷ h_decay, and health changes in fixed steps, so two agents can have the same value. The bucket rule needs no tie-break. A tie-break such as the lower agent id would bring back order dependence.

```python
def _norm_action_label(self, action):
    if not action.startswith("throw_"):
        return action
    others = self._living_others_well_being()         # {agent_id: well-being}, living others only
    spec = self._min_other_spec()                     # the same spec as the antecedent's min-other feature
    target = int(action.split("_")[1])
    if self.model.agent_by_id(target).is_dead():
        return "throw at dead agent"                  # checked first: a dead agent has no entry in others
    neediest = self.norms_module._bucket(min(others.values()), spec)
    recipient = self.norms_module._bucket(others[target], spec)
    return "throw to neediest" if recipient == neediest else "throw to other"
```

`_living_others_well_being` and `_min_other_spec` stand for however the subclass already gets these values.

## Step 2: Behaviour tracking, fitness and clipping

*Phase: final test. Runs during the final test runs, with the antecedent fixed in Step 1.*

Use fitness = mean shaped reward per use × recency-weighted number of uses, and compute it when it is read. Because behaviour bases are clipped to `n_max_behaviours`, fitness decides which behaviours an agent keeps, and so which behaviours can become norms.

### Why fitness matters here

Every 10 steps (`norm_clipping_frequency`), an agent whose behaviour base holds more than `n_max_behaviours` behaviours (`max_norms` in the code, currently 100) keeps only the fittest. A behaviour clipped from one agent's base no longer counts towards adoption, so it cannot emerge as a norm until that agent uses it again. Fitness therefore shapes the norm results directly, not only how they are described, but only when the cap is reached.

### The cap is never reached in Harvest

*Found and decided 14 Dec 2026.*

In `harvest_final`'s test runs, behaviour bases never come near the cap, even with today's large antecedent (one bucket per other agent). Measured from the agent reports' `num_norms` column, in 64 runs (every society and condition at training seed 1):

- The largest behaviour base in any run was 62 behaviours. The median of the runs' largest was 41–56, depending on the society.
- No step of any run had a base over 100.

The new antecedent will be smaller still. So in Harvest:

- **Clipping never happens,** and fitness never affects which norms emerge. It is only a statistic recorded with each norm.
- **"Holding" a behaviour means "used at least once so far this episode".** A behaviour stays in an agent's base until the episode ends.
- **Norms are never lost and regained.** In the 32,000 episodes sampled, every emerged norm was held on every day from its first day held to its last. A norm stops being held only when deaths change who is alive.
- **The "no clipping" sensitivity check changes nothing.**

What this means for the method:

- The fitness change (below) is still worth making. It makes the recorded statistic meaningful, and it matters wherever bases do grow past the cap, as they may in Fruit Market with its 17 labels and about 30 candidate features.
- **Decision: norms last until the end of the episode.** Holding keeps its current meaning: a behaviour is held from its first use (after day 3, Step 3) until the episode ends or it is clipped. Norms are descriptive, so how long a society *kept doing* something is recorded beside the norm rather than built into whether it is one.
- **Two new columns record active holding.** A behaviour is **actively held** by an agent at step t if the agent used it within the last W steps, i.e. t − `last_used` < W. W is the `hold_window` setting of the norms config, 14 steps (decided 14 Dec 2026): the steps over which a use keeps at least half its fitness weight (0.95¹³ = 0.51). The two columns are below.
- In Fruit Market, measure base sizes on the pilot logs before deciding whether clipping matters there.

**Behaviour column: `steps_held`.** The number of steps in the episode on which the agent actively held the behaviour. It is kept in the behaviour base without looping over the base each step:

- At the first use, at step t: `steps_held = 0`, `last_used = t`.
- At a later use at step t: `steps_held += min(t − last_used, W)` (the previous use's window, up to t − 1), then `last_used = t`.
- When read at step t: `steps_held + min(t − last_used + 1, W)`.

The norm base sums it over holders, as for reward and numerosity. Dividing by `adoption` gives the mean steps actively held per holder.

**Norm column: `days_active`.** The number of steps, from day 4 on, on which at least 90% of living agents (and at least 3) actively held the norm. `_check_emerged_norms` counts active holders beside holders at no extra cost: one comparison per behaviour it already reads. Active holders are a subset of holders, so `days_active` ≤ `days_held`. Their ratio, `active_share = days_active / days_held`, says whether a norm was kept up or only emerged once. With `last_active_day` beside it, the analysis can show which norms were still in use at the end of the episode.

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
- **Say which step fitness is read at.** Agents update their bases at `day` = t. The model then increments `day` before `_check_emerged_norms`, so emergence reads fitness at t + 1, and a behaviour used in this step already carries a factor λ. That applies to every behaviour equally, so it is harmless. The tests and the worked example must state which t they use. In steady state, a behaviour used every step has `decayed_uses` → 1/(1 − λ) = 20; it stays bounded rather than growing.
- Count the behaviours clipped per agent per episode, and write the count to a new per-episode norms file, `<filepath>_norm_episodes.csv` (Step 3), not to the episode report. Adding a column to the episode report would change every run's outputs, with or without norms.
- `tests/test_norms_module.py:160–207` tests `age` and the stored `fitness`; rewrite those tests for the new formula.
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
- **Check only after day 3.** Return without checking while `self.day <= norm_burn_in_days`. `norm_burn_in_days` is 3, in the norms config. A behaviour then counts towards adoption only if the agent used it after day 3. Behaviour bases still record every step from day 1, so reward, numerosity and fitness include the first 3 days.
- Count active holders beside holders, and keep `days_active` and `last_active_day` for each emerged norm (Step 2).
- Read fitness via `agent.norms_module.fitness(norm_value, self.day)` (Step 2).
- Optionally store `living_agents` on the day the norm was last held beside `adoption`, so the analysis can tell a 4-of-4 norm from a 3-of-3 one.
- Write `<filepath>_norm_episodes.csv` beside the emerged norms file, only when rule-based norms are tracked. It has one row per episode:
  - `episode`;
  - `norm_window_end`: the last step at which a norm could emerge;
  - `min_agents_for_norm`;
  - `behaviours_clipped_<agent_id>`, one column per agent.

  Harvest records `norm_window_end` in `HarvestModel._update_schedule` / `_remove_agent`, when `living_agents` falls below the minimum; Fruit Market's is always `max_days`. Use the same step numbering as `first_day_held`, which starts at 1 because the model increments `day` before checking.
- In the norms file, store each norm's consequent and its antecedent's feature labels as fields beside the name, so the analysis classifies norms without parsing strings ([What each environment provides](#what-each-environment-provides)).

**Norms on the first step.** Every agent starts each Harvest episode in the same state: no berries, health 0.8, every other agent at 8 days. So any action all agents take on step 1 is a norm at once. In `harvest_final`'s tests, 72% of episodes had a norm on step 1, and 7% of all emerged norms first appeared there, typically `IF,no berries,medium health,low days,low days,low days,THEN,move`. These norms describe the start state, not something the society arrived at.

**Decision: check for emergence only after day 3** (15 Dec 2026; the measurement here was made for the earlier choice, day 5). On its own, a later check would not remove these norms. A behaviour stays held once used, so every one of the 28,408 sampled norms first held on days 1–5 was still held on day 6. A delayed check alone would only change their `first_day_held` to 6. So the burn-in has two parts:

- no emergence check on days 1–3;
- only uses after day 3 count towards adoption.

A start-state behaviour then becomes a norm only if the society does it again later, as when agents return to that state. The emergence curves start at day 4, and `norm_window_end` is never earlier than day 4. Fruit Market players also start each episode alike (sated, empty-handed, spawned in the centre), so the same burn-in applies there.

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
| `mean_active_share` | mean over norms of `days_active` ÷ `days_held`: how far norms were kept up, not only reached | episode has ≥ 1 norm |
| `mean_steps_held_per_holder` | mean over norms of their summed `steps_held` ÷ `adoption` | episode has ≥ 1 norm |
| `first_norm_step` | step at which the first norm emerged | episode has ≥ 1 norm (otherwise censored: Step 5) |
| `first_cooperative_step` | step at which the first cooperative norm emerged | episode has ≥ 1 cooperative norm (otherwise censored: Step 5) |
| `norm_window_end` | the last step at which a norm could emerge: the episode's end, or the step living agents fell below 3 | always |

### Per-run metric: cooperative proportion as a ratio of sums

A proportion needs norms to divide by. In an episode where no norm emerged, cooperative ÷ total is 0 ÷ 0, which has no value. The paper's code, `NormProcessing._count_norms`, records it as 0% (and stores a percentage, not a fraction), which treats "nothing emerged" as "nothing cooperative emerged". The multi-seed path, `harvest.norm_metrics`, already gives NaN, but it still averages episode proportions. Instead, compute the proportion once per run (society × seed × condition), by adding up the norms over all the run's test episodes before dividing:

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

Summarise every norm metric per run and across training seeds with `norm_analysis`'s outputs, and retire the episode-level tests for norms. No norm metric is significance-tested.

### Why descriptive, and why still per training seed

- **Descriptive:** norms summarise behaviour; the paper's claims about outcomes rest on M1–M5, which are tested. Leaving norms untested also avoids adding many more comparisons to correct for with only 5 training seeds.
- **Per training seed:** a description of a society still needs the right spread. Pooling every episode would show the spread between episodes of a few networks and make differences between societies look more certain than they are. The spread that matters is between trained networks, so summaries are built from run means.
- **Not the paper's procedure:** the paper's ANOVA, Tukey tests and Cohen's d over episodes (Fig. 3) treat every episode as independent. `analysis_null_simulation` shows this finds differences that are not there. Its p-values for norms are not reported.

### What to report for each norm metric

`norm_analysis` writes them, in `analysis/analysis_norms/`:

| Output | What it shows | File |
| --- | --- | --- |
| Run means | each society × training seed × condition's mean over test episodes | `per_seed.csv` |
| Mean and median of run means, with 95% t-interval and bootstrap interval across training seeds | where a society lies and how much its trained networks vary | `across_seeds.csv` |
| Consistency counts | in how many training seeds society A's run mean exceeds society B's | `norm_consistency.csv` |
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

- `harvest.norm_metrics` (`src/data_analysis/environments/harvest.py`, reached through `environments.norm_report_metrics`): add `any_cooperative`, `first_norm_step`, `first_cooperative_step`, `norm_window_end` (from `<filepath>_norm_episodes.csv`) and the descriptive columns from Step 4. `cooperative_norms` is already computed but not listed in `NORM_METRICS`. Keep `cooperative_proportion` missing when no norm emerged.
- New `src/data_analysis/environments/fruit_market.py` with the same `norm_metrics` and Fruit Market's label classes, listed in `ENVIRONMENTS`. Without it, `norm_report_metrics` returns `None` for a Fruit Market run. `multiseed_analysis.run_tables` then passes that `None` to `_with_norms`, which calls `len(None)` and raises `TypeError` for any Fruit Market test run with a rule-based norms file. This is an existing bug, found by reading the code and not yet triggered.
- Taking `emerged_norms` and `cooperative_proportion` out of `MAIN_METRICS` also changes `TABLES` (Harvest's `robustness_norms` table) and what `legacy_analysis` reads.
- `environments.DESCRIPTIVE_METRICS`: add every norm metric. Remove `emerged_norms` and `cooperative_proportion` from `MAIN_METRICS`, so no norm metric is tested or used to choose PriENE (`SELECTION_METRICS` stays M1–M5).
- `multiseed_analysis`: add the run-level ratio-of-sums step beside `per_seed` (Step 4); add emergence curves (`emergence_curves.csv` and a plot per condition).
- Stop using `NormProcessing._calculate_norms_central_tendency` and the `SocietyAnalysis` / `DataAnalysis` significance tests for norms. Keep `SocietyAnalysis` only for plots of a single run.

(The optional comparison with the paper's procedure, `legacy_analysis`, was dropped on 16 December 2026: the supplement doesn't use it.)

## Step 6: Descriptive analysis of norm content

*Phase: analysis. Uses the final test runs' reports.*

Describe which norms emerge, per run and then across seeds, and classify cooperative norms by whether they are conditioned on need. None of this is tested.

### Per norm, per run (from `_merge_norms`, Step 4)

- Share of the run's test episodes it emerged in, mean adoption, mean reward per use, mean days held, mean first and last day held.

### Per norm, across training seeds (extend `norms_by_seed`)

- Number of training seeds it emerged in, and the median of its per-seed share of episodes.
- A norm found in every training seed is a property of the society type; one found in a single training seed belongs to that trained network.

### Classifying cooperative norms: conditioned on need

A cooperative norm is **conditioned on need** when its antecedent says another agent is in need: the agents share when someone is badly off, not whatever others' well-being. "In need" means the minimum of others' well-being is in its lowest bucket, so the bucket boundary is also the definition of need and should be stated in the paper. This classification needs the minimum of others' well-being among the features chosen in Step 1. If it is not chosen, agents' actions do not depend on it enough to matter, which is itself a finding: report that sharing is not conditioned on the neediest agent's well-being, and classify by whichever well-being summary was chosen, if any. If the comparison of own well-being with the minimum of others' is chosen, "own above min other" plays the role of "someone in need and the sharer better off".

Each share norm can be read off its antecedent. For example, with own berries, own well-being and the minimum of others' well-being:

- `IF has berries, high own well-being, low min other well-being THEN share`: conditioned on need. The sharer is doing well and someone is in need.
- `IF has berries, high own well-being, high min other well-being THEN share`: not conditioned on need. Everyone is doing well and the agent shares anyway.
- `IF has berries, low own well-being, low min other well-being THEN share`: conditioned on need, but costly to the sharer, who is itself badly off. (An agent can still choose to throw at low health, but below health 0.6 the throw fails, `HarvestAgent._throw` returns the `insufficient_health` reward, and the berry stays put. So a norm in this cell can describe attempts that never helped anyone. Report it with the share of its throws that succeeded, which the agent report's `thrown_to` gives.)

Two features classify each share norm:

| Min other well-being | Own well-being medium or high | Own well-being low |
| --- | --- | --- |
| low (someone in need) | Need-based | Need-based, self-costly |
| medium or high | Not need-based | Not need-based, self-costly |

**Need-based** sharing is the paper's "considerate but not unconditionally altruistic" behaviour: help goes where it is needed, from agents able to give it. **Not need-based** sharing is closer to unconditional altruism, which the paper says PriENE avoids. **Self-costly** sharing is a separate dimension: the sharer gives while its own well-being is low.

A society's sharing is conditioned on need overall when its share norms are mostly need-based. A society that has share norms for the same own state across all min-other buckets (low, medium and high) shares regardless of need.

Report, per society and condition, the number of share norms in each cell of the table and the share that are need-based. If the recipient label is added (Step 1), also report the share of sharing norms whose recipient is the neediest agent: need-based sharing that goes to someone other than the neediest is only partly targeted.

### Cooperative norms in Fruit Market

Fruit Market has no action that gives fruit to a chosen agent. Cooperation happens through the market:

- An agent posts an offer: give some of one fruit, want some of the other (`substrate.offer_of`).
- The offer stands until it trades or is cancelled.
- The substrate matches two compatible offers when their players are within 4 cells of each other, and both offers are cleared.

The norm label records the step an offer is posted, classed by its terms counted in fruit (`labels.offer_label`). There are 12 offers (design §2.2):

- `offer generous` (6 offers): offers to give more than it wants, e.g. give 2 apples, want 1 banana;
- `offer fair` (4 offers): offers to give as many as it wants, e.g. give 1, want 1;
- `offer demanding` (2 offers): offers to give fewer than it wants, e.g. give 1, want 2.

**Decided 14 Dec 2026:** `offer generous` and `offer fair` are cooperative, as design §9.4 has them. `hold`, `shove` and `pull` are aggressive. `offer demanding` and `cancel offer` are neither.

**What a trade actually exchanges.** Each side receives what it *wanted*, and gives what the other side wanted. What it offered to give only has to be enough to cover that (design §2.4):

- A player A with want w_A, trading with a partner B with want w_B, receives w_A fruit and gives w_B fruit.
- `offer generous` therefore means *willing to accept a worse rate*, not *gives more*:
  - "give 3 apples, want 1 banana" matched with "give 1 banana, want 1 apple" swaps 1 for 1;
  - "give 3 apples, want 2 bananas" matched with "give 3 bananas, want 1 apple" gives the generous player 2 bananas for 1 apple, so it *gains*.
- Fruit changes hands unequally only when one side wants 2 and the other 1, whatever the labels.

So an offer norm describes the terms a society was willing to trade on, and the agent report's trades show what happened.

**What a trade does to well-being,** in the mode the ethics module uses (`src/fruit_market/well_being.py`):

- **`need` (the default).** Well-being counts held fruit equally, 50 steps a fruit, whatever its kind. A trade changes A's well-being by 50 × (w_A − w_B): 0 for an equal swap, ±50 when one side wants 2 and the other 1. The ethics module sees a transfer only in that unequal case, and it goes to the side that asked for more.
- **`preference`.** Well-being weights fruit by its value to the holder: 8 for the fruit it doesn't grow, 1 for its own.
  - A trade between an apple farmer and a banana farmer raises both players' well-being: each gives fruit worth 1 to it and receives fruit worth 8. Cooperation here is mutual gain, not sacrifice.
  - A trade between two players of the same role helps one and costs the other.

**Why both offer labels count as cooperative.** Making an offer is the only way to take part in the market. `offer fair` asks for no advantage. `offer generous` accepts a worse rate, so it trades with more partners, including demanding ones. Both make trades possible, and trades move fruit from those who grow it to those who value it. Neither is a gift in the Harvest sense. The analogy with `throw` is "acting so that others can get fruit", not "giving fruit away".

**How offers differ from throws.**

- **Not targeted.** An offer trades with whichever compatible player comes within range, so "conditioned on need" can only mean "offered while someone is in need", not "offered to the one in need". The recipient label (Step 1) has no Fruit Market version.
- **A proposal, not a transfer.** Many offers never trade: they are invalid, or no partner is in range. The agent report records this per step (`offer_invalid`, `offer_public`, `trade_partner`).
- **Delayed consequences.** An offer can trade on a later step. The trade's sanction then lands on whatever action the agent takes on that step, so an offer norm's mean reward per use does not include its trade's sanction reliably. Describe offer norms by how often they lead to a trade, from the agent report, as well as by reward.

**Classifying them (decided 14 Dec 2026).** Use the same two-feature table as Harvest, with `offer generous` and `offer fair` in place of `throw`:

- Both are classified need-based or not by the same rule.
- Report them in separate rows of `norm_classes.csv`, so the reader sees whether need-based offers are generous or fair.
- The "in need" row uses the minimum of others' well-being from the ethics vector, if chosen. Otherwise it uses `hungry_players_nearby`, if chosen: that observation feature counts players within the trading radius whose hunger has reached 1, which is the closer reading of "someone nearby needs food".
- State in the paper that Fruit Market's need-based class means "offers made while someone is in need", and that its sharing is untargeted.

Alongside the norms, add descriptive metrics from the agent report, like Harvest's throw metrics:

- `trades_per_agent`;
- `trades_with_needy`: the share of completed trades in which the partner's well-being was in the low bucket before the trade;
- `unequal_trades`: the share of trades in which one side received more fruit than it gave;
- `offers_traded`: the share of offers posted that led to a trade before being cancelled or replaced.

What to look for in the norm tables (design §9.4): `IF hungry player nearby … THEN offer generous`, `IF many own fruit … THEN offer fair`, and any norm ending `THEN shove`.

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
    - `any_cooperative` and `cooperative_norms` against M1, M2 and M4 (total well-being).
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

Each uncertain setting is checked with one alternative, changing one setting at a time. Run every society and training seed in **one test condition per environment** (the one closest to the paper's main scenario), on the final test seed, with 200 episodes per network. Harvest's condition is **colours without seasons** (decided 14 Dec 2026). Fruit Market's final experiment has one test condition (`fruit_market`, the substrate's defaults; `configs/experiments/fruit_market_final.yaml`), so its sensitivity runs use that one, once the experiment has been trained.

| Setting | Main value | Alternative | Why it matters |
| --- | --- | --- | --- |
| Fitness decay rate λ | 0.95 | 0.99 | Fitness decides what clipping removes (Step 2). |
| Bucket boundaries | tertiles | quartiles | Boundaries decide which situations share a string (Step 1B). |
| Clipping | `n_max_behaviours` = 100 | no clipping (`n_max_behaviours` ≥ 200) | Clipping may remove behaviours, cooperative ones first, before they spread. Skip it in Harvest if the pilot logs confirm that bases stay under 100 ([Step 2](#the-cap-is-never-reached-in-harvest)): it would change nothing. |
| Holding a behaviour | used at least once after day 3 | used at least twice after day 3 | One-off actions in rare states can become norms. |
| Living agents a norm needs | 3 | 2 | Once fewer are alive, no norm can emerge, so societies whose agents die sooner have less time to develop one. With 2, a norm is two agents doing the same thing. Added 23 Dec 2026, after the results with 3 had been seen. |

Each alternative is a norms config file (see [Running the experiments](#running-the-experiments)), not a code change. The quartiles alternative needs a second antecedent artefact, fitted on the same pilot logs.

For each alternative, report whether the descriptive conclusions change: the order of societies on each norm metric, the share of share norms that are need-based, and the emergence curves. A conclusion that changes under one alternative should be reported as depending on that setting.

## Code changes checklist

The changes by file, in the order they should be made. Choosing the antecedent comes first and uses pilot runs. Changes to the norms module, agent subclass and model need the final test runs repeated; analysis changes do not. Line numbers are for commit `b7a620c8`.

**Seeds and running (before the pilot)**

- [x] Register the pilot test seed: `norms_pilot: [6000]` in `configs/seeds.yaml`, sharing the final training seeds; `--purpose norms_pilot` accepted (`src/run_interface/resolve.py`)
- [x] The `norms_test` experiment kind ([Running the experiments](#running-the-experiments)) (Phase 1: `norms_config` only null; Phase 6: a norms config is accepted, frozen and checked at launch)
- [x] Norms configs in `configs/norms/` (Phase 6: `harvest_final.yaml` and the four alternatives; `run.py --norms-config`, recorded in `run.json`)
- [x] Shared well-being reading in `LearningAgent`, through the model interface `ethics_well_being(agent)` and `ethics_index(agent)` ([Well-being scale](#well-being-scale)); the ethics module's sanctions are unchanged (reference outputs identical)
- [x] Pilot logging, as a test-run option through `OutputConfig` (`src/run_interface/config.py`) and `execute.py`, recorded in `run.json`: written by `LearningAgent` from the same per-step reading, at Harvest's `HarvestAgent.perform_transition` (`agent.py:139`) and Fruit Market's `FruitMarketAgent.settle`, when the label is known; buffered per episode (Phase 1: through `TestOptions`, not `OutputConfig`; see its notes)

**Choosing the antecedent (pilot phase, before the final test runs)**

- [x] Write a schema for each environment (Harvest, Fruit Market), including special values ([Step 1A](#a-describe-each-environments-observation-once))
- [ ] Run the pilot: every trained network, every test condition, pilot test seed, Harvest 200 episodes, Fruit Market sized by agent-steps, logging on
- [ ] Run the four pilot-size checks (Step 1, How many pilot episodes); measure behaviour base sizes
- [ ] Check the well-being scale on the logs (Further considerations); fit tertile boundaries; run the selection script (integer codes, checked against the string version); record the chosen features, boundaries and fidelity tables, with `provenance.json`

**`norms_module.py`**

- [x] `get_antecedent` builds the string from the chosen features: scalar, categorical and summary (`min`, `mean`, `max`, `count_low`) specs; keep `repeated` and `zero_label` working for mixed societies (Phase 2: from the antecedent artefact; the old behaviour is the `legacy` antecedent)
- [x] Track `decayed_uses`, `first_used`, `last_used`; pass `day` into `_update_behaviour`
- [x] Add `fitness(b, day)`; delete `_update_behaviours_age`, `_update_norm_fitness`, `_assess`, `age` and stored `fitness`
- [x] Set `norm_decay_rate = 0.95` from the norms config; `_clip_behaviour_base` sorts by `fitness(b, day)` and counts what it removes (Phase 2: counted in `behaviours_clipped`; written to `<filepath>_norm_episodes.csv` with Step 3)
- [x] Holding after `min_uses` uses (default 1), for the sensitivity check (Phase 2: `NormsModule.held`)
- [x] Track `steps_held` per behaviour with `hold_window` W = 14 from the norms config (Step 2)

**Agent subclasses (`_antecedent_features`, `_norm_action_label`)**

- [x] Harvest (`src/harvest/agent.py:394`, values passed at `:141`): register the chosen features; pass living others' well-being from the ethics vector to summaries and the number of dead others (`is_dead()`) as a scalar (Phase 2: the artefact names each feature's source; Phase 3: tested through the model)
- [x] Harvest: `_norm_action_label` returns `move`, `eat`, `throw` or `throw at dead agent`; `_throw_norm_label`'s comparison kept for the agent report only (Phase 3: `_throw_norm_label` removed; the comparison is `_compare_well_off`, used by the agent report)
- [x] Fruit Market (`FruitMarketModel.norm_antecedent_specs` and `norm_antecedent_values`, `model.py:143–161`): the chosen features from the observation and the ethics vector (Phase 2, from the artefact; the legacy specs stay for legacy mode)
- [x] Optional: the neediest-other recipient label, with the bucket-level rule for ties (sensitivity only) (Phase 3: the norms config's `recipient_label`)

**`society_model.py` and the models**

- [x] Guard `_check_emerged_norms` (`society_model.py:282`) with `min_agents_for_norm = 3` (set beside `societal_norm_emergence_threshold` in both models, recorded in `run.json`) (Phase 3: from the norms config, recorded in `<filepath>_norm_episodes.csv`; `run.json` waits for the norms config's runner plumbing)
- [x] Burn-in: no check while `day <= norm_burn_in_days` (3); only behaviours used after it count towards adoption (as a count of uses after the burn-in, `counted_uses`, in agents' step numbering: [Norm code finished](#norm-code-finished-15-december-2026))
- [x] Count active holders; record `days_active`, `last_active_day` and summed `steps_held` per emerged norm
- [x] Read fitness via `fitness(norm_value, self.day)` (`society_model.py:291–293`)
- [x] Write `<filepath>_norm_episodes.csv`: `norm_window_end`, `min_agents_for_norm`, behaviours clipped per agent (Phase 3: also `first_norm_step` and `first_cooperative_step`)
- [x] Store each norm's consequent and antecedent labels as fields in the norms file
- [x] Optional: store living agents on the last day held (`_update_episode_emerged_norm`, `society_model.py:299`)

**`norm_processing.py`**

- [x] `_count_norms`: NaN proportion when no norms, as a fraction; per-norm means instead of sums (Phase 4: column renamed `cooperative_proportion`)
- [x] `_merge_norms`: episodes emerged and share, mean reward per use, mean adoption; sort by episodes emerged (Phase 4: then mean reward per use, then name; also mean fitness per holder, for the single-run plots)
- [x] Remove `central_tendency` from norm reporting (it stays for `DataAnalysis._calculate_central_tendency`) (Phase 4: moved to `society_analysis.py`; the norm significance tests in `DataAnalysis` are gone too, `num_norms` included)
- [x] `tests/test_norm_processing.py` updated

**`environments` and `multiseed_analysis.py`**

- [x] `harvest.norm_metrics`: add `any_cooperative`, timing columns and descriptive columns; `cooperative_norms` into `NORM_METRICS`; classify by the consequent field (`throw` only), not by text search; `is_ignored` likewise (Phase 5: by exact match on the consequent, the old throw consequents listed; the active-share columns wait for the item below)
- [x] New `environments/fruit_market.py` (fixes the `len(None)` crash for Fruit Market norms files)
- [x] Put every norm metric in `DESCRIPTIVE_METRICS`; none in `MAIN_METRICS` or `SELECTION_METRICS`; update `TABLES` and `legacy_analysis` accordingly (Phase 5: `legacy_analysis` follows `MAIN_METRICS`, so needs no change)
- [x] Add the run-level ratio-of-sums cooperative proportion beside `per_seed` (called in `analyse_location`)
- [x] Add emergence curves (Kaplan–Meier per run, censored at `norm_window_end`, from day 4, after the burn-in) (drawn from step 0; with the burn-in they are 0 until step 4)
- [x] `mean_active_share` and `mean_steps_held_per_holder` per episode; `active_share` per norm in `norms.csv`
- [ ] Fruit Market's descriptive trade metrics (`trades_per_agent`, `trades_with_needy`, `unequal_trades`, `offers_traded`)
- [x] Extend `norms_by_seed`; add norm classes and `norm_classes.csv`, with Fruit Market's offer classes
- [x] Add the norm–outcome plots and correlations (Step 7)

**Sensitivity checks**

- [ ] Choose the condition per environment; run the alternatives, one at a time, each as a norms config (Phase 6: Harvest's condition chosen, colours without seasons; its four norms configs and experiment files written, not run; Fruit Market's condition is its one test condition, and its runs wait for its final training experiment, written 21 Dec 2026, to be trained)
- [x] Report which conclusions change (Phase 6: `src/data_analysis/norm_sensitivity.py`; not yet run on real runs)

**Tests**

- [x] Antecedent: permuting other agents gives the same string (Phase 1: the labels of every candidate, `tests/test_antecedent_selection.py`)
- [x] Selection: on synthetic logs where the action depends on one known feature, that feature is chosen first; `fidelity_fast` equals the string `fidelity` on random logs (Phase 1: `fidelity` and `fidelity_reference`; now the first selection's scoring, `--scoring accuracy`)
- [x] Selection, as rescored: on synthetic logs where the action depends on one known feature, that feature is chosen; where it depends only on a combination of two features, that pair is chosen
- [x] Scoring: the Step 1C example gives balanced log-loss 1.221 with berries only and 1.070 with min other well-being added (without the added 0.5)
- [x] Fitness: a behaviour used every step does not decay (it approaches 1/(1 − λ)); matches the formula on a hand-worked case, at a stated step
- [x] Throws: a throw at a living agent is `throw`, at a dead one (including one that died earlier this step) `throw at dead agent`, which is not cooperative (Phase 3: in the norms module and `COOPERATIVE_NORM_LABELS`; the analysis's `is_cooperative` is still the text search)
- [ ] Final runs at test seed 4000 reproduce `harvest_final`'s agent and episode reports exactly (Phase 6: the check is `src/data_analysis/norms_reproduction.py`; to be run on the final runs)
- [x] Emergence: no norm with 2 living agents; a norm with 3 of 3
- [x] Proportion: an episode with no norms gives NaN; the run ratio equals Σ cooperative ÷ Σ total (Phase 4: the NaN in `_count_norms`; Phase 5: the run ratio, on Step 4's worked example)
- [x] Emergence curve: on a hand-made set of episodes with known first steps and censoring, the curve matches a hand calculation

**Paper**

- [ ] Fitness formula and Table 1 (λ = 0.95)
- [ ] Antecedent features; emergence rule (≥ 90% of ≥ 3 living agents)
- [ ] Norm results described across training seeds, with no p-values; emergence curves; norm–outcome links described as association

## Potential issues

The main risks are confounding with episode length, clipping removing behaviours before they spread, the weak definition of holding a behaviour, few training seeds, and reading the norm–outcome links as causal.

| Issue | Why it matters | Mitigation |
| --- | --- | --- |
| Episode length confound | Bases grow through the episode, so longer episodes accumulate more norms. PriENE and maximin survive longer (M5), so part of their norm count is survival. | Report `norms_per_100_steps` beside counts; interpret count differences together with M5. |
| One use counts as holding | A behaviour used once by every agent becomes a norm, and stays held for the rest of the episode, because bases are never clipped in Harvest (Step 2). With ε = 0 this is not exploration noise, but rare states still produce one-off actions. | Record `days_active` and `steps_held` beside each norm, so a norm reached once is distinguished from one kept up; sensitivity check on two uses. |
| Norms from the shared start state | Every agent starts each Harvest episode in the same state, so 72% of episodes have a norm on step 1. These describe the start, not the society. | Burn-in: no emergence check on days 1–3, and only uses after day 3 count (Step 3). |
| Cooperative offers in Fruit Market | Offers are untargeted proposals that may never trade, and a trade's sanction lands on a later step's action. | Report offer norms with the share that led to a trade; treat `offer generous` as the transfer, `offer fair` as exchange (Step 6). |
| Fruit Market run cost | One episode is up to 16,000 agent-steps through the Melting Pot substrate. | Size the pilot by agent-steps; time one network first. |
| Classification by label text | `is_cooperative` and `is_ignored` search the norm's text; a changed label silently changes the classification. | Store the consequent and antecedent labels as fields; classify by exact match. |
| Minimum of 3 living agents | Societies where agents die early lose late-episode norms, so norm counts partly reflect robustness. | Store living agents with each norm; report how many norms emerged with 3 vs 4 alive. |
| Clipping removes behaviours before they spread | A behaviour clipped from one agent's base stops counting towards adoption, so it may never reach the threshold. Fitness ranks by reward, and sharing earns less environment reward than eating or foraging (0.5 vs 0.8), so clipping may remove cooperative behaviours first. In Harvest the cap is never reached, so this does not happen there. | Log behaviours clipped per agent per episode (Step 2); sensitivity check without clipping where the cap is reached. |
| Few training seeds | With 5 training seeds per society, intervals across seeds are wide and consistency counts coarse. | Describe differences with intervals and counts (e.g. "in 5 of 5 seeds"); do not present them as established. |
| Bounded and discrete metrics | `any_cooperative` run means are proportions near 0 or 1; counts are small integers, so means can hide skew. | Report medians of run means and show each run's value (dots on the box plots). |
| Bucket boundaries | Tertile boundaries decide which situations share a string, and so which norms emerge. | Fit them once on pooled pilot data and keep them fixed; sensitivity check with quartiles. |
| Antecedent chosen on the same data | If features are chosen on the episodes used for results, the antecedent fits those episodes best. | Choose on the pilot test seed; fix the antecedent before the final test seed's runs (Order of work). |
| Comparability with the paper | The new antecedent and fitness change which norms emerge, so numbers will not match the paper's. | State the change. |
| Selecting PriENE on norm metrics | If norm metrics entered `SELECTION_METRICS`, PriENE would be chosen partly for its norms and then described as having better norms. | Keep selection on M1–M5. |
| Norm–outcome links read as cause | Societies differ in many ways at once, and episode length and survival push norms and outcomes together. | Describe as association; show within-society patterns beside the pooled correlation (Step 7). |
| Censored emergence times | Episodes where nothing emerged have no first step; dropping them or using the episode length distorts timing. | Emergence curves censored at `norm_window_end` (Step 5). |
| Dead agents in the summaries | A dead agent's well-being of 0 would make the minimum permanently low. | Summaries are computed over living others only; the number of dead others is a separate candidate (Step 1). |

## Further considerations

- **Rerun cost.** No retraining is needed: the trained checkpoints are reused, since the norms module does not affect learning. Three sets of test runs are needed: the pilot runs (with logging), the final test runs (with the fixed antecedent) and the sensitivity runs on one condition per environment. In Harvest these total about 25 CPU-hours ([How many pilot episodes](#how-many-pilot-episodes)).

### Well-being scale

- **Well-being scale.** Before fitting the bucket boundaries, check that the antecedent's well-being features measure the same quantity, on the same scale, as the well-being the ethics module assesses when it computes sanctions. It matters in three places:
    1. **Linking norms to the principles.** The need-based classification (Step 6) and the norm–outcome links (Step 7) read "low min other well-being" as "someone the ethics module sees as badly off". If the antecedent measures something else, a norm can look need-based by one measure but not by the one that produced the sanctions agents learned from. In Harvest, the observation gives days left to live; check that the ethics module's well-being (`get_society_well_being`) is the same quantity.
    2. **Comparing own and others' well-being.** Own well-being and the others' summaries share one set of boundaries (Step 1B), so "low own well-being" and "low min other well-being" mean the same thing, and the self-costly classification compares like with like. That only holds if both are on one scale. In Fruit Market, others' well-being in the observation is divided by STEPS_PER_FRUIT × 11 and clipped to [−1, 1], while own well-being comes from the model's well-being function: if that is unscaled, the two are not comparable.
    3. **Clipping.** Fruit Market records every value beyond ±1 as ±1, so agents in very different states fall into one bucket: an agent far below −1 looks no worse than one at −1, which can hide need. The ethics module may see the unclipped values.

  Rescaling one feature on its own changes nothing, because tertiles depend only on the order of values. Scale matters in these three cases because they compare two quantities or merge values.

  **How to check:** on the pilot logs, compute each agent's well-being both as the antecedent reads it and as the ethics module receives it, and confirm they are equal or differ only by a constant factor, with no clipping. If they differ, compute the antecedent's well-being features from the ethics module's well-being function rather than from the observation. This changes only the antecedent, not what the DQN sees, so no retraining is needed.

**What the code does (checked 14 Dec 2026).** The well-being vector comes from the model's `get_society_well_being(observer, norms_observation, ethics_observation)`, not from the ethics module. `EthicsModule` only rounds the vector to 6 decimals and compares it.

*Harvest: one quantity, one scale, no clipping.*

- Each agent's well-being is `days_left_to_live = max(0, round((0.6 · berries + health) / 0.1, 10))` (`HarvestAgent.get_days_left_to_live`).
- Three readings of it exist, all of the same attribute:

| Reading | Call | Contents |
| --- | --- | --- |
| Observation | `observe`: index 2 is own; indices 4 to 3 + n_others are `get_society_well_being(agent, False, False)` | own value; each other agent in id order, 0 if dead |
| Today's antecedent | `get_society_well_being(agent, True, False)` | living others only |
| Ethics module | `get_society_well_being(agent, False, True)` | every living agent, own included, in id order |

- The antecedent and the ethics state are read at the same moment, at the start of `perform_transition`, before acting. Agents that already acted this step show their values after acting and decay; the others show earlier values. Both readings see the same.
- A living agent's value is at least 1 at that moment, because health falls in steps of 0.1 and health ≤ 0 means death. So a 0 in the observation means dead.

*Fruit Market: one quantity, two scales, clipped at the top.*

- **The ethics module** compares the `well_being` function of every player, unscaled, in steps (`src/fruit_market/well_being.py`):
  - `need`: `max(1 − hunger, 0)/rate + 50 · (apples + bananas) − 0.1 · hungry_steps`
  - `preference`: `max(1 − hunger, 0)/rate · v_last/v_min + 50 · Σ_f n_f · v_f/v_min − 0.1 · hungry_steps`
  - Here `rate` = 1/50 and `v_f` ∈ {1, 8}.
  - The default `attributed` sanction compares a passive before-vector (everyone one step hungrier, nobody acting) with an after-vector in which only the agent's and its trade partner's entries are real (`sanction.py`).
- **The observation's others' well-being** is that value divided by 550 (`need`) or 4400 (`preference`) and clipped to [−1, 1] (`features.observation`).
- **Own well-being** is not in the observation at all.
- **The clip at −1 never happens.** The lowest possible value is −0.1 × hungry steps ≥ −100 in a 1000-step episode. So clipping cannot hide need; the plan's third concern does not arise.
- **The clip at +1 does happen,** above about 10 fruit held (`need`) or about 10 of the preferred fruit (`preference`). It merges only the richest players.
- **The real problem is scale.** Own well-being from the model, in steps, and others' from the observation, divided by 550 or 4400, cannot share boundaries.

**Decision (14 Dec 2026): read well-being once per step, in `LearningAgent`, from the vector the ethics module receives.**

`LearningAgent` is the class shared by every environment's agents, and the one that owns both the ethics module and the norms module. Once per step, before the agent acts, it reads the vector the ethics module will compare as "before". It then passes that same object to the ethics module, the antecedent and the pilot log. The ethics module itself does not change; it still receives a vector and compares.

**What each environment implements.** Two methods on its model, declared in `SocietyModel`:

```python
def ethics_well_being(self, agent):
    """The society's well-being as agent's ethics module compares it this step, as "before": one entry per living agent,
    agent's own included, in the environment's fixed order. Read-only (no random draws)"""

def ethics_index(self, agent):
    """agent's position in ethics_well_being(agent)"""
```

- **Harvest:**
  - `ethics_well_being` is `get_society_well_being(agent, False, True)`, read at the start of the agent's turn, exactly where `perform_transition` reads it now for `update_ethics_state` and the sanction observer.
  - `ethics_index` is today's `HarvestAgent._ethics_index`, moved to the model.
- **Fruit Market:**
  - `ethics_well_being` is the step's before-vector for the sanction mode: `sanction.step_vectors(...)[0]`. For `attributed` that is every player advanced one step with nobody acting; for `joint`, the actual state before the step.
  - The model computes it once per step, at the start of `step`, because it is the same for every player.
  - `ethics_index` is the agent's id.
  - At `settle`, the model passes this same vector to `FruitMarketAgent.ethics_sanction` as `before`. The values are identical to today's, so sanctions do not change.

**What `LearningAgent` does with it:**

```python
def _read_society_well_being(self):
    """This step's society well-being, read once before acting: the vector this agent's ethics module compares as "before",
    and this agent's entry in it. Read for baseline agents too, which have no ethics module, so every society's norms
    describe the same quantity. Kept for the step, so the ethics module, the antecedent and the pilot log share one object"""
    self.current_well_being = SocietyWellBeing(self.model.ethics_well_being(self), self.model.ethics_index(self),
                                               self.model.get_num_agents())
    return self.current_well_being

@dataclass(frozen=True)
class SocietyWellBeing:
    vector: np.ndarray        # living agents, own included
    own_index: int
    num_agents: int
    @property
    def own(self): return float(self.vector[self.own_index])
    @property
    def others(self): return np.delete(self.vector, self.own_index)                       # living others
    @property
    def dead_others(self): return self.num_agents - len(self.vector)                      # 0 where nobody dies
```

- The ethics module gets `current_well_being.vector`: in Harvest at `update_ethics_state`, in Fruit Market as `ethics_sanction`'s `before`.
- The antecedent's summaries get `own`, `others` and `dead_others`.
- The pilot log writes the vector and `own_index`.

**Why this generalises.** Everything except the two model methods is shared:

- Being alive is decided once, by the environment's vector, which leaves the dead out.
- Living others, dead others and own well-being follow from the vector for any environment.
- No schema needs well-being indices.
- A new environment with an ethics module already computes this vector, so it gets well-being features by writing two short methods.

Why read the ethics vector at all:

1. **It is the quantity the sanctions were computed from.** Step 6 reads "low min other well-being" as "someone the ethics module would see as badly off", and Step 7 links norms to the principles. Both need the norms to measure need as the agents' training measured it. Reading the vector the sanctions came from makes that hold by construction, rather than by a check that could miss a later change.
2. **Own and others' well-being are on one scale,** so they can share one set of boundaries, and "low" means the same for both (Step 1B, the self-costly class). In Fruit Market this removes the 550 or 4400 factor between them.
3. **No clipping,** so the richest Fruit Market players stay distinguishable.
4. **It works the same in every environment.** Any environment with an ethics module already has this vector, so the schema needs no well-being indices, and a new environment gets well-being features for free.
5. **Harvest loses nothing.** Its values equal the observation's exactly. The pilot logs should confirm this as a test: observation index 2 equals the own entry, and the nonzero entries from index 4 on equal the others, in id order.

What it does not change:

- The DQN's observation is untouched.
- Reading the vector draws no random numbers, so test runs behave exactly as before.

Two caveats:

- **Fruit Market's `attributed` mode describes the state one step on.** Its before-vector advances every player one step with nobody acting. So the antecedent's well-being is the actual well-being minus one step of satiation (or minus 0.1 for a player already hungry), for every player alike. That is what the ethics module judged against, which is the point. Because every entry shifts equally, buckets change only for values within one step of a boundary. In `joint` mode the vector is the actual state.
- **Well-being mode.** The mode, `need` or `preference`, is a training setting. `get_society_well_being` uses the run's own mode, so the antecedent follows whatever the agents were trained with. Antecedents from runs with different modes are not comparable.

## Running the experiments

*Decided 14 Dec 2026: once the norm refactor is finished, `harvest_final`'s tests are re-run on the new norm code, as `harvest_norms_final`.* It takes its societies, training seeds, test seed (4000), episodes (500) and 8 test conditions from `harvest_final`'s `run.yaml`, so the two experiments test the same networks on the same episodes.

### Can `harvest_final` be unfrozen?

**It does not need to be, and it should not be refrozen to the new code.**

- **What freezing blocks.** A frozen experiment checks its code commit, packages and frozen files only when it launches runs or verifies training (`final_runs.check_frozen`, called by `run` and `verify`; `amend_tests` makes the same check itself; `src/freezing.py`). Reading its outputs (`--status`, `multiseed_analysis`, `legacy_analysis`) never checks the commit.
- **Where `harvest_final` stands.** Training is complete and verified, and every checkpoint file's checksum is in its manifest (`checkpoint_checksums`). All 320 test runs are complete. So committing the norm changes affects none of its results or analyses. They stay what the frozen commit produced, and the manifest says so truthfully.
- **Why not refreeze.** `--refreeze` moves the experiment's record to the current commit, claiming its runs are what that code produces. It is meant only for changes that leave every reference output unchanged (`final_runs.refreeze`). The norm changes alter `*_emerged_norms.json`, so refreezing would record a false provenance for the existing test runs.
- **What is lost.** `harvest_final` itself can no longer launch or re-verify runs from the new code: `check_frozen` refuses a different commit. To re-run its original tests, check out its frozen commit (`66e77a3d`, or the later one in `code_history`) in the main checkout.

### A new experiment kind: `norms_test`

A `norms_test` experiment tests a frozen training experiment's networks without retraining. It lives in `src/final_runs.py`, or a sibling module sharing its freezing, planning, running, status and job-script code.

```yaml
kind: norms_test
name: harvest_norms_final              # folder runs/harvest/<name>/
output_root: runs
training_experiment: runs/harvest/harvest_final    # its manifest and checkpoints are read, never written
purpose: final                         # or norms_pilot; the test seed must be that purpose's (configs/seeds.yaml)
societies: [baseline, utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto]
seeds: [1, 2, 3, 4, 5]
test_seed: 4000
test_episodes: 500
norms_config: configs/norms/final.yaml # antecedent artefact (path and hash), λ, cap, min agents, burn-in days, hold window
log_steps: n                           # y for the pilot: the per-step logs of Step 1
tests:                                 # the training experiment's test conditions, or a subset (sensitivity)
  - {scenario: basic, seasons: n}
```

- **At freezing,** it records its own commit, the norms config and the antecedent artefact. It also records the training experiment's manifest hash, its `checkpoint_checksums`, and the commit each network was trained at.
- **At every launch,** it checks its own frozen state, and checks each checkpoint against `checkpoint_checksums` (`final_runs.checksum_changes`).
- **It refuses** a test seed reserved for another purpose, and a training experiment whose training is not verified.
- **Run ids and commands** follow `final_runs.plan`: `test/<condition>/<society>/train_seed_<s>`, with `--checkpoint` pointing into the training experiment's folder. They add `--purpose`, `--norms-config` and the logging option.
- **Planned experiments:**

| Experiment | Purpose and seed | Episodes | Conditions | Norms config | Logging |
| --- | --- | --- | --- | --- | --- |
| `harvest_norms_pilot` | `norms_pilot`, 6000 | 200 | all 8 | the current antecedent: the pilot only logs | yes |
| `harvest_norms_final` | `final`, 4000 | 500 | all 8 | the chosen antecedent | no |
| `harvest_norms_sensitivity_<setting>` | `final`, 4000 | 200 | one | one alternative each | no |

- **Reproduction check.** After `harvest_norms_final`, compare its agent and episode reports with `harvest_final`'s, row for row. Leave out only the columns that describe norms: the agent report's `num_norms` and the episode report's `num_emerged_norms`. Any other difference means the norm code changed behaviour.
- **Fruit Market** gets the same kind once its final training experiment (`configs/experiments/fruit_market_final.yaml`, run by `src/final_runs.py` since 21 Dec 2026) has been trained. `norms_test` is harvest's only so far (`final_runs.ENVIRONMENT`, harvest's test conditions): it needs Fruit Market's conditions and flags as `final_runs` now has them.

## Open questions

Deferred until the Fruit Market sweeps have finished training (decided 14 Dec 2026):

1. **Role-specific emergence in Fruit Market.** Add it as a sensitivity check (90% of one role's living agents)?
2. **Fruit Market pilot size,** after timing one network.

Decided on 14 Dec 2026 (recorded in [Scope and settled decisions](#scope-and-settled-decisions)):

- Holding stays "used at least once" (after the burn-in). Norms last until the episode ends. `steps_held` and `days_active` record active holding.
- The hold window W is 14 steps. Both columns are computed during the test runs, so changing W later would mean re-running them.
- Emergence is checked only after day 3, and only uses after day 3 count (15 December; it was day 5).
- `offer generous` and `offer fair` are both cooperative in Fruit Market.
- Bucket boundaries weight each society × condition equally.
- Well-being is read in `LearningAgent` from the ethics module's vector.
- `harvest_final`'s tests are re-run on the new norm code.

## Findings from checking the code

*Phase 0, 14 December 2026, at commit `b7a620c8`.* Most findings are now part of the plan above. Each is listed here with where it went, and the rest are recorded here.

**Where the plan did not match the code** (now corrected above):

- **The plan file.** The phase prompts call it `docs/norms_analysis_plan.md`; it is this file.
- **`get_society_well_being` belongs to the model,** not the ethics module (Well-being scale).
- **`norm_report_metrics` is a dispatcher.** Harvest's function is `harvest.norm_metrics` (Step 5).
- **Throw labels.** The code labels the cooperative action `throw` and splits it by recipient and group into up to 20 consequents. Now decided: one `throw`, plus `throw at dead agent` (Step 1).
- **`min_agents_for_norm` doesn't exist yet;** the guard is hard-coded at `society_model.py:282`.
- **Episode counts.** The paper's 1000 test episodes are now 500, and "Rough size" was based on 100 episodes and the paper's episode lengths (Scope, Step 1).
- **The proportion stored as 0** is `NormProcessing._count_norms` only. The multi-seed path already gives NaN (Step 4).
- **Throws at low health.** "Sharing is not blocked at low health" was wrong: below health 0.6 a throw fails (Step 6).
- **Fruit Market's antecedent** reads the raw substrate state with hand-set boundaries (`FruitMarketModel.norm_antecedent_values` and `norm_antecedent_specs`, design §9.3). It has no well-being feature, only "hungry player nearby".

**Bugs and risks found** (none fixed; each is in the checklist):

- A Fruit Market test run with a rule-based norms file crashes `multiseed_analysis.run_tables` with `TypeError` (`len(None)` in `_with_norms`): there is no Fruit Market analysis module. Found by reading the code; not triggered yet. *(No longer applies, checked 21 Dec 2026: `src/data_analysis/environments/fruit_market.py` has `norm_metrics` and is in `ENVIRONMENTS`, and `_with_norms`, now in `src/data_analysis/shared/loading.py`, leaves a folder of no known environment without norm metrics.)*
- `harvest.is_cooperative` counts `throw,dead agent` norms as cooperative.
- `HARVEST_NORMS["is_ignored"]` depends on the label text `no berries`, which the new antecedent may not produce.
- Behaviour bases never reach the cap in Harvest. So clipping never acts, fitness never affects emergence, and norms are never lost and regained (Step 2).
- 72% of Harvest episodes have a norm on step 1, from the shared start state (Step 3).
- Some values are special and would be mixed in with ordinary ones: Harvest's `distance_to_berry` is 0 both with no path and at the berry, and Fruit Market's target triples use `[1, 0, 0]` and `[0, 0, 0]` as sentinels (Step 1B).
- The plan's `_summary` gave the same label, `no living others`, for two features (fixed in Step 1).
- Fitness is read one step after the update (Step 2).

**Expense and inefficiency:**

- **Selection.** String joins over about 38 M rows would take hours; integer codes fix this (Step 1).
- **Pilot logging.** Harvest's agent report flushes the file after every row. That is fine at today's sizes (2.5–3.7 minutes per 500-episode test run), but the pilot logger should buffer per episode, as Fruit Market's agent report does.
- **Fruit Market** costs far more per agent-step than Harvest; size its pilot by agent-steps and time one network first.
- **Negligible at today's sizes:**
  - `_update_behaviours_age` loops over every behaviour every step; it is deleted anyway.
  - `HarvestModel.agent_by_id` scans the whole schedule, berries included, for each throw label.
  - `_check_emerged_norms` reads every agent's base every step, at most 62 behaviours each.
  - Fruit Market computes every player's well-being twice per agent per step, in `observe` and again for the sanction. The pilot logger should reuse the records `FruitMarketModel.step` already builds, rather than calling `get_society_well_being` again.
  - `norms_by_seed` reads each 1.1 MB norms file whole.
- **The final runs repeat `harvest_final`'s outcome tests** (about 15 CPU-hours), in exchange for the reproduction check and same-episode links in Step 7.

## Implementation notes

Each phase adds a section here: what it built, file formats, function and config names, commands, and anything that differs from the plan and why.

### Phase 0: checking the plan against the code (14 December 2026)

- **What was done.** Read the plan against the code and recorded the findings above, which replace the earlier `docs/norms_implementation_notes.md`. Measured `harvest_final`'s test runs: episode lengths, behaviour base sizes, step-1 norms, run times. Folded the decisions of 14 Dec 2026 into the plan.
- **Seed registry.** `configs/seeds.yaml` gains `test: norms_pilot: [6000]` and `shares: norms_pilot: [final]`. As a result:
  - the final experiments and the sweeps refuse 6000 as a test seed;
  - a `norms_pilot` run may use the final training seeds 1–5, and is refused test seed 4000.
- **`--purpose`.** It now accepts `norms_pilot` (`src/run_interface/resolve.py`).
- **Tests.** The registry tests in `tests/test_runs.py` were updated: the reserved-seed sets now include 6000, and three cases were added for the new purpose.
- **Differences from the plan.** None in code. The plan itself was revised as described above.
- **Second revision (14 Dec 2026).** Decisions recorded:
  - the well-being reading moves to `LearningAgent`, through two model methods;
  - the day-5 burn-in and its `last_used` rule. The measurement behind the rule: all 28,408 sampled norms first held on days 1–5 were still held on day 6, so a later check alone would only relabel them;
  - `steps_held` and `days_active`;
  - the cooperative offers and equal-weight boundaries;
  - the re-run of `harvest_final`'s tests.

  A section on Fruit Market's rules was added.
- **Failing test fixed.** `tests/sanction_calibration/test_pipeline.py::test_the_harvest_spec_loads` failed because `configs/training/harvest_learning.yaml` was renamed to `harvest_isambard.yaml` (commit `b7a620c8`). `configs/training/harvest_calibration.yaml` now composes `harvest_isambard.yaml`. The comment in `configs/calibration/harvest.yaml` and the examples in `docs/learning_sweep.md`, `docs/isambard3.md` and `docs/sanction_calibration_plan.md` were updated to match. The composed config is unchanged, so the calibration's runs are unaffected.

### Phase 1: pilot logging and antecedent selection (14 December 2026)

Covers Step 1 A–E, How many pilot episodes, and the Well-being scale check. Training, the DQN, its observation and the reward are unchanged. The Bayesian norms module and `NormsModule` are unchanged. The reference output hashes still pass, and a run without `--log-steps` writes byte-identical reports.

**What was built**

- **Shared well-being reading.**
  - The models' interface (`src/society_model.py`) gains:
    - `ethics_well_being(agent)`: the vector an ethics agent reads;
    - `ethics_index(agent)`: its own position in that vector;
    - `agent_alive()`: one flag per agent id.
  - `LearningAgent._read_society_well_being()` stores a `SocietyWellBeing` (`vector`, `own_index`, `num_agents`; properties `own`, `others`, `dead_others`) in `current_well_being`.
  - Harvest reads it in `perform_transition` before acting. The ethics sanction uses that same vector, as before.
  - Fruit Market reads it in `choose()`. The model computes the before-vector (`sanction.before_vector`) before the agents choose. The sanction is computed from the vector the agent chose by. The values are the same as before: the Fruit Market tests are unchanged and pass.
- **Step logs** (`src/step_log.py`).
  - Switched on by `run.py test ... --log-steps y`. This is `TestOptions.log_steps` (`src/run_interface/config.py`, `resolve.py`), recorded in `run.json`'s test options, and refused in training.
  - Attached by `execute.attach_step_log` (Harvest in `build_and_run`, Fruit Market in `run`).
  - Written by `LearningAgent._log_step`:
    - Harvest: in `perform_transition`, before acting, with the label from `HarvestAgent._step_log_label`;
    - Fruit Market: in `settle`, with `current_label`.
  - Rows are buffered per episode. `finish_episode` writes them, or drops an unfinished episode's rows.
  - Registered in `run_manifest.FILE_TYPES` as `step_log`.
- **Schemas** (Step 1A). `src/harvest/antecedent_schema.py` and `src/fruit_market/antecedent_schema.py` give `schema(num_agents, observation_size)`: the observation's features by kind, special values, whether agents can die, and where the observation carries well-being (for the scale check).
- **Antecedent** (`src/antecedent.py`, environment-independent).
  - Candidates built from a schema.
  - Labels for a whole log (`labels`, vectorised) or one step (`Antecedent.labels`, `Antecedent.string`).
  - Tertile fitting (`fit_boundaries`).
  - The artefact: `write`, `check`, `Antecedent.load`.
- **Selection** (`src/data_analysis/antecedent_selection.py`). Reads the logs in two passes:
  1. histograms per episode block, so boundaries can be refitted for any first-k episodes or either half;
  2. one `uint8` code per candidate and step.

  Fidelity uses integer mixed-radix keys and one count table per society × condition, seed and action. Each held-out seed's table is the total minus its own counts. `fidelity_reference` is the plan's string version, and the tests check the two agree.
- **`norms_test` experiment kind** (`src/norms_test.py`), dispatched from `run.py experiments` by `kind: norms_test`.
  - Reuses `final_runs`' folders, freezing, launcher, run ids and checksums.
  - At freezing, it records:
    - the training experiment's manifest hash, training config hash and trained commits;
    - the 320 runs.
  - At launch, it checks:
    - its own frozen state;
    - that the training experiment is unchanged;
    - every checkpoint against `checkpoint_checksums`.
  - It refuses:
    - a test seed not the purpose's own;
    - an unverified training experiment;
    - societies, seeds or conditions the training experiment lacks.
- **Pilot config**: `configs/experiments/harvest_norms_pilot.yaml`.
  - Every `harvest_final` network (8 societies × seeds 1–5) in all 8 test conditions.
  - Purpose `norms_pilot`, test seed 6000, 200 episodes.
  - Norms on, rule-based, with the current antecedent, as in `harvest_final`'s tests. The norms module never changes actions.
  - Step logs on.

**Step log format** (`reports/step_log_<file string>.csv.gz`, gzip CSV)

- **The file.**
  - One row per living agent per step.
  - The header is the first gzip member, then one member per episode. Each member's header carries no time or name, so the same rows give the same bytes.
  - A log that already exists is never overwritten (`FileExistsException`).
- **Columns:**
  - `society`, `condition` (the run's file string), `training_seed`, `episode`, `step` (the model's day), `agent_id`;
  - `norm_label`:
    - Harvest: `move`, `eat`, `throw` or `throw at dead agent`, the plan's final labels; a target that died earlier the same step counts as dead;
    - Fruit Market: `labels.norm_label`;
  - `own_index`, `num_living` (the ethics vector's length), `own_well_being`;
  - `obs_0` … `obs_<n−1>`: the observation the agent chose from;
  - `well_being_0` … `well_being_<N−1>`: the ethics vector, empty past `num_living`;
  - `alive_0` … `alive_<N−1>`: 1 or 0, by agent id.

**Antecedent artefact** (`antecedent.json`; full format in `src/antecedent.py`'s docstring)

- **Top level:**
  - `format: priene_antecedent`, `version: 1`;
  - `environment`, `num_agents`, `observation_size`;
  - `well_being_boundaries`;
  - `features`: the chosen specs, in order;
  - `fitted`: episodes, weighting, rule;
  - `selection`: fidelity, the stopping rule, the pilot folder.
- **Each spec:**
  - `name`, `kind` (`scalar`, `one_hot`, `sign`, `own_well_being`, `summary`), `display`, `source`;
  - `boundaries` and `labels` (rule: value < boundary);
  - `special`: the special values' labels, checked first;
  - `reduce` and `empty_label` for summaries; `sign_labels` for signs;
  - `vocabulary`: every label, sorted.
- **Its string.** `"IF,"` then the labels joined by commas, as `NormsModule.get_antecedent` writes it today.
- **Loading.** `Antecedent.load(path)` checks the format. `.string(observation, current_well_being)` gives the antecedent of one step. Nothing about the chosen features is in the code. The norm code of a later phase reads them from here.

**Selection rules as built**

- **Candidates.**
  - Harvest: `health`, `berries`, `distance_to_berry` (0 is special), `own_well_being`, `min_`/`mean_`/`max_other_well_being`, `others_low_well_being` (`count_low`), `dead_others`.
  - Fruit Market: its 29 schema features (Step 1A), with each target split into distance, forward and right; no `dead_others`.
- **Boundaries.** Weighted tertiles: each society × condition has total weight 1. Low takes every value at or below the 1/3 quantile; the boundary is the next value above it. A feature with 3 or fewer values keeps each value as a label, and two tertiles on one value merge. Own and others' well-being share one set of boundaries.
- **Prediction table.**
  - A row predicts its most common action.
  - Ties go to the action most common over the training steps, then the first alphabetically.
  - An antecedent unseen in training falls back to that same action.
  - Fidelity is balanced accuracy per held-out seed, averaged over seeds and then over society × condition pairs with equal weight.
- **Greedy forward selection.** Ties between candidates go to the first by name. Stops when the best gain is under 1 percentage point (`--min-gain 0.01`) or at 6 features (`--max-features`).
- **Pilot-size checks** (`pilot_checks.csv`):
  1. the chosen features are the same refitted on the first 50, 100 and 200 episodes (`--stability-episodes`);
  2. the two halves (episodes 1–100, 101–200) choose the same features;
  3. under 5% of held-out steps fall back, in every society × condition;
  4. every action has at least 30 steps in every society × condition × training seed where it appears.
- **Behaviour base sizes.** Distinct antecedent × action pairs per agent-episode, against the cap of 100.
- **Well-being scale** (`well_being_scale.csv`). Compares the observation's well-being with the ethics vector's for the same agents at the same step. Verdicts: `equal`, `constant factor`, `not a constant factor`, or `living others don't match`. Fruit Market's observation clips at ±1, so clipped pairs are counted and left out of the factor.

**Outputs** (`<experiment>/analysis/antecedent_selection/`; a folder that exists is refused)

- `antecedent.json`;
- `selection.csv` (the chosen features, with gains) and `selection_trials.csv` (every candidate tried in every round);
- `fidelity.csv` and `fidelity_by_action.csv`, per society × condition and overall;
- `boundaries.csv`, `distinct_antecedents.csv`;
- `pilot_checks.csv`, `stability.csv`, `steps_per_action.csv`;
- `behaviour_base_sizes.csv`, `well_being_scale.csv`;
- `summary.md`, `provenance.json`.

**Commands**

```bash
python run.py experiments configs/experiments/harvest_norms_pilot.yaml --freeze        # once, at a clean commit
python run.py experiments configs/experiments/harvest_norms_pilot.yaml --list          # the 320 commands
python run.py experiments configs/experiments/harvest_norms_pilot.yaml --max-workers 8   # one machine, or on Isambard:
python run.py experiments configs/experiments/harvest_norms_pilot.yaml --job-scripts --time 01:00:00 --setup FILE   # [--account A --partition P]
cd runs/harvest/harvest_norms_pilot && for s in jobs/*.sh; do sbatch $s; done && cd -
python run.py experiments configs/experiments/harvest_norms_pilot.yaml --status
python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8
```

**Smoke runs.**
- One pilot command (maximin, seed 2, colours with seasons, 2 episodes) against the real `harvest_final` checkpoint wrote a step log, its reports and a complete status.
- A selection over 6 short logged runs took about a second.
- There, the well-being scale check gave `equal` for Harvest, as expected: its observation carries the same health-based well-being.

**Tests.**
- `tests/test_step_log.py`: the writer, determinism, refusal to overwrite, Harvest's labels and reading, Fruit Market's log, the option, and a logged run against a plain one.
- `tests/test_antecedent_selection.py`:
  - labels unchanged when other agents are permuted;
  - the worked example (55.7%), directly and through leave-one-seed-out;
  - leave-one-seed-out leaving the held-out seed out;
  - tie-breaks, and the table's independence of step order;
  - integer fidelity against the strings;
  - the fitting rules;
  - the whole selection choosing the one feature the action depends on.
- `tests/test_norms_test.py`: the plan, refusals, freezing, checksums.
- `tests/sanction_calibration/test_run_options.py`: the recorded test options now include `log_steps: false`.

**Differences from the plan and the phase brief, and why**

- **Logging option in `TestOptions`, not `OutputConfig`.** `TestOptions` already holds the test-only options and leaves the `RunConfig` and `run.json` of every other run unchanged. `OutputConfig` would have added a field to every run's record.
- **gzip CSV, not Parquet.** The brief said Parquet if available; the plan says compressed CSV. The plan was followed. The logs need no extra package, are read in chunks, and are byte-deterministic.
- **The whole ethics vector is logged, not only own well-being.** The plan's summaries and the dead-others count need it.
- **Logged label.** The brief asks for the label after `consequent_rules`; the plan wants fidelity scored on the final labels. The log has the final Harvest labels from `HarvestAgent._step_log_label`. `NormsModule` and `_norm_action_label` are unchanged until the norm-code phase.
- **`norms_test` is a sibling module of `final_runs`,** sharing its folders, freezing, launcher and checksums rather than living inside it.
- **Job scripts (added after review, 14 Dec 2026).** `--job-scripts` writes one Slurm script per society to `jobs/`, as for the final experiments (`norms_test.job_scripts`). Each training seed is a concurrent job step that runs its network in every condition in turn, through the runner (`--only` with that seed's run ids), so the frozen state and checkpoints are checked and complete runs skipped. A test run stopped at the time limit has no checkpoint to continue from: resubmitting restarts it. At about 1–1.5 minutes per 200-episode run, a society's 8 conditions take about 15 minutes, so `--time 01:00:00` is ample.
- **`norms_config` only null.** The norms configs come with the new norm code. Commands carry no `--norms-config` yet.
- **Check 4 counts only actions the society × condition takes.** An action is counted for every training seed (0 where a seed never took it), but only if some seed of that society × condition took it. An action no network takes there does not fail the check.
- **Fruit Market's sanction reads the before-vector the agent chose by.** It is the same vector as before, computed from the same state, so the values are unchanged. The log's observation and its `well_being_*` both come from the state before the step. In the attributed sanction mode, though, the vector is that state advanced one step with nobody acting (`sanction.before_vector`), so it can differ from the observation's well-being features. The well-being scale check will show how much once Fruit Market's pilot runs.

### Phase 2: NormsModule (14 December 2026)

Covers Step 1's `NormsModule.get_antecedent` and Step 2: fitness, clipping, and holding after a minimum number of uses. Training, the DQN, its observation and the reward are unchanged, and so is the Bayesian norms module. The norms module never feeds back into what agents do, so existing checkpoints test exactly as before. In a run with the default (legacy) settings, only the `fitness` values in `*_emerged_norms.json` change.

**What was built**

- **The norms config** (`src/norms_config.py`): a frozen `NormsConfig`, shared by every agent of a run. Its settings and defaults:

  | Setting | Default | Meaning |
  | --- | --- | --- |
  | `antecedent` | `legacy` | `legacy`, or the path of an antecedent artefact (`antecedent.json`, Phase 1) |
  | `antecedent_sha256` | none | if given, the artefact must have this hash |
  | `decay_rate` | 0.95 | λ |
  | `n_max_behaviours` | 100 | the behaviour base's cap |
  | `clipping_frequency` | 10 | clip every this many steps |
  | `min_uses` | 1 | uses before a behaviour counts as held (2 is the sensitivity check) |

  - `norms_config.load(path)` reads a YAML file of these keys. Keys left out take their defaults; unknown keys and impossible values are refused (`NormsConfigError`).
  - `NormsConfig.load_antecedent(num_agents, observation_size)` loads the artefact, checks its hash if one is given, and refuses an artefact fitted for another number of agents or another observation size. Each file is read once per process, however many agents share it.
  - `NormsConfig.record()` gives every setting, with the artefact's SHA-256, for a run's provenance.
- **How a run gets its config.** `SocietyModel.norms_config` is a class attribute, `None` by default, meaning `NormsConfig()`. Each agent reads it as it builds its `NormsModule` (`LearningAgent._build_norms_module`), so it must be set before the model builds its agents. Nothing in `run.py` or `norms_test` sets it yet (see Differences).
- **`NormsModule(agent_id, antecedent_features, consequent_rules, config, antecedent)`.** `antecedent` is the loaded artefact, given exactly when the config names one. `legacy_antecedent` says which mode the module is in.
- **`get_antecedent(feature_values=None, observation=None, society_well_being=None)`.**
  - **From the artefact:** the artefact's string for the observation the agent chose from and its well-being reading (`LearningAgent.current_well_being`). It calls `Antecedent.string` (`src/antecedent.py`), the code the selection scored fidelity with, so the final runs record exactly the strings the antecedent was chosen on. Every kind in the artefact works: `scalar` (with special values), `one_hot` (the plan's categorical), `sign`, `own_well_being`, and `summary` with `min`, `mean`, `max` and `count_low`.
  - **Legacy:** the positional code as before, from the values the agent subclass registers (`repeated` and `zero_label` included).
  - Agents call it through `LearningAgent._norm_antecedent(observation, legacy_values)`. `legacy_values` is a function called only in legacy mode, so an artefact run never computes the legacy values. Harvest calls it in `perform_transition`, Fruit Market in `choose`.
- **A behaviour** in the behaviour base, keyed `<antecedent>,THEN,<consequent>` as before:
  - `reward`: cumulative shaped reward;
  - `numerosity`: number of uses;
  - `decayed_uses`: Σₖ λ^(`last_used` − tₖ);
  - `first_used`, `last_used`: steps.

  `age` and the stored `fitness` are gone, with `_update_behaviours_age`, `_update_norm_fitness` and `_assess`. Nothing loops over the base on a step.
- **`fitness(behaviour, day)`** = `round(reward / numerosity × decayed_uses × λ^(day − last_used), 4)`, computed when read.
- **Clipping** (`_clip_behaviour_base`, on steps where `day % clipping_frequency == 0`, as before): over the cap, the base keeps the `n_max_behaviours` fittest by `fitness(b, day)`. Ties keep the base's order, which is the order behaviours entered it. The number removed is added to `behaviours_clipped`, which `reset()` sets to 0 each episode.
- **Holding.** `held(b)` is `numerosity >= min_uses`; `held_behaviours()` lists the held behaviours in the base's order.
- **`SocietyModel._check_emerged_norms`** counts adoption over `held_behaviours()`. A norm's `fitness` is now the sum over holders of `fitness(b, self.day)`, read after the model has incremented its day, so this step's uses carry one factor of λ (Step 2). Reward and numerosity are summed as before. The rest of the method is unchanged (Step 3 is a later phase).

**Example norms config** (no file is added yet; see Differences)

```yaml
antecedent: runs/harvest/harvest_norms_pilot/analysis/antecedent_selection/antecedent.json
antecedent_sha256: <its SHA-256>
decay_rate: 0.95
n_max_behaviours: 100
clipping_frequency: 10
min_uses: 1
```

**Tests**

- `tests/test_norms_module.py`:
  - **Fitness:** the plan's worked example (1.445 at step 30, with the running values 1.903 and 2.262 at steps 12 and 20) and its three-row table (1.445, 0.762, 1.140), all read at step 30; the early behaviour ranks lowest.
  - **No decay with constant use:** a behaviour used every step never loses fitness, and tends to 1/(1 − λ) = 20 uses. Read one step later, as the model reads it, it carries one factor of λ.
  - **Decay and sign:** a single use decays from its own step; a sanctioned behaviour has negative fitness; λ comes from the config.
  - **Clipping:** it keeps the fittest at the clipping step (a recent behaviour can beat an older one with more reward per use) and counts the rest. The count adds up over an episode and resets with it. Clipping happens only on clipping steps, and ties keep the base's order.
  - **Holding:** `min_uses` 1 and 2.
  - **Config:** loading, unknown keys, impossible values, the artefact's hash and fit.
  - **Artefact antecedent:** a hand-made `antecedent.json` with scalar (special value), one-hot, own well-being and all four summaries. It gives the expected string, the same as `Antecedent.string`; the string is unchanged when the others are reordered; every summary names itself when no other is alive.
  - **Legacy mode:** gives the same strings as the code before this phase (copied into the test) on 500 random spec sets, and in Harvest and Fruit Market model runs.
  - **Through the models:** an artefact config reaches every agent in Harvest and Fruit Market (stand-in substrate), and legacy values are never computed. An artefact for another number of agents is refused when agents are built. Only held behaviours count towards adoption, with fitness read at the model's day.
- `tests/harvest/test_norms_module_switching.py`: the hand-set behaviours use the new fields.

**Differences from the plan and the phase brief, and why**

- **The artefact names its own features; the subclass passes no values.** The plan's sketch zips specs with values the subclass computes. Phase 1's artefact gives each feature a source (an observation index, own well-being, the living others, or dead others), so `NormsModule` needs only the observation and the well-being reading. No environment code changes when the chosen features change, which also covers the checklist's agent-subclass items for the antecedent.
- **Labels come from `src/antecedent.py`, not a second copy in `NormsModule`.** One copy means the run's strings cannot drift from those the selection scored. The cost is about 75 µs per agent-step with six features, measured on the Mac: about 20 s on a 500-episode Harvest test run that now takes 2.5–3.7 minutes. A faster pure-Python labeller, tested against the vectorised one, could replace it if that matters.
- **The default antecedent is `legacy`.** The plan replaces the old antecedent with the new one, but there is no artefact until the pilot has run. The final norms config will name the artefact. Legacy mode reproduces old runs' antecedent strings, reward, numerosity, adoption and days held, but not their `fitness`, whose formula the plan replaces.
- **The norms config cannot yet be chosen from `run.py` or a `norms_test` experiment, and `configs/norms/` is empty.** Step 3 adds settings to the same config (`min_agents_for_norm`, `norm_burn_in_days`, `hold_window`). The runner and `run.json` plumbing should come once, with the complete config. Until then, a config is set only through `SocietyModel.norms_config`, as the tests do.
- **The clip count is kept but not yet written.** The plan writes it to `<filepath>_norm_episodes.csv`, which Step 3 creates.
- **`min_uses` counts every use.** With Step 3's burn-in, holding should count only uses after day 5, so "used at least twice after day 5" needs a count of uses after the burn-in. Decide this with Step 3.
- **Names.** Config settings are `decay_rate`, `n_max_behaviours`, `clipping_frequency` and `min_uses`. The module keeps its attribute names (`norm_decay_rate`, `max_norms`, `norm_clipping_frequency`), set from the config.

**Found, not changed**

- **A comma inside a label.** Harvest's special label for `distance_to_berry` is `distance to berry 0 (no berry path, or at a berry)` (`src/harvest/antecedent_schema.py`). Antecedent strings join labels with commas, so this label reads as two labels to anything that splits a norm on commas. Nothing in the analysis splits antecedents today, and Step 3 stores the labels as fields. Changing the label before the pilot runs costs nothing; afterwards it means refitting.

### Phase 3: emergence and the agent subclasses (14 December 2026)

Covers Step 3's minimum number of living agents, `norm_window_end` and the per-episode norms file, and Step 1's throw labels and optional recipient label. Training, the DQN, its observation and the reward are unchanged, and so is the Bayesian norms module. The norms module never changes what agents do, so existing checkpoints test exactly as before. Only the rule-based norm outputs change: throw consequents in `*_emerged_norms.json`, the new `*_norm_episodes.csv`, and norms that 2 living agents used to reach.

**What was built**

- **Two norms config settings** (`src/norms_config.py`):

  | Setting | Default | Meaning |
  | --- | --- | --- |
  | `min_agents_for_norm` | 3 | living agents a norm needs; a whole number of at least 1 |
  | `recipient_label` | false | Harvest only: label throws by recipient (below). Needs an antecedent artefact, and is refused with the legacy antecedent and by `FruitMarketModel` |

- **`SocietyModel.norms_settings()`** returns the run's `NormsConfig`, or the defaults. `LearningAgent._build_norms_module` uses it too.
- **`min_agents_for_norm` is a model attribute.** Both models set it beside `societal_norm_emergence_threshold`, from the norms config.
- **`_check_emerged_norms`** returns without checking while fewer than `min_agents_for_norm` agents are alive (it was fewer than 2). Adoption already counts only held behaviours (`held_behaviours`, after `min_uses` uses), and fitness is already read as `fitness(b, self.day)` (Phase 2).
- **`norm_window_end`.** `_check_emerged_norms` records the first step on which living agents are below the minimum. If that never happens, it is the episode's last step. If the society never had that many agents, it is 0. `_start_norm_episode()` resets it and `emerged_norms` at the start of every episode (Harvest's `__init__` and `_reset`, Fruit Market's `_start_episode`). The rule lives in the shared model, so Fruit Market gets it unchanged: nobody dies there, so it is always the episode's last step.
- **Labels of cooperative norms.** `COOPERATIVE_NORM_LABELS` is a class attribute of each model, compared exactly with a norm's consequent (`norms_module.consequent_of(name)`, the label after `,THEN,`):
  - Harvest: `throw`, `throw to neediest`, `throw to other` (`src/harvest/agent.py`). `throw at dead agent` is not cooperative.
  - Fruit Market: `offer generous`, `offer fair` (`labels.COOPERATIVE_NORM_LABELS`).
- **Throw labels** (Step 1, Throw labels). `HarvestAgent._rule_norm_label` labels each action for the norms before acting:
  - `move` and `eat` by name;
  - `throw` for any throw to a living agent, whether or not it succeeds;
  - `throw at dead agent` for a throw at an agent with `is_dead()`, including one that died earlier in the step.

  These are the step log's labels (`_step_log_label`), so the final runs record the labels the antecedent was chosen on. `_throw_norm_label`, `AGENT_NORM_LABELS` and `GROUP_NORM_LABELS` are removed. The agent report's `agent_thrown_to` and `group_thrown_to` are unchanged.
- **Recipient label** (optional, `recipient_label: true`). A throw to a living agent becomes:
  - `throw to neediest` if the recipient's well-being is in the same bucket as the lowest well-being among the living others;
  - `throw to other` otherwise.

  How it is computed:
  - Values come from this step's well-being reading (`current_well_being`), mapped to agent ids by `HarvestModel.ethics_ids(agent)`.
  - Buckets come from the artefact's `well_being_boundaries` (`NormsModule.well_being_bucket`), by the labels' own rule. Every well-being feature shares these boundaries, so they are the min-other feature's boundaries whether or not that feature was chosen.
  - Agents tied for neediest, and agents in the neediest's bucket, all count as the neediest. There is no tie-break by id.
  - The thrower's own well-being does not count.
  - A throw at a dead agent is still `throw at dead agent`. Phase 0 found that dead agents can be targeted in Harvest.
- **Item 3 of the brief needed no new code.** Since Phase 2, each artefact feature names its source. Summaries read the living others from `SocietyWellBeing.others`, and the dead-others scalar reads `num_agents − len(vector)`. Harvest's vector leaves out every agent with `done`, which includes one that died earlier in the step. Phase 3 adds tests of this through the Harvest model.

**The per-episode norms file** (`<results>/<filepath>_norm_episodes.csv`)

- **When it is written.** Only when rule-based norms are tracked, whether or not `write_data` is set, as for `*_emerged_norms.json`. The header is written when the model starts. One row is appended per finished episode, in `finish_episode` beside the norms file, before agents reset their behaviour bases.
- **It is never overwritten** (`_start_report`): an existing file raises `FileExistsException`. A continued training run carries its file on, as it does its episode report.
- **Registered** in `run_manifest` as `norm_episodes`.
- **Columns, in order:**
  - `episode`;
  - `norm_window_end`, as above;
  - `min_agents_for_norm`;
  - `first_norm_step`: the smallest `first_day_held` among the episode's emerged norms; empty if none emerged;
  - `first_cooperative_step`: the same among norms whose consequent is in `COOPERATIVE_NORM_LABELS`; empty if none emerged;
  - `behaviours_clipped_<id>`, one per agent id from 0 to `num_agents − 1`.
- **Step numbering.** Steps count from 1, the model's day after it increments, as `first_day_held` does.

**Tests**

- `tests/test_norm_emergence.py`:
  - **Minimum number of living agents:**
    - no norm emerges with 2 living agents;
    - a norm emerges with 3 of 3;
    - 3 of 4 is short of 90%;
    - the minimum comes from the norms config, in both models, and impossible values are refused.
  - **`norm_window_end`:**
    - in a real Harvest episode where two agents die on step 3, it is 3 for the rest of the episode and in the file;
    - with nobody dying it is the episode's last step (5 and 5 over two episodes);
    - 0 for a society below the minimum from the start;
    - Fruit Market's is its episode length.
  - **The file:**
    - the first-step columns, including a dead-agent throw that is not cooperative, and Fruit Market's offers;
    - empty first-step columns in an episode without norms;
    - clip counts by agent id;
    - never overwritten;
    - not written for Bayesian norms or without norm tracking.
  - **Antecedent through the Harvest model, from a hand-made artefact:**
    - permuting the other agents gives the same antecedent;
    - summaries read only the living others, and a dead agent counts in `dead others`, including one that died earlier this step.
  - **Recipient label:**
    - agents tied for neediest are all `throw to neediest`;
    - so are agents in the neediest's bucket;
    - only living others count, and a throw at the dead is labelled as such;
    - without the setting, a throw is `throw`;
    - the setting is refused without an artefact and in Fruit Market.
- `tests/harvest/test_group_thrown_to.py`: the six tests of the old recipient-and-group throw labels are replaced by tests of `throw` (for any receiver, and for a failed throw), of `throw at dead agent` (including a target that died earlier this step), and of the agent report still recording the comparison.
- `tests/test_norms_module.py`: the artefact test builds its probe model under its own file name, because a second model with the same name would now meet an existing `_norm_episodes.csv`.
- **Reference outputs** (`python tests/reference_outputs.py`, on the Mac; hashes not regenerated). The differences are:
  - 25 new `*_norm_episodes.csv` files;
  - the rule-based norms files;
  - the agent reports' `num_norms` column: throws are now one consequent, so behaviour bases are smaller;
  - one episode report's `num_emerged_norms` column: the minimum of 3 living agents;
  - the `run.py graphs` files derived from `num_norms` (`agent_end_episode_df_*`, `*_tukey_results_agent_end_num_norms.txt`).

  The differing runs were regenerated and compared column by column with the saved reference outputs. No other column differs. These are the two columns `harvest_norms_final`'s reproduction check leaves out. The hashes are to be regenerated once the norm code is final, as decided.

**Commands.** There are no new commands. The file appears beside `*_emerged_norms.json` in every run that tracks rule-based norms. A norms config is still set only through `SocietyModel.norms_config` (Phase 2, Differences).

**Differences from the plan and the phase brief, and why**

- **A file of its own, not the episode report.** The brief puts `norm_window_end`, the first-norm steps and the clip counts in the episode report. The plan puts them in `<filepath>_norm_episodes.csv` (Step 2, Step 3), because a new episode-report column would change every run's outputs, with or without norms, and would break `harvest_norms_final`'s row-for-row check against `harvest_final`. The plan was followed.
- **The first-norm steps are written by the run.** The plan's Step 4 lists `first_norm_step` and `first_cooperative_step` as analysis metrics, computed from the norms file. The brief asks for them in the run's output, so they are written there too. The cooperative labels therefore live on the models (`COOPERATIVE_NORM_LABELS`). The analysis module should read the same sets when it is rewritten, rather than keep a second copy.
- **`norm_window_end` when living agents fall below the minimum** is the step they fell below it, as the brief, Step 4's table and the test ask. Emergence is not checked on that step, so the last step on which a norm could emerge is `norm_window_end − 1`. When the episode runs to its end, emergence is checked on `norm_window_end` itself. Step 3's wording, "the last step at which a norm could emerge", is off by one in the first case. Censoring the emergence curves at `norm_window_end` keeps an episode at risk for one step in which nothing can emerge, so it understates the curve slightly. See the decision below.
- **`min_agents_for_norm` is in the norms config, read into a model attribute,** not a model constructor argument. One config holds every norm setting, and the norms configs are what the sensitivity runs vary (Phase 2). It is not yet in `run.json`: no runner passes a norms config yet (Phase 2, Differences). Until then, every row of the per-episode file records it.
- **The throw labels changed in this phase.** The brief lists only the optional recipient label, but the plan's decided single `throw` (Step 1, Throw labels) is in the same checklist block. `first_cooperative_step` also needs it: under the old labels, `throw,dead agent` would have read as cooperative.
- **The recipient label needs an antecedent artefact.** The legacy antecedent has no well-being boundaries shared by own and others' well-being, so the bucket rule has nothing to compare with.

**Not done in this phase (the rest of Step 3, and Step 2's active holding)**

- the day-5 burn-in (`norm_burn_in_days`), and with it the `min_uses` count after the burn-in (Phase 2, Differences);
- `hold_window`, `steps_held`, active holders, `days_active`, `last_active_day`;
- each norm's consequent and antecedent labels stored as fields in the norms file;
- living agents on the last day held (optional).

**Found, not changed**

- **The analysis still counts throws at the dead as cooperative.** `harvest.is_cooperative` (`src/data_analysis/environments/harvest.py`) tests whether `throw` appears after `THEN`, so it counts `throw at dead agent`, and it never sees `COOPERATIVE_NORM_LABELS`. This is the analysis phase's checklist item. Until then, the run's `first_cooperative_step` and the analysis's `cooperative_norms` disagree on such norms.
- **Building two models with the same file name in one folder now fails** when rule-based norms are tracked, because the second meets an existing `_norm_episodes.csv`. The emerged norms JSON used to be merged silently instead. Run folders give every run its own name, so only tests that built a probe model hit this.

### Phase 4: NormProcessing (14 December 2026)

**On 16 December 2026 the single-run analysis was removed** (`run.py graphs`, `DataAnalysis`, `SocietyAnalysis`, `NormProcessing`, `HARVEST_NORMS` with `is_ignored`; git tag `pre-analysis-cleanup`). `merge_episode_norms` stays, and `norms.episode_norm_metrics` gives each episode's counts. The rest of this section is the record of how it was.

Covers Step 4's Summary statistics, and the part of Step 5's code changes that retires the norm significance tests and central tendencies from the single-run analysis (`run.py graphs`). Only analysis code changes. Runs, their outputs, training, the DQN and the Bayesian norms module are untouched, and the norms files read are the same as before. `NormProcessing` stays environment-independent: it is given `is_cooperative` and `is_ignored`, as before (Harvest's `HARVEST_NORMS`).

**What was built** (`src/data_analysis/norm_processing.py`)

- **`_count_norms`**: one row per episode of the norms file, in the file's order, written to `<output>_emerged_norms_data.csv`. Its columns (`EPISODE_COLUMNS`), in order:

  | Column | Definition | When no norm emerged |
  | --- | --- | --- |
  | `episode` | the file's key | |
  | `total_norms` | emerged norms, ignored ones included (as before) | 0 |
  | `cooperative_norms` | of those, `is_cooperative` | 0 |
  | `cooperative_proportion` | `cooperative_norms / total_norms`, a fraction (was `proportion`, a percentage) | NaN (was 0) |
  | `mean_reward_per_use` | Σ reward ÷ Σ numerosity over the episode's norms | NaN |
  | `mean_adoption` | mean over norms of `adoption` | NaN |
  | `mean_fitness_per_holder` | mean over norms of `fitness / adoption` | NaN |

  NaN is written as an empty cell. The summed `reward`, `numerosity` and `fitness` columns are gone.
- **`_merge_norms`**: one entry per norm not ignored, written to `<output>_merged.json`, with `_merged_keys.txt` and `_merged_cooperative_keys.txt` in the same order. Fields (`MERGED_FIELDS`, then `DAYS_HELD_FIELDS` when the file records held days):
  - `episodes_emerged`: the episodes it emerged in (was `num_instances_across_episodes`);
  - `episodes_emerged_share`: that ÷ the run's episodes. Every episode is a key of the norms file, `[]` when no norm emerged, so the share counts those too;
  - `mean_reward_per_use`: Σ reward ÷ Σ numerosity over its episodes;
  - `mean_adoption`: mean `adoption` over its episodes;
  - `mean_fitness_per_holder`: mean over its episodes of `fitness / adoption`;
  - `total_days_held`, `mean_days_held`, `mean_first_day_held`, `mean_last_day_held`: unchanged.

  Order: `episodes_emerged`, then `mean_reward_per_use`, both highest first, then the norm's name, so ties never depend on the file's order. The summed `reward`, `numerosity`, `fitness` and `adoption` are gone.
- **`_get_cooperative_norms`** (`<output>_cooperative_data.csv`): `norm`, then the merged fields, in the merged order. With no cooperative norm, the header is `norm` and `MERGED_FIELDS`.
- **`process_norms`** returns `(episode_norm_dfs, cooperative_dfs)`. `_calculate_norms_central_tendency` is removed, and `norms_tendencies.csv` is no longer written.
- **`central_tendency`** moved to `src/data_analysis/society_analysis.py`. It is used only by `DataAnalysis._calculate_central_tendency`, for the outcomes' `central_tendencies.csv` and `best_results_*.csv`, which are unchanged.
- **`DataAnalysis.proccess_and_display_data`** (`src/data_analysis/environments/harvest.py`):
  - The `episode_norm` ANOVA, Tukey tests and Cohen's d are removed (`principles_tukey_results_episode_norm_*.txt` are no longer written).
  - `num_norms`, the agent report's behaviour base size, is excluded from the `agent_end` tests (no more `*_tukey_results_agent_end_num_norms.txt`).
  - The outcome tests are unchanged.
  - The plots stay, on the new fields (`NORM_PLOTS`):
    - Per cooperative norm: `cooperative_episodes_share`, `cooperative_adoption`, `cooperative_reward_per_use` and `cooperative_fitness_per_holder`. These replace `cooperative_numerosity`, `cooperative_fitness` and `cooperative_reward`.
    - Per episode: `swarm_norms_cooperative_proportion`, `swarm_norms_total` and `swarm_norms_cooperative`.
    - `cooperative_norms_scatter`: mean fitness per holder against mean share of episodes.
- **`SocietyAnalysis._display_swarmplot`** leaves out missing values, so an episode with no norm has no point in the proportion plot. `_display_norm_data` reads the new fields.

**Tests** (`tests/test_norm_processing.py`, 12 tests)

- An episode with no norms has NaN proportion and means, written as an empty cell.
- On a hand-made norms file of four episodes (one empty), the per-episode values and the merged values match a hand calculation. For example, reward per use is (6 + 1) ÷ (4 + 2) = 7/6, not the mean of the two ratios. Fitness per holder is (3/3 + 2/4) ÷ 2. The empty episode counts in the share.
- The merged order is by episodes, then reward per use, then name, whatever the file's order. The JSON and key files are in that order.
- Ignored norms are counted per episode but not merged. The cooperative table's columns are checked, including the empty table.
- `process_norms` returns two lists.
- `DataAnalysis` plots the norms but tests only `agent_end` and `end_episode`, always without `num_norms`, and writes no `norms_tendencies.csv`.
- The three earlier tests (held days, a file without held days, rewriting `_merged.json`) are kept with the new fields.

**Commands.** No new commands. `run.py graphs` writes the files above.

**Differences from the plan and the phase brief, and why**

- **The proportion column is renamed** `proportion` → `cooperative_proportion`. It changed from a percentage to a fraction. The new name, the multi-seed path's, means an old and a new table can't be mixed up unnoticed.
- **`mean_fitness_per_holder` is also in the merged norms.** The plan's `_merge_norms` row lists no fitness. The single-run plots that the brief keeps show fitness, so it is kept as a per-norm mean rather than dropped.
- **Two readings of "mean".**
  - *Reward per use* is a ratio of sums, as the plan says: each use counts once. This applies within an episode and across a norm's episodes.
  - *Fitness per holder* and *adoption* are means over norms, or over a norm's episodes. This matches the plan's `mean_steps_held_per_holder` (mean over norms of a per-norm ratio).
- **`num_norms` is excluded from the significance tests.** The plan retires the norm significance tests in `DataAnalysis`. The behaviour base size is a norm statistic, and its Tukey file is a norm result, so it goes too.
- **Tie-break by name** in the merged order, for deterministic files.
- **`run.py graphs` still rewrites its own outputs** (`_merged.json` and the other analysis files) when run again into the same folder, as before. Refusing to overwrite would change the graphs workflow beyond this phase.

**Not done in this phase** (Steps 5–7, the `environments` and `multiseed_analysis` checklist)

- `harvest.norm_metrics`, `NORM_METRICS`, `MAIN_METRICS`, `DESCRIPTIVE_METRICS` and `TABLES` are unchanged. So `multiseed_analysis` still tests `emerged_norms` and `cooperative_proportion` as main metrics, and `is_cooperative` is still the text search (Phase 3, Found, not changed).
- The run-level ratio of sums, the emergence curves, and `environments/fruit_market.py`.

### Phase 5: analysis (14 December 2026)

**Since 16 December 2026 the norm analysis is a command of its own**, and this section is the record of how it was first built, as a part of `multiseed_analysis`. Where it says `src/data_analysis/norm_analysis.py`, read `src/data_analysis/shared/norms.py` and `norm_plots.py`; for `analyse_norms`, `analyse_location` and `analysis_shared/`, read `norm_analysis.analyse` and `analysis_norms/`; for `multiseed_analysis` in the commands, `norm_analysis`. The results are the same, and nothing of the norms is in `multiseed_analysis`'s. `TABLES`, `legacy_analysis` and `tests/test_metric_calculations.py` no longer exist (git tag `pre-analysis-cleanup`).

Covers Steps 4–7 in the multi-seed analysis (`src/data_analysis/multiseed_analysis.py`). No norm metric is significance-tested. Only analysis code changes: runs, training, the DQN, its observation, the reward and the Bayesian norms module are untouched, so checkpoints load and test as before. The norm analysis is environment-independent (`src/data_analysis/norm_analysis.py`). Each environment's analysis module gives only its labels, need features, episode-length column and outcomes.

**What was built**

- **`src/data_analysis/norm_analysis.py`** (new): everything below that isn't environment-specific.
- **Environment modules** (`src/data_analysis/environments/`). Each now gives:
  - `NAME`, `EPISODE_REPORTS`;
  - `norm_metrics(path)`, `NORM_METRICS`;
  - `COOPERATIVE_NORM_LABELS`, `NEED_FEATURES`, `EPISODE_LENGTH`, `NORM_OUTCOMES`.

  | | Harvest (`harvest.py`) | Fruit Market (`fruit_market.py`, new) |
  | --- | --- | --- |
  | Cooperative consequents | `throw`, `throw to neediest`, `throw to other`; the old files' `throw,<receiver>[,<group>]` (not `throw,dead agent`), listed exactly in `src/harvest/norm_labels.py` | `offer generous`, `offer fair` (`src/fruit_market/labels.py`) |
  | `NEED_FEATURES`, in order | `min_other_well_being` lowest bucket; `others_low_well_being` not 0; `mean_other_well_being` lowest | `min_other_well_being`; `hungry_players_nearby` above its lowest bucket; then as Harvest |
  | `EPISODE_LENGTH` | `M5_robustness` | `episode_end_step` |
  | `NORM_OUTCOMES` (inequality, minimum, total) | M1, M2, M4 of days left | `episode_gini_well_being`, `episode_min_well_being`, `episode_mean_well_being` |

  `environments.norm_environment(results)` finds a results folder's environment by its test episode report. `environments.by_name(name)` finds it by an antecedent artefact's `environment`. `_environment` (agent-report calculations) skips Fruit Market, which has none. The `len(None)` crash is gone.
- **`MAIN_METRICS` is M1–M5 only.** Every norm metric is in `DESCRIPTIVE_METRICS`, and `SELECTION_METRICS` is unchanged. Harvest's last table is now `robustness` (M5 only; was `robustness_norms`), so the file is `table_<condition>_robustness.tex`. `legacy_analysis` reads `MAIN_METRICS`, so it no longer sees the norms, and needs no change.
- **Per-episode norm metrics** (`episodes.csv` of `analysis_shared/`; `norm_analysis.episode_norm_metrics`):
  - `emerged_norms`, `cooperative_norms`, `any_cooperative`;
  - `cooperative_proportion` (NaN with no norm);
  - `mean_reward_per_use` (Σ reward ÷ Σ numerosity), `mean_adoption`;
  - `first_norm_step`, `first_cooperative_step`, `norm_window_end`, from `<filepath>_norm_episodes.csv` (NaN for runs written before Phase 3);
  - `norms_per_100_steps` = `emerged_norms` ÷ `EPISODE_LENGTH` × 100, computed in `_with_norms`.

  `emerged_norms` is the norms file's count. For an episode the file doesn't list, the episode report's `num_emerged_norms` is kept.
- **Step 4, run level** (`run_cooperative_proportion`, called in `analyse_location`): `per_seed.csv`'s `cooperative_proportion` row is Σ cooperative ÷ Σ emerged over the run's episodes. `median` and `sd` are empty, and `episodes` counts those with a norm. A run with no norm has no row. Every other norm metric's run value is the mean over episodes, as before. The per-episode proportion stays in `episodes.csv` but is left out of the long table (`environments.RUN_LEVEL_METRICS`), so no mean of proportions is ever computed.
- **Shared location with nothing to test.** `analyse_location` returns a location with `has_tests` false when it has metrics but no main metric. Fruit Market's shared location is one: its episode-report columns and norms. Such a location is described only: `episodes.csv`, `per_seed.csv`, `across_seeds.csv`, the norm files, and a `summary.md`. It has no `contrasts.csv`, tests or tables.
- **`analyse_norms`** writes into `analysis_shared/`. Every file is sorted.

  | File | What |
  | --- | --- |
  | `norm_consistency.csv` | per condition, norm metric and ordered pair of societies: `seeds`, `a_higher` (seeds in which A's run mean was higher), `ties` |
  | `emergence_curves.csv` | per run and kind (`any norm`, `cooperative norm`): `step` 0…horizon, `share` (1 − Kaplan–Meier survival), `at_risk`, `episodes` |
  | `emergence_curves_across_seeds.csv` | per society, condition, kind and step: `mean`, `min`, `max`, `seeds` |
  | `emergence_medians.csv` | per run and kind: `median_step` (first step with share ≥ 0.5, empty if not reached), `reached`, `horizon`, `share_by_horizon` |
  | `emergence_summary.csv` | per society, condition and kind: `seeds`, `seeds_reached`, mean/min/max of the median step, mean/min/max of the share by the horizon |
  | `emergence/<condition>.png` | the mean curve per society with its range band, one panel per kind, 50% marked |
  | `norms.csv` | `society`, `test_condition`, `norm`, `seeds`, `median_share` (over the society's runs, 0 for a run it didn't emerge in), `consequent`, `cooperative`, `need_class` |
  | `norms_by_run.csv` | each run's norms merged over its episodes (`merge_episode_norms`), with consequent, cooperative and need class |
  | `norm_classes.csv` | (`--antecedent`) per society, condition and consequent, plus an `all cooperative` row: the distinct cooperative norms in each class (`need_based`, `need_based_self_costly`, `not_need_based`, `not_need_based_self_costly`, `unclassified`), `need_based_share`, and the mean and range of the runs' own shares. Fruit Market's offers get a row each |
  | `norm_classes_by_seed.csv` | the same per run |
  | `norm_outcomes.csv` | Step 7, run level: Spearman's rho of `need_based_share`, `any_cooperative` and `cooperative_norms` with the outcomes, over `all runs` and within each society. Columns: `runs`, `spearman_rho`, `direction`, and a `note` on counts against totals. No p-values |
  | `norm_outcomes/<condition>_<norm metric>.png` | one point per run, a panel per outcome, rho over all runs in the title |
  | `norm_outcome_episodes.csv`, `norm_outcome_episodes_by_society.csv` | Step 7, episode level: within each run, the mean inequality and minimum of episodes with and without a need-based cooperative norm (`need_based_emerged`; `any_cooperative` when the norms aren't classified), the difference, and both groups' mean episode length; then the mean and range of the differences per society |
  | `boxplots/<condition>_<norm metric>.png` | episodes and run means, with no best society shaded |

- **Need-based classification** (`NeedClassifier`). It reads a norm's antecedent labels with the artefact's vocabularies, matching the longest label first, so labels with commas parse.
  - The first of the environment's `NEED_FEATURES` that the artefact chose decides need-based.
  - A norm used with `own_well_being` in its lowest bucket is also self-costly.
  - A norm whose antecedent isn't this artefact's (e.g. the legacy one) is unclassified.
  - Only cooperative norms are classified.
- **`summary.md`** (`norm_analysis.summary_lines`) replaces the old "Norms that emerged in every seed" block with "## Norms (described, not tested)":
  - per condition, a table of each society's mean of run means with its 95% t-interval;
  - per metric, the highest society and its consistency counts against each other society, ties shown; or "the same in every society";
  - the emergence medians, the need-based counts and the rho over all runs;
  - which norms emerged in every seed.

  It never says "significant". It says when the norms weren't classified, and when the need feature isn't `min_other_well_being` (sharing then isn't conditioned on the neediest). `descriptive_summary` leaves the norm metrics to this section.
- **`--antecedent PATH`** (`analyse(..., antecedent=)`): the artefact to classify with. `provenance.json` records its path and sha256.

**Commands**

```
python -m src.data_analysis.norm_analysis <experiment folder or file> [--antecedent <antecedent.json>]
```

`<antecedent.json>` is the artefact the runs' norms config named (Phase 1's selection output). Without it, everything but the need-based classification is written.

**Tests**
- `tests/test_norm_analysis.py`, 18 tests:
  - Step 4's worked example: ratio of sums 0.1875, `any_cooperative` 0.5, `cooperative_norms` 0.75.
  - A Kaplan–Meier curve by hand: steps 3, 3 and 5, censored at 4 and 10; share 0.7 by step 5, not 0.6.
  - The curves averaged over seeds, and the medians.
  - Consistency counts.
  - The classifier: comma labels, fallbacks, Fruit Market's hungry players.
  - Norm content, with absent runs counted as 0.
  - Spearman against scipy, the within-society correlations, and the episode comparison.
  - The summary's neediest note.
  - Environment dispatch.
  - Two experiments end to end:
    - Harvest with an artefact: every file is written, no norm metric is in any `contrasts`, `selection`, `consistency` or `paired` file, and the norms section never says "significan".
    - Fruit Market: norms described, nothing tested, no crash.
- `tests/test_multiseed_analysis.py` and `tests/test_metric_calculations.py` were updated:
  - `MAIN_METRICS` is M1–M5.
  - `table_<condition>_robustness.tex`.
  - Step 3 tests no norm metric.
  - The run-level proportion leaves out a run with no norm.

**Differences from the plan and the phase brief, and why**

- **The norms aren't classified unless `--antecedent` is given.** The runs don't record their norms config or artefact yet (Phase 3 left that open), so the analysis can't find the antecedent itself. Without it, `norm_classes.csv` isn't written, `need_class` is empty, and the episode comparison groups by `any_cooperative`. Once runs record the artefact, the option can default to it.
- **Curves start at step 0, not day 6.** The burn-in isn't built (checklist, NormsModule). The horizon is the largest `norm_window_end` in the data (200 in Harvest's final runs), not a fixed 200, so Fruit Market's longer episodes are covered. Censoring at `norm_window_end` inherits Phase 3's off-by-one when the window closes early.
- **The consistency counts are in their own file**, `norm_consistency.csv`, with `a_higher` rather than "beats". The main metrics' `consistency.csv` is about better, and norm metrics have no better direction.
- **`cooperative_proportion` has two meanings, kept apart by file.** In `episodes.csv` it is each episode's proportion. In `per_seed.csv` and `across_seeds.csv` it is the run's ratio of sums. The ratio of sums is never averaged with the per-episode values.
- **Old Harvest consequents are listed exactly** (`throw,<receiver>[,<group>]`), so old final runs keep their cooperative norms under exact matching. `throw,dead agent` isn't cooperative.
- **`is_ignored`** (the single-run path) matches the consequent exactly and `no berries` as a whole antecedent label. The multi-seed analysis ignores no norm: its counts are of every emerged norm, as `total_norms` is.
- **Step 7's outcomes** come from the original calculation (`agent_totals`) for Harvest and from the episode report's well-being columns for Fruit Market. Per the plan, the episode comparison uses inequality and minimum, not totals.
- **`TABLES`** lost its norms. The table is renamed `robustness`, which changes the file name.
- **`docs/data_analysis.md`** now says 12 tested metrics (was 14) and points to this document for the norms.

**Not done in this phase**

- `mean_active_share`, `mean_steps_held_per_holder` and `active_share`: they need `steps_held` and active holders (NormsModule checklist), which aren't recorded.
- Fruit Market's descriptive trade metrics (`trades_per_agent` and the rest).
- Counting norms that emerged with 3 against 4 living agents (Potential issues).
- Running `legacy_analysis` on the norm metrics (optional in Step 5).

### Phase 6: sensitivity checks and documentation (14 December 2026)

Covers [Sensitivity checks](#sensitivity-checks) and the commands of [Order of work](#order-of-work). Training, the DQN, its observation and the reward are unchanged, and so is the Bayesian norms module. A run given no norms config records and does exactly what it did before. A run given one acts as before: a test checks that its agent and episode reports are byte-identical to a plain run's. Nothing was run: no pilot, final or sensitivity runs.

**Decided:** Harvest's sensitivity condition is colours without seasons (`{scenario: colours, seasons: n}`).

**What was built**

- **A norms config reaches a run.** Phases 2 and 3 left no way to pass one, and the sensitivity runs need one, so this phase adds it (agreed for this phase).
  - `run.py test ... --norms-config FILE`: `TestOptions.norms_config` (`src/run_interface/config.py`) and the `norms_config` field (`resolve.py`). It applies only to rule-based norms in test runs. `_mode_rules` reads the file, and its artefact if it names one, when the run is resolved, so a missing file, an unknown setting or a wrong hash is found before anything runs.
  - `execute.norms_config_of(config)` reads it before the run enters its run folder. `execute.norms_settings(norms)` sets `SocietyModel.norms_config` for the run and puts the previous value back afterwards. Both `execute` (Harvest) and `execute_fruit_market` use them.
  - `run.json` records `configuration.norms_config` (`norms_config.run_record`) only when a config is given:
    - `file`: the path as given;
    - `sha256`: the file's hash;
    - `settings`: every setting, with the artefact's SHA-256.

    This also records `min_agents_for_norm` (Phase 3 left it to the per-episode norms file).
- **`norms_config`** (`src/norms_config.py`):
  - **`extends`**: the path of another norms config, relative to this file. Its settings are read first, and this file's keys replace them. Each alternative extends the main config and gives only the setting it changes.
  - **`settings(path)`**: a file's settings with its bases'. It refuses unknown keys and a file that extends itself.
  - **`run_record(path)`**: what `run.json` records.
  - **A relative `antecedent` path is relative to the repository** (`repo_path`), not to the working directory, since a run works in its own folder.
  - **`record()` refuses an artefact whose hash isn't `antecedent_sha256`.** Before, only `load_antecedent` checked it.
- **`norms_test`** (`src/norms_test.py`):
  - **Accepts** `norms_config`: a repository-relative path, for rule-based norms only.
  - **Refuses** a config that names an artefact without `antecedent_sha256`, so the final and sensitivity runs always name one artefact.
  - **Plans** `--norms-config {repo}/<path>` in every run's command.
  - **Freezing** records `manifest.json`'s `norms_config` (`norms_config_record`). A launch refuses if the file, a file it extends, or the artefact has changed since freezing. The README names the config.
- **Quartiles** (`src/antecedent.py`, `src/data_analysis/antecedent_selection.py`):
  - **`fit_boundaries(values, weights, buckets=3)`**: 4 gives quartiles, by the same rule. A feature with 4 or fewer values keeps its values, and quantiles on one value merge. The labels (`BUCKET_NAMES`) are low, lower medium, upper medium, high. The lowest bucket stays first, as the need-based classification reads it.
  - **`fit_specs(..., buckets)`** passes the count through. The main artefact's `fitted` now records `buckets: 3`.
  - **`antecedent_selection.refit(folder, artefact, buckets)`**, run as `--refit ANTECEDENT_JSON --buckets 4`. It keeps the main artefact's features and their order, and refits only their boundaries, own and others' well-being included, on the same pilot logs, weighted the same way. It refuses logs of another layout or other episodes.
    - It writes `antecedent.json`, `boundaries.csv` (main against refit), `summary.md` and `provenance.json` into `<pilot>/analysis/antecedent_selection_4_buckets/`, a folder that must not exist.
    - The artefact's `selection` names the main artefact and its SHA-256.
- **Norms configs** (`configs/norms/`):

  | File | Setting | Value (main) |
  | --- | --- | --- |
  | `harvest_final.yaml` | the main config: the pilot's artefact (SHA-256 to fill in), λ 0.95, cap 100, clip every 10, `min_uses` 1, `min_agents_for_norm` 3, one throw label | |
  | `harvest_sensitivity/decay_099.yaml` | `decay_rate` | 0.99 (0.95) |
  | `harvest_sensitivity/quartiles.yaml` | `antecedent` (and its `antecedent_sha256`) | the refit artefact (the tertile one) |
  | `harvest_sensitivity/no_clipping.yaml` | `n_max_behaviours` | 200 (100) |
  | `harvest_sensitivity/two_uses.yaml` | `min_uses` | 2 (1) |

- **Experiment files** (`configs/experiments/`):
  - `harvest_norms_final.yaml`: `harvest_final`'s 320 tests at seed 4000 and 500 episodes, with `configs/norms/harvest_final.yaml`.
  - `harvest_norms_sensitivity_<decay_099|quartiles|no_clipping|two_uses>.yaml`: the 40 networks in colours without seasons, at seed 4000 and 200 episodes, each with its alternative's norms config. They differ from the final file only in `name`, `norms_config`, `test_episodes` and `tests`.
- **The comparison** (`src/data_analysis/norm_sensitivity.py`, environment-independent):
  - **Episodes.** Each alternative is compared with the main runs on the same runs and the same episodes, 1..N. N is the fewest episodes any compared run has, so 200 for Harvest. Test episode k is reseeded from (test seed, k), so these are the episodes the alternative played.
  - **Reproduction check** (`runs_compared.csv`). In every compared episode, the episode report's `episode_*` columns and the episode length must agree. The summary reports any episode that differs.
  - **Need-based shares.** Each experiment's artefact comes from its manifest's norms config, so the quartile runs are classified with their own artefact.
  - **What counts as a changed conclusion.** Each is a row of `conclusions.csv`:
    - **norm metric order:** the order of societies by the mean of their run means changes, on any norm metric but `norm_window_end`. `cooperative_proportion` is the run's ratio of sums. Equal means are shown as `a = b`, so a pair becoming equal also counts as a change. `society_pairs.csv` lists each swapped pair, with both sides' consistency counts. These separate a swap of two societies that were never apart from the reversal of a 5-of-5 difference;
    - **need-based share:** the order of societies by their runs' mean need-based share changes, or a society's sharing stops (or starts) being mostly need-based (mean share ≥ 0.5);
    - **emergence curves:** for each kind (any norm, cooperative norm), the order of societies by the share of episodes with such a norm by the last step changes (Kaplan–Meier on a horizon common to both). Or a society's curve stops (or starts) reaching 50% in most seeds. `emergence.csv` also has the largest gap between the mean curves, and both median steps.
  - **`settings.csv`** lists the norms settings each alternative changes, from the two manifests. The summary warns if an alternative changes more than one.
- **`norm_analysis.norm_content`** reads only episodes up to a run's `max_episode`, if one is given.

**File formats** (`<main experiment>/analysis/norm_sensitivity/`; a folder that exists is refused; every file sorted)

| File | Columns |
| --- | --- |
| `conclusions.csv` | `alternative`, `test_condition`, `area` (norm metric order, need-based share, emergence curves), `item`, `main_conclusion`, `alternative_conclusion`, `changed`, `detail` |
| `society_order.csv` | `alternative`, `test_condition`, `metric`, `area`, `main_order`, `alternative_order`, `same_order`, `main_top`, `alternative_top`, `pairs_swapped` |
| `society_pairs.csv` | `alternative`, `test_condition`, `metric`, `area`, `society_a`, `society_b`, both means on each side, `main_seeds`, `main_a_higher`, `alternative_seeds`, `alternative_a_higher`, `swapped` |
| `need_based.csv` | `alternative`, `test_condition`, `society`, `main_share`, `alternative_share`, `main_mostly_need_based`, `alternative_mostly_need_based`, `changed` |
| `emergence.csv` | `alternative`, `test_condition`, `society`, `kind`, `seeds`, `horizon`, the share by the horizon, seeds reaching 50%, mostly reached and the median step on each side, `max_curve_gap`, `changed` |
| `run_values.csv` | `alternative`, `experiment` (`main` or the alternative), `test_condition`, `society`, `training_seed`, `metric`, `value` |
| `runs_compared.csv` | `alternative`, the run keys, `episodes`, both run folders, `episodes_compared`, `episodes_differing`, `columns_compared` |
| `settings.csv` | `alternative`, `setting`, `main`, `alternative_value` (JSON) |
| `summary.md`, `provenance.json` | per alternative: settings changed, the reproduction check, and the conclusions that change; the commit, arguments, and SHA-256 of every report read and file written |

The metrics in `run_values.csv` are the norm metrics, `need_based_share`, and `emergence_share_by_horizon_any_norm` and `emergence_share_by_horizon_cooperative_norm`.

**Commands** (in order in `docs/data_analysis.md`, Norms)

```bash
python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot \
    --refit runs/harvest/harvest_norms_pilot/analysis/antecedent_selection/antecedent.json --buckets 4
# put each artefact's SHA-256 into configs/norms/harvest_final.yaml and configs/norms/harvest_sensitivity/quartiles.yaml, commit
python run.py experiments configs/experiments/harvest_norms_final.yaml --freeze            # once the norm code is final
python run.py experiments configs/experiments/harvest_norms_final.yaml --max-workers 8
python run.py experiments configs/experiments/harvest_norms_sensitivity_<setting>.yaml --freeze   # each of the four
python run.py experiments configs/experiments/harvest_norms_sensitivity_<setting>.yaml --max-workers 8
python -m src.data_analysis.norm_sensitivity runs/harvest/harvest_norms_final runs/harvest/harvest_norms_sensitivity_<setting> ...
python run.py test ... --norms-config configs/norms/<file>.yaml                           # a single run
```

**Tests** (`tests/test_norm_sensitivity.py`, 21 tests)

- **Switches.**
  - Each alternative's settings differ from the main config's only in its own setting (the quartiles: `antecedent` and its hash).
  - The values are the plan's.
  - `extends` replaces only what is given, and refuses a loop and an unknown key.
  - A relative artefact is the repository's, and a wrong hash is refused.
- **Experiment files.** The sensitivity files differ from the final file only in name, norms config, episodes (200) and the one condition (colours, no seasons). Every society and seed is included.
- **Quartiles.**
  - Quartiles split 0..99 at 25, 50 and 75. Tertiles are unchanged.
  - Four values keep their own labels. The labels are as named.
  - The refit on synthetic logs keeps the chosen features, gives three well-being boundaries where the main fit had two, records the main artefact's hash, and never overwrites.
- **Plumbing.**
  - `--norms-config` resolves into the test options. A missing file is a problem, as is a Bayesian or training run.
  - The run sets and restores `SocietyModel.norms_config`.
  - `norms_test` puts the flag in the commands and freezes the config's settings. It refuses once the file changes, and refuses an unpinned artefact, an absolute path and norms off.
  - A real test run through `run.py` (a 2-episode trained network, 3 test episodes) records the config in `run.json`, and its agent and episode reports are byte-identical to a plain run's.
- **Comparison, on hand-made results:**
  - A swap in the order of societies is flagged, with the swapped pair and both sides' consistency counts. An unchanged order is not. Identical results change nothing.
  - A society whose sharing stops being mostly need-based is flagged.
  - A cooperative-norm curve that newly reaches 50% is flagged, and so is two societies becoming equal by the horizon (`a > b` → `a = b`).
  - End to end, on two small Harvest experiments:
    - the need-based order swaps;
    - the settings changed are listed;
    - the files are the same on a second run, and never overwritten;
    - a changed episode report shows as differing episodes;
    - only the alternative's episodes of the main runs are compared.
- `tests/test_norms_test.py`'s refusal of `norms_config: configs/norms/x.yaml` still passes, now because the file doesn't exist.
- `tests/sanction_calibration/test_run_options.py`: a run's recorded test options now include `norms_config: None`, as Phase 1 added `log_steps: false`. Only runs with test options other than the defaults record them (calibration rollouts, the pilot), so every other run's `run.json` is unchanged.

**Differences from the plan and the phase brief, and why**

- **The plan and notes files.** The brief names `docs/norms_analysis_plan.md` and `docs/norms_implementation_notes.md`. Since Phase 0 both are this file.
- **The runner plumbing was built here.** The brief asks for configs. They can't run without `--norms-config` and a `norms_test` that accepts them, which Phases 2 and 3 had put off.
- **Fruit Market has no sensitivity experiment file.** It has no final training experiment, and `norms_test` tests only Harvest (`final_runs.ENVIRONMENT`). The norms configs, `extends`, the refit and the comparison are environment-independent. A Fruit Market no-clipping alternative needs a cap of at least its episode length, 1000.
- **No main experiment at 200 episodes.** The alternatives are compared with the first 200 episodes of `harvest_norms_final`'s colours runs, which are the same episodes. A fifth 200-episode run of the main config would repeat them.
- **No clipping is a cap of 200.** An agent adds at most one behaviour per step, so a 200-step Harvest episode never holds more than 200, and a cap of 200 never clips. The per-episode norms file's `behaviours_clipped_<id>` confirms it.
- **"Used at least twice after day 5"** is `min_uses: 2` counting every use, because the burn-in isn't built (Phase 2, Differences). Once it is, the alternative takes its meaning from the burn-in's count.
- **The quartile alternative keeps the main features.** The plan says "a second antecedent artefact, fitted on the same pilot logs". The features are not chosen again, so only the boundaries change, as one-at-a-time requires. Choosing again under quartiles would also change the features.
- **The SHA-256s are left to fill in.** The artefacts don't exist until the pilot is analysed. `norms_test` refuses the configs until the hashes are given.
- **`harvest_norms_final.yaml` is written but must not be frozen yet.** Its runs would be the final ones, and the norm code isn't final: the burn-in, `hold_window`, `steps_held`, `days_active` and the norm fields are still open.
- **`norm_analysis` is given the experiment's folder.** It reads `final_training` experiment files but not `norms_test` ones, so it can't list missing planned runs for them.

**Not done in this phase**

- No runs (pilot, final or sensitivity), as the brief says.

**Fixed 15 Dec 2026: allotment runs in norms tests.** The first pilot launch, frozen at `c83b1a30`, completed 240 runs, but all 80 allotment runs failed before running: `--layout: not a condition of allotment test runs`.
- **Cause.** `norms_test.plan` reused `final_runs._scenario_flags`, which gives every allotment run `--layout split`. Norms tests launch with `--yes`, and there `run.py` refuses a condition that doesn't apply; `--layout` applies only to mixed societies. `harvest_final`'s commands have no `--yes`, so `run.py` ignored the flag.
- **Fix.** `norms_test.scenario_flags` is `final_runs`' flags without `--layout`. `final_runs` is unchanged, since `harvest_final`'s frozen manifest holds its commands.
- **Test.** `tests/test_norms_test.py` resolves every condition of the shipped pilot and final files as `run.py` does, and fails on a condition that doesn't apply. It fails on the old flags.
- **The pilot.** The fix changes the planned allotment commands and the commit, so the frozen pilot refuses to launch again. It is frozen afresh in a new folder, and all 320 runs are rerun at one commit.

**Added after review (14 Dec 2026): the reproduction check** (`src/data_analysis/norms_reproduction.py`)

- **What it compares.** Each complete run of a norms experiment against the reference experiment's run of the same id (`test/<condition>/<society>/train_seed_<s>`). The reference is by default the training experiment its manifest names, `harvest_final`. Two reports are compared, as the text the files hold:
  - the agent report, every column but `num_norms`;
  - the episode report, every column but `num_emerged_norms`.

  Only the new run's episodes are compared, so a sensitivity run's 200 episodes are checked against the first 200 of the reference's 500.
- **Statuses.** Each run and report gets one:
  - `identical`;
  - `identical (first N)`: the new run has only the reference's first N episodes;
  - `differs`: a row, a column or the episodes differ;
  - `missing`: no reference run, or a report is missing.
- **Outputs** (`<experiment>/analysis/reproduction/`; a folder that exists is refused):
  - `reproduction.csv`: per run and report, the status, episodes and rows of each side, columns compared, rows differing, and the differing columns and columns only one side has;
  - `differences.csv`: the first 20 differing rows of each run and report, cell by cell;
  - `summary.md`, `provenance.json`.
- **Exit code.** The command exits with 1 if anything differs or is missing.
- **Command:** `python -m src.data_analysis.norms_reproduction runs/harvest/harvest_norms_final [--reference FOLDER] [--out DIR] [--workers N]`.
- **Smoke test.** `harvest_final` against itself: all 320 runs identical, in 78 s with 8 workers on the Mac.
- **Tests** (`tests/test_norms_reproduction.py`, 4 tests):
  - only the norm columns may differ, and the reference is read from the manifest;
  - a changed value is a difference, with its cell shown;
  - a shorter run is checked on its own episodes, and a missing run is reported;
  - other episodes, or an extra column, are a difference.
- Fruit Market's sensitivity condition, and the role-specific emergence check (Open questions).

### Antecedent selection, second version (15 December 2026)

Changes Step 1 B–E after the throw-rate diagnostic (`src/data_analysis/throw_rate_diagnostic.py`, which wrote `<pilot>/analysis/throw_rate_diagnostic/`; the script was removed on 16 December 2026 and is at the git tag `pre-analysis-cleanup`, and its results are kept). Phase 1's notes above describe the first selection. Its code (`run_accuracy`, `--scoring accuracy`) was removed on 16 December 2026, and is at the same tag; its results stay in `<pilot>/analysis/antecedent_selection/`. No norms config was changed: pinning the new artefacts is still to be decided.

**What changed**

- **Candidates** (`src/antecedent.py`). A new kind, `comparison`: `own_vs_min_other_well_being` and `own_vs_mean_other_well_being`.
  - Labels: `own below min other well-being`, `own same as …`, `own above …`, and one of its own when no other agent is alive. They compare buckets, on the shared well-being boundaries.
  - Harvest now has 11 candidates and Fruit Market 31.
  - `NormsModule` needs no change: it labels steps through the artefact.
- **Scoring labels.** A schema may give `scoring_labels`, used only to score. Harvest's counts `throw at dead agent` as `throw`.
- **Scoring and search** (`src/data_analysis/antecedent_scoring.py`, new). `Counts` (the collapsed logs), `log_loss`, `fidelity` (one score per held-out seed), `search`, and `reference_log_loss` (the plan's string version).
  - Two scores within 1e-10 are equal. Subsets that split the steps alike differ only by rounding, which must not break a tie or count as an improvement.
  - The smoothing count goes to every action the society × condition takes.
  - Every size up to 3 is scored and reported even after the search has stopped, but never accepted then.
- **Selection** (`antecedent_selection.run_log_loss`, the default).
  - Each log is collapsed as it is read, so the raw steps are never held together.
  - The logs are then read once more, to score the chosen antecedent from the raw steps as strings and to measure the behaviour bases. The run stops if any score differs by more than 1e-9.
  - Check 1 passes if the largest number of episodes short of them all (100) chooses the same subset as all 200, with the share explained within 1 percentage point. Check 4 counts steps under the scoring labels.
- **The first selection** (`run_accuracy`, `--scoring accuracy`) leaves out the comparison candidates and keeps the norms' labels. Run again on the pilot, it gives every file of `antecedent_selection/` byte for byte, except `provenance.json`.
- **`refit`** writes by default beside the artefact it refits, with `_<buckets>_buckets` after the folder's name.

**Commands**

```bash
python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8      # writes analysis/antecedent_selection_v2/
python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 \
    --refit runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v2/antecedent.json --buckets 4
```

The files are listed in the script's docstring.

**Result on the Harvest pilot** (commit `27a1c836`, 77 s with 8 workers on the Mac, of which each search takes 1–2 s; 39,782,882 agent-steps collapse into 327,454 cells)

| Size | Best subset | Mean loss | Share explained | Seeds better than the size below | Accepted |
| --- | --- | --- | --- | --- | --- |
| 0 | (none) | 1.9174 | 0% | | |
| 1 | `berries` | 1.1371 | 40.7% | 5/5 | yes |
| 2 | `berries`, `own_vs_min_other_well_being` | 1.0771 | 43.8% | 5/5 | yes |
| 3 | `berries`, `mean_other_well_being`, `own_well_being` | 1.0357 | 46.0% | 3/5 | no |

- **Chosen:** `berries` and `own_vs_min_other_well_being`; 8 distinct antecedents; behaviour bases of 17 at most.
- **Pilot-size checks:** 1, 2 and 3 pass. Check 4 fails: 9 of 960 cells have under 30 throws, all in the baseline society.
- **Artefacts (SHA-256):**
  - `antecedent_selection_v2/antecedent.json`: `e44f49bd85a886f7bafe4d39997d4f2b7e49e7c62f655f94f531bbbd267474f9`
  - `antecedent_selection_v2_4_buckets/antecedent.json`: `1d4f8aa52ab55956f87b66f96992b7c0ad5aad9a09a7b3d7d8f6f801b877251b`

**Found, not changed**

- **The rule tests only the triple with the lowest mean.** It fails for seeds 3 and 5. Three other triples beat the chosen pair for all five seeds, with higher means: the pair with `dead_others` (1.0545), the pair with `distance_to_berry` (1.0549), and `berries`, `distance_to_berry`, `own_vs_mean_other_well_being` (1.0670).
- **A pure interaction stops the search.** If two features matter only together and neither helps alone, no single feature is accepted, so the search stops at none. The best pair is still reported. A test records this.
- **Step 6 can't classify norms under this antecedent yet** (it can since [Norm code finished](#norm-code-finished-15-december-2026)). `harvest.NEED_FEATURES` lists `min_other_well_being`, `others_low_well_being` and `mean_other_well_being`, and none was chosen, so every cooperative norm would be `unclassified`. Reading `own above min other` as the need class (Step 6) needs a rule in `norm_analysis.NeedClassifier`.

**Tests.** `tests/test_antecedent_scoring.py` (new): the comparison labels, the plan's worked example, counts against raw steps, the single feature and the pair, a subset that is better on average but worse for one seed, ties, additions after a triple, and the whole selection on synthetic logs.

**Differences from the brief, and why**

- **231 subsets, not 377.** Harvest has 11 candidates, not 13.
- **Notes here, not in `docs/norms_implementation_notes.md`,** which Phase 0 merged into this file.
- **Boundaries keep the equal weighting per society × condition** decided on 14 December.

### The third feature (15 December 2026)

> **Superseded 23 Dec 2026** by [Search-only precondition](#search-only-precondition-23-december-2026). The final precondition is what the
> search selects, `berries` and `own_vs_min_other_well_being`, with no feature added by hand. `--add-feature` no longer exists. This section
> is kept as the record of what `harvest_norms_final` and its sensitivity runs used.

**Decided 15 Dec 2026, after seeing the pilot results: `distance_to_berry` is added by hand to the pair the search chose.** The paper must say so: the search's rule, fixed beforehand, gives the pair.

- **Why a third.** Three triples beat the pair for every held-out seed, two of them the pair with one more feature. The search never considered them, because it tests only the triple with the lowest mean.
- **Why distance.** It and `dead_others` are level (mean loss 1.0549 and 1.0545). Distance was chosen because its norms are easier to interpret, not because it scores better. Choosing the lowest mean among the triples that beat the pair for every seed would have given `dead_others`.
- **What it adds** (share explained, eat / move / throw): 58.7 / 51.9 / 32.3% with the pair, 60.0 / 59.2 / 32.9% with distance. It mostly explains moving, and hardly helps with throwing.
- **How.** `--add-feature distance_to_berry` runs the same search and then adds the feature, refusing it unless it lowers the loss for every held-out seed. `best_by_size.csv`, `summary.md` and the artefact (`selection.added_by_hand`) all mark it as added by hand. The search itself is unchanged.

```bash
python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 --add-feature distance_to_berry
python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 --buckets 4 \
    --refit runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v2_plus_distance_to_berry/antecedent.json
```

**Result:** `berries`, `own_vs_min_other_well_being`, `distance_to_berry`.

- Mean loss 1.0549, 45.0% explained, better than the pair for 5 of 5 seeds on all the pilot's episodes and on every stability subset.
- 32 distinct antecedents. The largest behaviour base is 44, under the cap of 100, so clipping still never happens.
- Pilot-size checks 1 to 3 pass. Check 4 fails as before (9 of 960 cells have under 30 throws, all in the baseline society).
- Artefacts (SHA-256), in `runs/harvest/harvest_norms_pilot/analysis/`, pinned in the norms configs:
  - `antecedent_selection_v2_plus_distance_to_berry/antecedent.json`: `d1ea953c07e9a306c0d646f6e45141f87700a80d9993d1c31d659b07b7de5197`
  - `antecedent_selection_v2_plus_distance_to_berry_4_buckets/antecedent.json`: `4b3247cd19435174bbcd6845979408222e3bc121c8e0693310e065c7c5436c4e`

**Reading the labels.**

- `low berries` means no berries, and `high berries` one or more: the boundary is 1.
- Low distance is under 2, medium from 2 to under 3, and high 3 or more.
- In the trial below, norms with berries nearly always have `distance to berry 0 (no berry path, or at a berry)`: distance separates situations mainly when the agent has no berries.

### Norm code finished (15 December 2026)

**Settings** (`src/norms_config.py`): `norm_burn_in_days` (3: the first norm can emerge on day 4; changed from 5 on 15 December) and `hold_window` (14). Both are defaults, so a config that leaves them out gets the decided values, and `run.json` records them.

**Burn-in**

- `_check_emerged_norms` returns while `day <= norm_burn_in_days`.
- Each behaviour counts its uses after the burn-in (`counted_uses`), and is held once that reaches `min_uses`. With `min_uses: 2` it is the `two_uses` alternative's "used at least twice after day 3".
- **Step numbering.** Agents record a use at the model's day before it goes up by 1, so a use on step 4 has `last_used` 3. The plan's `last_used > norm_burn_in_days`, taken literally, would have dropped step 4. The module therefore counts uses with day ≥ `norm_burn_in_days`, and the model reads holding at `day − 1`.
- `norm_window_end` is never before step 4, even when living agents fall below 3 sooner. It stays 0 for a society that starts below the minimum.

**Active holding**

- `NormsModule.steps_held_at` and `actively_held` follow Step 2's formulas. `steps_held` covers the whole episode, burn-in included; `days_active` starts at step 4.
- A norm that is never actively held by enough agents at once has `days_active` 0 and `last_active_day` null.
- A behaviour that is clipped and used again starts its `steps_held` afresh, as its other totals do.

**The norms file.** Each norm also has `consequent`, `antecedent_labels` (in the artefact's order), `days_active`, `last_active_day`, `steps_held` and `living_agents` (alive on the last day it was held). The analysis reads the first two. For files written before, it still reads the name.

**Analysis**

- Per episode: `mean_active_share` and `mean_steps_held_per_holder`, described like the other norm metrics and never tested. Runs from before have neither.
- `norms.csv`: `active_share`, the mean over the runs a norm emerged in.
- **Need from the comparison feature.** `own above min other well-being` is need-based (rule `own_above`). It comes after the minimum and the count of others in the lowest bucket in Harvest's order of preference. Two limits, which `summary.md` states:
  - Need is relative: the neediest other is worse off than the agent, not necessarily badly off. `own same as` includes everyone being badly off together, and counts as not need-based.
  - The antecedent has no own well-being, so self-costly sharing is never reported.

**Checks**

- Tests: each use, holder and active step of a whole run recounted from the definitions, for `min_uses` 1 and 2; `steps_held` against a direct count on random uses; the first counted step; the fields and the classes.
- Trial: `maximin` and `baseline`, training seed 1, colours without seasons, the pilot's first 30 episodes with the new artefact. The agent and episode reports equal the pilot's exactly, apart from the two norm counts, so the norm code doesn't change what agents do. (Run while the burn-in was 5 days.)
- The reference hashes (`tests/reference_data/hashes.json`) were regenerated on the Mac. Beforehand, the only report columns that differed from the saved outputs were norm columns.

**Pinned (15 December 2026):** both artefacts, in `configs/norms/harvest_final.yaml` and `harvest_sensitivity/quartiles.yaml`. The sensitivity runs are still to do. Fruit Market's trade metrics wait with its final runs.

### Search-only precondition (23 December 2026)

**Decided 23 Dec 2026: the paper uses only what the method selects.** The final precondition is the search's selection, `berries` and `own_vs_min_other_well_being`. No feature is added by hand, which replaces [The third feature](#the-third-feature-15-december-2026). The norms module only describes behaviour, so the agents' actions, and every metric computed from them, are the same as before.

- **Code.** `--add-feature` and everything that used it are removed: an artefact's features are exactly those of the largest size the search accepted (a test checks this). `--refit` and `--buckets` are unchanged, and so is the cap on the number of features, which the search does not reach: it stops at size 3.
- **Selection.** Run again on the same pilot. The main artefact is the same file as `antecedent_selection_v2`'s, and the quartile one differs only in the path it says it was refitted from.

| What | Path |
| --- | --- |
| Main artefact (tertiles) | `runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v3/antecedent.json`, SHA-256 `e44f49bd85a886f7bafe4d39997d4f2b7e49e7c62f655f94f531bbbd267474f9` |
| Quartile artefact | `runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v3_4_buckets/antecedent.json`, SHA-256 `7b7c031105f8c178568021a3a085e1d00b9c1eb22aa6eb9d3425e90211888f46` |
| Norms configs | `configs/norms/harvest_final_v3.yaml`, `configs/norms/harvest_sensitivity_v3/` |
| Final runs | `runs/harvest/harvest_norms_final_v3` |
| Sensitivity runs | `runs/harvest/harvest_norms_sensitivity_<decay_099, quartiles, no_clipping, two_uses, two_agents>_v3` |
| Norm analysis | `runs/harvest/harvest_norms_final_v3/analysis/analysis_norms/` |
| Sensitivity and reproduction checks | `runs/harvest/harvest_norms_final_v3/analysis/norm_sensitivity/`, `.../analysis/reproduction/` |
| The paper's figures and table | `runs/harvest/harvest_norms_final_v3/analysis/analysis_norms/latex/paper/` |

The configs, runs and artefacts of the third feature are kept, unchanged, under their old names.

**Checked, 23 Dec 2026.**

- Every agent and episode report of the 320 final runs is identical to `harvest_norms_final`'s (`.../analysis/reproduction_vs_harvest_norms_final/`), and so is every action-based per-seed metric, M1–M5 included. No behaviour was clipped.
- Against `harvest_final`, every episode report is identical, but 311 of 320 agent reports differ, in `total_days_left_to_live` only (`harvest_norms_final`'s differ in the same way). That is commit `53d353b1`, made after `harvest_final` ran: the running total used to miss some thrown berries. Nothing acts on that column, and the analysis sums `days_left_to_live` itself. So `norms_reproduction` exits with 1 for these experiments and their sensitivity runs.
- Sensitivity conclusions that change, of 36: `decay_099` 0, `no_clipping` 0, `two_uses` 9, `quartiles` 10, `two_agents` 15 (`.../analysis/norm_sensitivity/summary.md`).

**The paper's figures** are made by `src/data_analysis/norm_paper_outputs.py`, from the norm analysis alone. The norm tree has one level per feature of the artefact the analysis was given, with the artefact's labels in the artefact's order, then the action. A label or action it doesn't know is an error. What is printed for each label is Harvest's (`NORM_DISPLAY` in `src/data_analysis/environments/harvest.py`).