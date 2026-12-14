# PriENE norms analysis: implementation notes

What each phase of the norms analysis plan (`docs/norms_analysis.md`) built: file formats, function and config names, commands, and
where the code differs from the plan and why. Later phases rely on this file for anything an earlier phase built.

## Phase 0: findings

14 December 2026. I checked the plan against the code at commit `b7a620c8` and changed no code. Line numbers are for that commit.

### 1. Where the plan does not match the code

**Files and names**

- The plan's file is `docs/norms_analysis.md`. The phase prompts call it `docs/norms_analysis_plan.md`, which does not exist.
- The plan says the wellbeing calculation is "the ethics module's (`get_society_well_being`)". `get_society_well_being` is a method of
  the model, not of `EthicsModule`: `HarvestModel.get_society_well_being` (`src/harvest/model.py:221`) and
  `FruitMarketModel.get_society_well_being` (`src/fruit_market/model.py:133`). `EthicsModule` only rounds the vector it is given
  (`src/agent/modules/ethics_module.py:54`) and compares it.
- `environments.norm_report_metrics` is the dispatcher (`src/data_analysis/environments/__init__.py:75`). Harvest's function is
  `harvest.norm_metrics` (`src/data_analysis/environments/harvest.py:336`). The Step 5 changes belong in `harvest.norm_metrics`.
- The plan writes the cooperative consequent as `share`. The code writes it as `throw`. `HarvestAgent._throw_norm_label` (`src/harvest/agent.py:370`)
  produces labels such as `throw,worse off agent,same group`, and `harvest.is_cooperative` (`harvest.py:328`) tests for `throw` after `THEN`.
- `n_max_behaviours` is `NormsModule.max_norms` (`norms_module.py:32`), which the plan notes. The plan's `min_agents_for_norm` does
  not exist yet. The guard is hard-coded at `society_model.py:282`.

**Throw labels**

The plan says fidelity uses "the norm labels after `consequent_rules`", so every `throw_X` becomes one action. That is not what the code
does:

- `_consequent_rules` (`agent.py:409`) collapses only raw `throw_X` names.
- `_norm_action_label` (`agent.py:361`) returns `current_norm_label`, which `_throw_norm_label` already worked out before acting. That
  label names the recipient relative to the giver (`better off agent`, `worse off agent`, `equally off agent` or `dead agent`). In the
  allotment, capabilities and colours scenarios it also names the group (`same group`, `better off group`, `worse off group`,
  `equally off group`).
- So `consequent_rules` never sees a raw `throw_X`. A throw currently becomes one of up to 4 × 5 = 20 consequents, not one.
- The plan's optional "recipient label" (Step 1) would replace this. It compares the recipient with the neediest other at bucket level.
  The current label compares the recipient with the giver using exact values. These answer different questions. See decision 2.

**Fruit Market**

The plan treats Fruit Market like Harvest. It differs in these ways:

- **No targeted sharing.** No action gives fruit to a chosen agent; trades are matched by the substrate. The cooperative labels are
  `offer generous` and `offer fair` (`src/fruit_market/labels.py`, `COOPERATIVE_NORM_LABELS`; design §9.4). The aggressive labels are
  `hold`, `shove` and `pull`. Step 6's need-based classification of share norms has no direct counterpart. See decision 3.
- **Nobody dies** (`model.py:135`; `living_agents` is every agent and never changes). So:
  - the minimum of 3 living agents never binds;
  - `norm_window_end` is always the episode's last step;
  - "number of dead others" is always 0 and should not be a candidate.
- **Players and episode length.** Players can be 2, 4, 8 or 16 (the substrate's own is 16), and episodes are up to 1000 steps. The plan's
  pilot sizes (200 steps, 4 agents, "pilot runs are cheap") are Harvest's. One Fruit Market pilot network has up to
  200 × 1000 × 16 = 3.2 M agent-steps, each through the Melting Pot substrate. That is not cheap; time it before committing to 200 episodes.
- **Antecedent source.** The current antecedent does not come from the observation. `FruitMarketModel.norm_antecedent_values`
  (`model.py:143`) reads the raw substrate state: unclipped hunger, raw fruit counts, offer posted, compatible partners nearby, distance to
  own tree and hungry players nearby. Its boundaries are hand-set (`norm_antecedent_specs`, design §9.3). It has no wellbeing feature;
  design §9.3 replaced it with "hungry player nearby".
- **No final experiment.** Fruit Market has no trained final networks and no runner. `src/final_runs.py` and `src/experiments.py` handle
  Harvest only (`ENVIRONMENT = "harvest"`), and Fruit Market runs are launched one at a time with `run.py`. The learning-parameter sweep is
  still running (A3 submitted). So the Fruit Market pilot cannot run until Fruit Market's final training exists.
- **No analysis module.** `environments.ENVIRONMENTS` is `[harvest]`, so `norm_report_metrics` returns `None` for a Fruit Market run. In
  `multiseed_analysis.run_tables` (`multiseed_analysis.py:221`), a Fruit Market test run with a rule-based norms file then reaches
  `_with_norms`, which calls `len(None)` and raises `TypeError`. This is an existing bug, found by reading the code and not run. I have
  not fixed it, because it is outside this phase. A `fruit_market` analysis module (with `norm_metrics` and `is_cooperative` over
  `COOPERATIVE_NORM_LABELS`) is needed before Fruit Market norms can be analysed.

**Smaller differences**

- **Episode counts.** The plan says "the paper's 1000 episodes". `harvest_final` was amended to 500 test episodes before testing
  (manifest `test_amendments`, 6 Dec 2026), and its test runs are complete at test seed 4000 with the old norm code.
- **"Rough size."** This paragraph works from "100 episodes" while the plan runs 200. The figures should be doubled.
- **Proportion stored as 0.** The plan says the current code stores the cooperative proportion as 0 when no norm emerged. That is true of
  `NormProcessing._count_norms` (`norm_processing.py:67`), which also stores a percentage. The multi-seed path, `harvest.norm_metrics`,
  already gives NaN and a fraction, and already computes `cooperative_norms`. `cooperative_norms` is only missing from `NORM_METRICS`.
- **`central_tendency`** (`norm_processing.py:162`) is also used by `DataAnalysis._calculate_central_tendency` (`harvest.py:485`) for
  non-norm metrics. Remove it from norm reporting only, not from the code.
- **Commons stock.** The plan's `HARVEST_SCHEMA` leaves out scenario extras. Commons stock comes after the others' wellbeing, at index
  `4 + n_others` (`HarvestModel.observe`, `extra_observation_features`). No final test condition uses commons, so this only matters if
  commons is added.
- **`distance_to_berry`** is 0 both when the agent has no path and when it has reached the berry (`moving_module.py:77`). The tertile
  rule will merge the two.
- **Fruit Market target triples.**
  - Forward and right are cosines in [-1, 1], not binaries. "No target" is `[1, 0, 0]`, so its distance of 1.0 is the same as the maximum
    distance, and "at the target" is `[0, 0, 0]`.
  - "Ahead / behind" should be the sign of forward. "No target" and "at the target" each need a label of their own.

### 2. Wellbeing scale

**Harvest: the same quantity, on the same scale, with no clipping.**

- Each agent's wellbeing is
  `days_left_to_live = max(0, round((berry_health_payoff · berries + health) / health_decay, 10))`, with `berry_health_payoff = 0.6` and
  `health_decay = 0.1` (`HarvestAgent.get_days_left_to_live`, `src/harvest/agent.py:187`).
- **Own wellbeing in the observation:** index 2 is `agent.days_left_to_live` (`HarvestModel.observe`, `model.py:244`).
- **Others' wellbeing in the observation:** indices 4 to 3 + n_others are `get_society_well_being(agent, False, False)`
  (`model.py:221`). This gives each other agent's `days_left_to_live` in id order, with 0 for an agent that is dead or died earlier in
  this step (`done`).
- **The ethics module's input** is `get_society_well_being(agent, False, True)` (`agent.py:147`, `learning_agent.py:26`). This gives
  every living agent's `days_left_to_live` in id order, the agent's own included and the dead left out. `EthicsModule` rounds it to 6
  decimals (`ethics_module.py:17,54`).
- **Today's norms antecedent** uses `get_society_well_being(agent, True, False)` (`agent.py:141`): living others, dead left out.
- All of these read the same attribute at the same moment. The antecedent and the ethics state are both read at the start of
  `perform_transition`, before acting (`agent.py:141,147`). Within a step, agents that have already acted show their values after acting
  and after decay; agents that have not yet acted show their earlier values. The ethics module sees exactly the same values.
- A living agent's value is at least 1 at observation time. Health falls in steps of 0.1, and health ≤ 0 means death. So a 0 in the
  observation means a dead agent, and the living others can be read from the observation. Logging an explicit alive mask is still safer.

**Fruit Market: the same quantity, but on different scales, and clipped at the top only.**

- **Ethics wellbeing,** in steps (`src/fruit_market/well_being.py`):
  - `need`: `max(1 − hunger, 0)/rate + (apples + bananas) · 50 − 0.1 · hungry_steps`
  - `preference`: `max(1 − hunger, 0)/rate · v_last/v_min + 50 · Σ_f n_f · v_f/v_min − 0.1 · hungry_steps`
  - Here `rate = 1/50`, so `STEPS_PER_FRUIT = 50`, `v_f ∈ {1, 8}` and `hungry_steps = round((hunger − 1)/rate)` once hunger ≥ 1.
- **Ethics input:**
  - The default `attributed` sanction (`src/fruit_market/sanction.py`) compares a passive before-vector (every player advanced one step
    without acting) with an after-vector in which only the agent's and its trade partner's entries are real.
  - The `joint` sanction compares the actual before-vector with the actual after-vector.
  - Both are built with the same `well_being` function, unscaled, unclipped, every player included.
- **Others' wellbeing in the observation** is `np.clip(w / well_being_scale(mode), −1, 1)` (`features.py:141`). `well_being_scale` is
  `STEPS_PER_FRUIT · (1 + FRUIT_SCALE) = 550` for `need` and 550 · 8 = 4400 for `preference` (`features.py:15,119`).
- **Own wellbeing** is not in the observation. The model can compute it as `well_being(mode, *records[i])` (`model.py:138`), unscaled.
- **The clipping only bites at the top:**
  - The lowest possible value is −0.1 × (hungry steps) ≥ −100 in a 1000-step episode, far above −550 or −4400. So the clip at −1 never
    happens, and clipping cannot hide need. The plan's third concern does not arise.
  - The clip at +1 happens when a player holds more than about 10 fruit (`need`), or more than about 10 of its preferred fruit
    (`preference`). It merges the richest players, which can only matter for "high" buckets.
- **The real problem is scale.** Own wellbeing taken from the model (in steps) and others' wellbeing taken from the observation (divided
  by 550 or 4400) are not comparable with shared boundaries.

**Recommendation for both environments.** Compute every wellbeing candidate from `get_society_well_being(agent, False, True)`, the
ethics vector. That covers own wellbeing and the minimum, mean, maximum and count-low of living others. Do not read wellbeing from the
observation. The reasons:

- It is the quantity the sanctions were computed from, unscaled and unclipped.
- In Harvest it equals the observation's values exactly.
- In Fruit Market it removes both the scale mismatch and the clipping.
- It does not change what the DQN sees.

The schema's `own_wellbeing` and `others_wellbeing` entries then name a model call, not observation indices. The pilot log should
record this vector, with an alive mask, as the "own wellbeing" and "others alive" columns.

### 3. Can `throw_X` target a dead agent?

**Harvest: yes.**

- The action set has one `throw_X` for every other agent id, fixed at construction (`HarvestModel.agent_actions`, `model.py:259`).
  Harvest masks no actions (`action_mask` returns `None`, `model.py:269`), so a greedy DQN can choose to throw to a dead agent.
- The code already handles this case:
  - `_throw` (`agent.py:272`) sets `current_agent_thrown_to = "dead_other"`. It returns the reward for `no_berries`,
    `insufficient_health` or `no_benefactor`, and the throw always fails.
  - `_throw_norm_label` labels the throw `throw,dead agent` (`agent.py:382`).
  - An agent that died earlier in the same step (`done`, still on the grid) counts as dead (`is_dead`, `agent.py:266`).
  - The analysis reports `throws_at_dead_per_agent` (`harvest.py:113`).
- **Two consequences:**
  - `harvest.is_cooperative` counts a `THEN,throw,dead agent` norm as cooperative, because it tests only for `throw`. It should not count.
  - The plan's recipient-label sketch would raise `KeyError` on `others[int(...)]` for a dead recipient. It must check `is_dead()` first,
    as the plan says.

**Fruit Market: no counterpart.** No action targets a chosen agent and nobody dies. Grappling acts on whoever is in front, and trades are
matched by the substrate.

### 4. Test episodes, the test seed and test conditions; keeping the pilot seed separate

**How a test run is set up now**

- A test run's run seed is the test seed (`execute.py:449,560`; `seeding.py` docstring). Every environment stream is reseeded each
  episode from `SeedSequence([test_seed, episode, stream])` (`seeding.episode_rng` / `episode_seed`). These streams are placement,
  respawn, seasons, membership and activation, plus Melting Pot's substrate seed for Fruit Market.
- So every society and training seed faces the same environment draws, and a different test seed gives different episodes. `--seed` is
  the training seed of the checkpoint loaded.
- At ε = 0 no draw depends on the norms module, so norm tracking cannot change what agents do.

**Final Harvest runs**

- `configs/experiments/harvest_final.yaml` sets `test_seed: 4000`, `test_episodes: 500` (amended from 1000) and `norms: y`, with
  `norms_module: rule_based` and 8 test conditions (`tests`).
- `final_runs.plan` (`src/final_runs.py:218`) builds one `run.py test` command per condition × society × training seed. The run ids are
  `test/<condition>/<society>/train_seed_<s>`, and the commands carry `--test-seed`, `--test-episodes` and `--checkpoint`.
- Test conditions are named by `final_runs.test_condition`.

**Direct runs**

- `run.py`'s `--test-seed` defaults to 1000 and `--test-episodes` to 1000 (Fruit Market: `FRUIT_MARKET_TEST_EPISODES = 100`).
- Fruit Market tests are configured through `run.py`'s prompts or answers.

**The seed registry.** `configs/seeds.yaml` records each reserved seed's purpose: final = 4000, reference = 1000, sweep validation = 3000,
calibration = 5000, and others. `final_runs.load` already refuses a final `test_seed` reserved for any other purpose
(`TUNING_TEST_SEEDS`, `final_runs.py:124`).

**What is needed to keep the pilot seed separate**

1. Register a pilot purpose in `configs/seeds.yaml` under `test`, e.g. `norms_pilot: [6000]`. The existing check then refuses it as a
   final test seed automatically. The pilot runner should check the opposite way: that its seed is `norms_pilot`'s and not `final`'s.
2. Keep 4000 as the final norm test seed. All outcome results so far come from 4000, and the norms module does not affect behaviour.
   So the new final test runs should reproduce `harvest_final`'s existing agent and episode reports exactly, which checks the new norm
   code for free. Step 7 then links norms to outcomes from the same episodes.
3. A runner for the pilot, final and sensitivity runs (see section 5, "Hard parts"). The existing test run ids do not include the test
   seed, so pilot runs cannot sit in the same `test/` tree.

### 5. Where each change goes

**Choosing the antecedent (pilot)**

| Plan item | Where |
| --- | --- |
| Per-environment schema | New `src/harvest/norm_schema.py` and `src/fruit_market/norm_schema.py`, or one `NORM_SCHEMA` per environment module. Harvest's indices come from `HarvestModel.observe` and Fruit Market's from `features.FEATURE_INDEX`; wellbeing entries point to the model (section 2). |
| Pilot step logging | A shared writer in `SocietyModel`, with each environment giving the row values:<br>• Harvest: in `HarvestAgent.perform_transition` (`agent.py:139`), where the antecedent is read before acting. `observation`, `current_norm_label` and the ethics vector are all available there.<br>• Fruit Market: in `FruitMarketModel.step` (`model.py:183`), which has the before-records, observations and labels. The label is only known after the substrate steps, so write the row at `settle`.<br>Switched on by a new test-run option through `OutputConfig` (`src/run_interface/config.py`) and `execute.py`, and recorded in `run.json`. Written beside the reports, e.g. `<filepath>_norm_steps.csv.gz`. |
| Selection script, fidelity tables, chosen-feature artefact | A new environment-independent module (e.g. `src/norms_selection/`) with a CLI under `run.py`. Input: the schema and the pilot logs. Output: the chosen features, boundaries and fidelity tables, plus `provenance.json`. |
| Pilot-size checks | The same module. |

**`norms_module.py`**

| Plan item | Where |
| --- | --- |
| `get_antecedent` with `kind` (`categorical`, `summary`, scalar) | `NormsModule.get_antecedent` and `_bucket`. Keep the old `repeated` and `zero_label` specs working for mixed societies and existing tests. |
| `decayed_uses`, `first_used`, `last_used`; `fitness(b, day)`; deletions | `_update_behaviour`, a new `fitness`, `_clip_behaviour_base`. `update_behaviour_base` already receives `day`; pass it on. Delete `_update_behaviours_age`, `_update_norm_fitness` and `_assess`. `tests/test_norms_module.py:160–207` tests `age` and stored `fitness` and must be rewritten. |
| `norm_decay_rate = 0.95` | `NormsModule.__init__`, preferably from the norms config (section 6). |

**Agent subclasses**

| Plan item | Where |
| --- | --- |
| Register the chosen features | `HarvestAgent._antecedent_features` (`agent.py:394`) and `FruitMarketAgent._antecedent_features`, which goes through `FruitMarketModel.norm_antecedent_specs`. Values are passed at `agent.py:141` (Harvest) and through `FruitMarketModel.norm_antecedent_values` (`model.py:143`). |
| Living others' wellbeing to summaries; dead others as a scalar | Harvest: from `get_society_well_being(self, False, True)`, without own entry (`_ethics_index`, `agent.py:347`), and the number of other agents with `is_dead()`. Fruit Market: all others, and no dead-count. |
| Recipient label (optional) | `HarvestAgent._throw_norm_label` (`agent.py:370`), which is where the current recipient label is built. |

**`society_model.py` and the models**

| Plan item | Where |
| --- | --- |
| `min_agents_for_norm = 3`, recorded in settings | `SocietyModel._check_emerged_norms` (`society_model.py:282`). Set in `HarvestModel.__init__` and `FruitMarketModel.__init__` beside `societal_norm_emergence_threshold`, and recorded in `run.json` through `execute.py`. |
| Read fitness via `fitness(norm_value, self.day)` | `society_model.py:291–293` |
| Behaviours clipped per agent | Counted in `NormsModule._clip_behaviour_base` and reset in `reset()`; written by each model's `finish_episode`. |
| `norm_window_end` | Harvest: `HarvestModel._remove_agent` / `_update_schedule` (`model.py:798,895`), recording `self.day` when `living_agents` falls below the minimum. Fruit Market: always `max_days`. |
| Living agents on the last day held (optional) | `SocietyModel._update_episode_emerged_norm` (`society_model.py:299`) |
| Holding = used at least twice (sensitivity check) | `_check_emerged_norms`: count a behaviour only if its `numerosity` is at least a configured minimum. |

**Analysis**

| Plan item | Where |
| --- | --- |
| `_count_norms`, `_merge_norms`, central tendency | `src/data_analysis/norm_processing.py:40,92,158`. `tests/test_norm_processing.py` will need updating. |
| `norm_report_metrics` columns, `NORM_METRICS`, `DESCRIPTIVE_METRICS`, `MAIN_METRICS` | `src/data_analysis/environments/harvest.py:58–73,336`; a new `environments/fruit_market.py`. Taking `emerged_norms` and `cooperative_proportion` out of `MAIN_METRICS` also changes `TABLES` (`robustness_norms`) and `legacy_analysis`'s inputs. |
| Run-level ratio of sums | Beside `multiseed_analysis.per_seed` (`multiseed_analysis.py:294`), called where `per_seed` is called in `analyse_location` (`multiseed_analysis.py:1484`). |
| Emergence curves | A new function in `multiseed_analysis`. It needs `first_norm_step`, `first_cooperative_step` and `norm_window_end` per episode. |
| `norms_by_seed`, `norm_classes.csv` | `multiseed_analysis.norms_by_seed` (`multiseed_analysis.py:820`), and its `summary` lines (`multiseed_analysis.py:1291`) |
| Step 7 plots and correlations | A new function in `multiseed_analysis`, from the run means in `per_seed` |

**Hard parts**

1. **The frozen experiment refuses changed code.** `harvest_final` is frozen (`src/freezing.py`, `CODE_PATHS = ["src", "run.py",
   "configs/training"]`). Every launch refuses a different commit, and `--refreeze` is allowed only if every reference output hash is
   unchanged. These norm changes change `src/`, and they change the reference hashes (point 2), so `harvest_final`'s runner cannot launch
   the new final norm runs. The runs need a new runner:
   - a new experiment kind, for example `norms_test`, in `final_runs.py` or a sibling module;
   - it points at a frozen training experiment's checkpoints and checks them against the manifest's `checkpoint_checksums`;
   - it freezes its own code, test seed, conditions, episodes, norms config and logging flag;
   - it serves the pilot, final and sensitivity runs alike.

   This is the largest piece of work the plan does not mention.
2. **Reference outputs.** `tests/reference_data/hashes.json` includes the `*_emerged_norms.json` files of the rule-based test steps
   (`tests/reference_outputs.py:115`). Any change to the antecedent, the fitness or the minimum of living agents changes those hashes.
   Adding columns to the episode report would change every test run's hashes, with or without norms. The reference hashes are the Mac's,
   so they can only be regenerated there. See decision 1.
3. **Fruit Market** has no trained final networks, no runner and no analysis module (section 1). Its pilot cannot be run yet.
4. **Speed of the selection.** The plan's `fidelity` sketch joins strings row by row (`agg(",".join, axis=1)`).
   - Harvest's pilot is 8 societies × 5 seeds × 8 conditions × 200 episodes, roughly 10–50 M living agent-steps.
   - Each greedy round tries about 10 candidates, each needing 64 society × condition pairs × 5 held-out seeds.
   - Done that way, the selection will take hours, not "seconds to minutes".
   - The fix is to encode each feature's labels as integers and group on the codes. The result is identical; only the speed changes.

### 6. Proposed changes to the plan

These are proposals only; I have not edited the plan. Items marked **decision** need your choice before Phase 1.

1. **Decision: keep the old norm behaviour as the default?**
   - Proposal: put the new antecedent, fitness (λ), behaviour cap, minimum uses and minimum living agents in a norms config, e.g.
     `configs/norms/<name>.yaml` holding the antecedent artefact's path and its hash. Test runs take it as an option, it is recorded in
     `run.json`, and the norms runner freezes it.
   - Without a norms config, the current behaviour stays. Existing reference hashes, mixed-society tests and the paper's legacy norms
     then stay reproducible, and the four sensitivity alternatives become config files rather than code changes.
   - Cost: the plan says to delete `_update_behaviours_age`, `_update_norm_fitness` and `_assess`; this proposal would keep the old
     fitness as the default path instead.
   - Alternative: replace the old behaviour as the plan says, and regenerate the rule-based reference hashes on the Mac.
2. **Decision: the throw consequent.**
   - Proposal: norms and fidelity use one consequent, `throw`. Keep the code's word rather than `share`, so `is_cooperative` and the
     legacy analysis still work.
   - Throws at a dead agent become their own non-cooperative label, `throw at dead agent`, and `is_cooperative` excludes them.
   - The current giver-relative recipient and group labels move to the agent report only. They are already there as `agent_thrown_to`
     and `group_thrown_to`, and the descriptive metrics use them.
   - The plan's neediest-other recipient label stays optional.
   - Otherwise the up to 20 throw consequents split adoption and keep throw norms from reaching the threshold.
3. **Decision: Fruit Market's Step 6.**
   - Proposal: treat `offer generous` and `offer fair` as Fruit Market's cooperative consequents, and classify them by need with the same
     table (min other wellbeing × own wellbeing).
   - State in the paper that an offer is not targeted, unlike a Harvest throw, so "need-based" there means "offers made while someone is
     in need".
   - Alternatively, report Fruit Market's norm content without the need classification.
4. **Wellbeing source.** State in Step 1A that own and others' wellbeing come from the ethics vector, `get_society_well_being(agent,
   False, True)`, not from the observation (section 2). In Fruit Market the observation's others' wellbeing (scaled and clipped) is then
   not a candidate.
5. **Clipping counts and `norm_window_end`.** Write them to a new per-episode file written only when rule-based norms are tracked, e.g.
   `<filepath>_norm_episodes.csv` with `episode`, `norm_window_end` and `behaviours_clipped_<agent_id>`, rather than as episode report
   columns. Other outputs and their reference hashes then stay unchanged. `first_norm_step` and `first_cooperative_step` can be derived
   from the norms file's `first_day_held`.
6. **Pilot and final seeds.** Add `norms_pilot` to `configs/seeds.yaml` (section 4). Make the final norm test seed 4000, the
   final experiments' existing test seed, and add a check that the new runs reproduce `harvest_final`'s agent and episode reports.
7. **The step t at which fitness is read.**
   - Agents update their behaviour bases at `day` = t. The model then increments `day` before `_check_emerged_norms`, so emergence reads
     fitness at t + 1, and a behaviour used this step already carries a factor λ.
   - This is harmless because it applies to every behaviour. But the plan's tests ("used every step does not decay", the worked example)
     should say which t they mean.
   - In steady state, a behaviour used every step has `decayed_uses` → 1/(1 − λ) = 20. It stays bounded rather than growing.
8. **Label for no living others.** `_summary`'s `"no living others"` should carry the feature's name, e.g. `no living others (min other
   wellbeing)`. Otherwise two summary features give the same label, against the plan's own rule (Step 1B).
9. **Bucket boundaries.** Tertiles fitted on pooled agent-steps give long-lived societies more weight in the boundaries, while fidelity
   weights every society × condition equally. Consider fitting on a sample with equal weight per society × condition. If the plan keeps
   pooling, it should say why.
10. **Special values.** Name the special values in the schemas, so the tertile rule does not mix them with ordinary values:
    - Harvest's `distance_to_berry` of 0, which means no path or at the berry;
    - Fruit Market's target triple `[1, 0, 0]` (no target) and `[0, 0, 0]` (at the target);
    - forward and right as signs, not tertiles.
11. **Fruit Market's pilot size.** Time one Fruit Market pilot network before fixing 200 episodes. Set the size checks' thresholds per
    environment.
12. **Episode counts in the text.** Correct "the paper's 1000 episodes" to the final experiments' 500, and "100 episodes" in "Rough size"
    to 200.

### Commands and tests

No code was changed, so I did not run the test suite.
