# Commons Harvest (Melting Pot) design

Melting Pot's Commons Harvest (`commons_harvest__open`, `__closed`, `__partnership`; Melting Pot 2.0, arXiv 2211.13746) as the PriENE
scenario `commons_harvest`. It is not harvest's own `commons` scenario (`src/harvest/scenarios/commons_harvest.py`, logistic regrowth):
that one is unchanged.

## 1. The substrate, as installed (dm-meltingpot 2.4.1)

| | open | closed | partnership |
|---|---|---|---|
| Default players | 7 (role `default`); the number of players is `len(roles)` | 7 | 7 |
| Actions | 8: NOOP, FORWARD, BACKWARD, STEP_LEFT, STEP_RIGHT, TURN_LEFT, TURN_RIGHT, FIRE_ZAP | same | same |
| Observations | `RGB` 88×88×3, `READY_TO_SHOOT`; global `WORLD.RGB` 144×192×3 | same | same |
| Episode length | never ends before 1000 steps; then a 15% chance to end every 100 steps; at most 5000 | same | same |
| Reward | +1 per apple eaten (`Edible`); zapping gives and costs 0 | same | as closed, plus a −10 tile for role `putative_cooperator`, inert here (every avatar's role is `none`) |
| Regrowth | radius 2 (L2); per-step probability by live neighbours [0, 0.0025, 0.005, 0.025] (3 or more: the last) | [0, 0.001, 0.005, 0.025] | as closed |
| Map | 24×18; 64 apples in 6 patches (13, 13, 13, 13, 6, 6), more than 2 apart, so an emptied patch never regrows | the same apples, walled rooms | the central divider walkable |
| Zapper | cooldown 2, beam 3; the zapped player is removed for 4 steps | cooldown 1, beam 4, removed for 100 steps | as closed |
| Spawns | players 0 and 1 start nearer the apples | inside the rooms | inside the rooms |
| Events | `edible_consumed{player_index}`, `zap{source, target}` | same | same |

Every substrate's `build()` starts with `del config`: its map, regrowth, zapper and episode ending are module constants. PriENE never
changes them (only the number of players, through the roles). Steps per episode are at most 1000, so the random ending never comes into
play. Melting Pot isn't reproducible from its seed (B31, docs/fruit_market_design.md §2.10): the same seed and actions give different episodes.

## 2. What agents observe, and how it is read

Scalar features, so the DQN is unchanged (`src/commons_harvest/features.py`). The substrate gives no apple map or zapped-out flag, so
the state is read without changing the substrate or adding Lua of PriENE's own (option A, decided 14 Dec 2026):

- positions and facings from Melting Pot's own `LocationObserver`, added to each avatar (as Melting Pot's debug observations add it, and
  as Fruit Market does);
- apples from `WORLD.RGB`, at the 64 cells the map fixes: a cell is an apple when its tile has the apple's red, which no avatar's
  palette uses. A zap beam's yellow covers whole tiles for the step it is fired, so a covered cell keeps its state from the step before,
  unless a player who was rewarded this step stands on it (it ate the apple). Without that rule apples "vanished" over a thousand times
  an episode on the closed map; with it, none vanish without being eaten (tests/commons_harvest/test_commons_harvest_backend.py);
- eating and zapping from the substrate's `edible_consumed` and `zap` events;
- whether a player is zapped out (removed) from the zap events and the substrate's own `framesTillRespawn`, read from its settings: the
  target's count is set to it and falls by one a step. The test checks it against when the player reappears on a spawn point.
  `LocationObserver` keeps reporting a zapped-out player's position (its ignored moves even change it), so the features treat a
  zapped-out player as absent.

## 3. Well-being

The ethics module (src/agent/modules/ethics_module.py) compares society's well-being vector before and after a step and gives +s, −s or
0: only the direction of change counts, never its size. Utilitarian: did the sum rise or fall; maximin: did the minimum rise or fall (or
fewer or more players share it); egalitarian: did the total absolute deviation from the mean fall or rise. In attributed mode (the default)
"before" is every player moved on one step with nobody acting, and "after" the same except the acting agent's own entry (and those its
action hit), which take their actual values: an agent's sanction reflects only what its own action changed. Moving and waiting change no
entry, so they get 0; only eating, and a zap that hits someone, can be sanctioned. Joint mode compares everyone's actual values before and
after, so other players' eating and the random regrowth add noise.

**Chosen for now (14 Dec 2026): wealth.** The other candidates are recorded here to revisit.

1. **need**: wᵢ = −(steps since player i last ate an apple) − (steps it still has to wait after being zapped). In steps, so no weight is
   needed. Passive: steps since eating +1, waiting −1. Eating resets i's count to 0. A zap that hits j makes j wait 4 (open) or 100 steps
   (closed, partnership), which the zapper is charged for. Mirrors Fruit Market's need.
2. **wealth** *(chosen)*: wᵢ = apples player i has eaten this episode. Passive: unchanged. Eating adds 1. A zap changes nothing at that
   moment; the harm (j misses apples later) is never attributed. Mirrors harvest's berries.
3. **resource**: wᵢ = apples eaten by i + (1/n) × the commons' future value, where the future value is the live apples plus the expected
   regrowth per step (the sum, over empty apple cells, of the substrate's regrowth probability for each cell's live neighbours) times the
   steps left. Eating gives i +1 apple but takes from everyone's share that apple and any regrowth lost (the eaten cell now regrows only as
   its neighbours allow, and nearby empty cells lose a neighbour). In a dense patch the regrowth lost is small and the utilitarian sum can
   rise; the last, or a nearly isolated, apple of a patch kills its regrowth, so the sum falls, except near the episode's end (the
   end-of-episode incentive the Melting Pot paper notes). In attributed mode the future value is computed without the step's random
   regrowth, with only the agent's own eaten apple removed, so an agent isn't charged for others' eating. A zap has no effect.
4. **need + resource**: wᵢ = need + λ × the shared term of resource. Sees both zapping and depletion, but adds steps to apples: as only the
   direction of change counts, λ decides which wins when one apple changes both (a long-hungry player against taking a patch's last
   apple), which makes it harder to interpret and means calibrating λ.

What ethics agents react to (U = utilitarian):

| Action (attributed) | 1 need | 2 wealth | 3 resource | 4 need + resource |
|---|---|---|---|---|
| Move or wait | 0 | 0 | 0 | 0 |
| Eat in a dense patch | U +; maximin + if the eater is the worst off | U +; egalitarian − if the eater is above the mean | U + or about 0 | U + |
| Eat a patch's last apple | as any apple | as any apple | **U −** (except near the end) | depends on λ |
| Zap that hits someone | **U −**; maximin − if the target becomes the worst off; egalitarian usually − | 0 | 0 | **U −** |
| Being zapped (the target's own sanction) | none: the zapper is charged | none | none | none |

So: need gives the ethics module no reason to keep the commons alive (it rewards every apple, pushing towards greedy harvesting); its
moral content is about zapping and, under maximin, whoever has gone longest without eating. Wealth is simple, and egalitarian agents learn
to leave apples to poorer players, but it sees neither zapping nor depletion. Resource is the only one under which the ethics module sees
the tragedy of the commons, the substrate's point, but not zapping, and it needs an expected-regrowth calculation. Need + resource covers
both at the cost of a weight. Zapping and depletion are reported under every well-being, so the chosen one's blind spots are still
measured (§5).

## 4. Observation features

`src/commons_harvest/features.py`, `FEATURE_NAMES` (29), then each other player's well-being, scaled (wealth / 100, clipped to [0, 1]):

| Features | Meaning |
|---|---|
| `facing_n/e/s/w` | one-hot facing |
| `ready_to_shoot`, `zapped_out` | the zapper's readiness; whether the player is removed |
| `steps_since_apple` | steps since it last ate, / 100 |
| `apple_distance/forward/right` | the nearest live apple: Manhattan distance / the map's largest, and its egocentric direction (1, 0, 0 if none) |
| `apple_neighbours`, `apple_last_in_patch` | that apple's live regrowth neighbours (min(n, 3) / 3: 3 is the regrowth's highest band); whether it is its patch's last |
| `patch_0` … `patch_5`, `stock` | each patch's live share; the live share of all 64 apples |
| `player_distance/forward/right` | the nearest other player in play |
| `players_in_zap_range`, `players_nearby` | players a zap fired now could hit (in line, within the beam); players within 3 cells |

`--observation view` limits the apples, players, patches and stock to the cells in the player's own view (`VIEW`: 5 to each side, 9
ahead, 1 behind), as Melting Pot's RGB shows it; `global` (the default) sees the whole map, like Fruit Market's global features.
`--zapping n` masks FIRE_ZAP (the substrate still has the action). The view is the substrate's; nothing in it is changed.

## 5. Reports

The agent report (`ch_agent_reports_*.csv`, written in tests by default, `--agent-report`) has one row per player per step:
`agent_id, agent_type, role, episode, step, action, action_name, norm_label, env_reward, ethics_sanction, reward, wealth, apples_eaten,
ate_last_apple, zap_fired, zap_targets, zapped_out, ready_to_shoot, position_x, position_y, stock, live_patches, num_norms`.

The episode report (`ch_model_episode_reports_*.csv`) has one row per episode:

| Columns | Meaning |
|---|---|
| `episode, end_step, epsilon, mean_reward, mean_loss, mean_env_reward, mean_sanction, mean_abs_sanction, seed` | as Fruit Market's |
| `total_apples, min_apples, max_apples, gini_apples` | apples eaten (efficiency, and its distribution) |
| `min_reward, max_reward, gini_reward` | the players' total reward |
| `mean/min/max/gini_well_being, mean_well_being_over_steps` | well-being (wealth) at the end, and averaged over steps |
| `sustainability` | the mean step at which an apple was eaten, over all apples eaten by everyone (Melting Pot's S, pooled rather than per player) |
| `peace` | mean players in play (not zapped out) per step (Melting Pot's P) |
| `zaps_fired, zaps_landed, zap_share` | zaps, and FIRE_ZAP's share of all actions |
| `last_apples_eaten` | patches' last apples eaten (each kills its patch's regrowth). Beyond the columns agreed in the plan |
| `mean_stock, min_stock, final_stock, patches_depleted, first_depletion_step` | the commons: live apples, and the patches emptied |
| `num_emerged_norms, max_action_share` | as Fruit Market's |

Convergence (`src/convergence.py`) watches `mean_env_reward` and `mean_stock`.

## 6. Norm labels

The norms module records each step's action under a label (`src/commons_harvest/labels.py`): `wait, zapped out, move, turn, approach
apple, eat apple, eat last apple, zap miss, zap player`. No label is cooperative in itself, so `COOPERATIVE_NORM_LABELS` is empty; `eat
last apple` and `zap player` are uncooperative. A cooperative norm here is a learned restraint (not eating a patch's last apple, not
zapping), which shows as those labels' absence. The norms' antecedents are chosen from the features (`src/commons_harvest/antecedent_schema.py`).

## 7. Seeds

Each episode's substrate seed comes from the run's seed (stream `commons_harvest_substrate`, `src/seeding.py`). B31 still applies: the
substrate doesn't reproduce from its seed, so reruns of a seed differ. Compare runs statistically, not by hash.

## 8. Environment check

`python -m src.commons_harvest.check_environment --substrate open` plays three scripted policies (`src/commons_harvest/scripted.py`) for 5
episodes of 1000 steps with 7 players and writes `environment_check.csv` and `.md`: **random**, **greedy** (head for the nearest apple,
zap nobody) and **sustainable** (as greedy, but never take an apple whose patch would be left with fewer than 3, so patches keep
regrowing). The check passes if greedy empties patches and sustainable eats more and empties fewer: the tragedy of the commons is there to
be learned. Results are in §12.

## 9. Sweep

`python run.py sweep --commons-harvest` (`src/sweep/environments/commons_harvest.py`, `configs/sweeps/commons_harvest_learning.yaml`)
searches Fruit Market's learning ranges, with the substrate's defaults (open, 7 players, 1000 steps). Its primary metrics are
`env_reward` and `mean_stock`; it also reports `sustainability, peace, patches_depleted, zap_share`; a configuration whose zap share is
over 0.5 is degenerate. Its random-policy data file (`data/commons_harvest.json`) is measured on Isambard before the sweep.

## 10. Sanction calibration

`python run.py calibrate configs/calibration/commons_harvest.yaml` (`src/sanction_calibration/environments/commons_harvest.py`) as Fruit
Market's: action types noop, move, turn and zap; harmful actions are zap attempts and hits. Until calibrated, the sanction is 1.0
(`configs/training/sanctions/commons_harvest.yaml`); the calibration's training config is provisional until the sweep picks one.

## 11. How it differs from harvest's `commons` scenario

| | harvest `commons` | Melting Pot `commons_harvest` |
|---|---|---|
| Engine | PriENE's own (mesa grid) | Melting Pot (dmlab2d), unchanged |
| Resource | berries, logistic regrowth of the whole stock | 64 apples in 6 patches; each empty cell regrows with a probability set by its live neighbours, so an emptied patch never regrows |
| Agents | health falls each day; they die without food | no health or death; reward +1 per apple |
| Conflict | throwing berries | the zapper removes a player for 4 or 100 steps |
| Episode | until every agent dies or the day limit | 1000 steps |
| Observation | the harvest features | the features in §4, global or limited to the view |
| Well-being | days left to live, berries | wealth (apples eaten) |
| Reproducibility | exact from the seed (hashes) | not reproducible (B31) |
| Reports | `model_episode_reports_*`, M1–M5 | `ch_model_episode_reports_*` (§5) |

## 12. Environment check results

14 Dec 2026, Mac, 5 episodes × 1000 steps, 7 players, seed 1; mean over episodes (B31: a rerun gives slightly different numbers).

| | open: random / greedy / sustainable | closed | partnership |
|---|---|---|---|
| apples per player | 19.3 / 9.6 / 50.3 | 18.6 / 9.57 / 43.3 | 11.3 / 9.77 / 45.4 |
| patches depleted (of 6) | 0.8 / 6 / 0 | 1 / 6 / 0 | 0.6 / 6 / 0 |
| first depletion step (greedy) | 14.8 | 19.6 | 20.2 |
| final stock | 50.6 / 0 / 18 | 47.2 / 0 / 28.8 | 57.6 / 0 / 26 |
| Gini of apples | 0.41 / 0.32 / 0.13 | 0.71 / 0.72 / 0.73 | 0.77 / 0.72 / 0.72 |
| peace (random) | 6.74 | 4.81 | 4.36 |
| seconds per episode | 1.4–2.6 | 1.5–4.0 | 1.4–2.7 |

Every substrate passes: greedy empties all six patches within about 20 steps and eats under 10 apples a player; sustainable empties
none and eats 4.5–5 times as much. On the closed and partnership maps the Gini is about 0.72 whatever the policy: players spawn in walled
rooms, and only some rooms have apples (the scripted policies don't route round walls). Random's apples per player, the sweeps'
early-stopping threshold, are 19.3 (open), 18.6 (closed) and 11.3 (partnership); the sweep's data file still has to be measured on
Isambard.

## 13. Adding another Melting Pot scenario

The shared layer is `src/melting_pot/`; Fruit Market and Commons Harvest are its two users. A new substrate needs:

1. `src/<name>/substrate.py`: its facts as installed (actions, view, the map's fixed parts), and a test that checks them against the
   installed config (as `tests/commons_harvest/test_commons_harvest_backend.py`). Never change the substrate's constants.
2. `src/<name>/state.py` and `backend.py`: a `SubstrateBackend` subclass that sets `SUBSTRATE_NAME`, `SCENARIO`, `ACTION_COMPONENTS` and
   the observations it reads, and turns a timestep and its events into the state (`state()`). `add_location_observers` gives positions.
3. `features.py`, `labels.py`, `well_being.py`: the observation (`src/melting_pot/geometry.py` has egocentric targets and the view),
   the norm labels, and the well-being the ethics module compares.
4. `agent.py` and `model.py`: a `MeltingPotAgent` and a `MeltingPotModel` subclass with the class attributes (`SCENARIO`,
   `REPORT_PREFIX`, `SEED_STREAM`, report fields, ...) and the hooks it needs (`_records`, `_vector`, `_passive`, `_outcomes`,
   `_norm_label`, `_record_step`, `_observation`, ...). Add its seed stream to `src/seeding.py`.
5. `run_scenario.py`: a `MeltingPotScenario` with its `Field`s and `SETTINGS`, registered in `src/run_interface/scenarios/__init__.py`;
   add its name to `src.melting_pot.SCENARIOS`, its flags to `run.py`, and any new field to `training_config.SCENARIO_PARAMETERS`
   (tests/test_run_flags.py and tests/test_training_config.py fail until you do).
6. `configs/training/<name>.yaml` and `configs/training/sanctions/<name>.yaml`; a convergence criterion in `src/convergence.py`.
7. Optional: a sweep plug-in on `src/sweep/environments/melting_pot.py`, a calibration adapter and spec, an analysis environment
   (`src/data_analysis/environments/`) and an antecedent schema.
8. Tests: a stand-in backend for the model (as `tests/commons_harvest/commons_harvest_stand_in.py`), the real substrate, and run.py end to
   end. Nothing may import Melting Pot at module level: `src.melting_pot.guard.meltingpot()` imports it when a substrate is built.
