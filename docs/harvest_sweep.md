# Harvest hyperparameter sweep: design

> **Record only (4 Dec 2026).** This sweep's code (steps A1, A2, A2b, B and S: `src/harvest/sweep/steps.py`, `summary.py`), its sweep
> files (`configs/sweeps/harvest_*.yaml` but `harvest_learning.yaml`) and its tests were removed; they remain in git history (before
> commit "Removed harvest's earlier sweep steps"). Harvest is swept by the learning-parameter sweep (`python run.py sweep --harvest`,
> docs/learning_sweep.md). This document is kept as the record of how `configs/training/harvest_final.yaml` was chosen. Step S (wave 1)
> was not finished and can no longer be resumed. Paths are as they were then; `src/harvest/data_handling/metrics.py` is now
> `src/data_analysis/environments/harvest.py` (`episode_metrics`).

Stage 1 of the sweep: what to sweep, how, how the winner is chosen, and what it costs. **Approved on 28 Nov 2026** with two changes:
γ = 0.9 is swept too (§1.2), and the final experiments use a fresh test seed, 4000 (§2.3). The decisions are in §6.

**Read for this:**
- `src/agent/dqn/dqn.py`, `src/agent/dqn/n_network.py`, `src/agent/modules/dqn_decision_module.py` (DQN, networks, epsilon, target updates);
- `run.py` (`keeps_training`, `run_simulation`, the CLI), `src/convergence.py` (the stopping rule), `src/training_config.py`;
- `src/agent/modules/ethics_module.py` (principles and aggregations), `src/harvest/agent.py` (rewards, observation, death);
- `src/experiments.py` (the runner), `src/run_record.py`, `src/seeding.py`;
- `src/sweep/` and `docs/fruit_market_sweep.md` (the Fruit Market sweep tooling, to be reused);
- `configs/training/suggested_s1_penalty10.yaml` (the chosen reward function) and the reward trials in `runs/harvest/harvest_reward_trials/`
  (`penalty_ablation/`, `high_penalty_ablation/`);
- the paper's Appendix B (JAIR submission, Table A1 and Table A2).

---

## 0. Summary

| | Proposal |
|---|---|
| Fixed | Rewards and sanction of `configs/training/suggested_s1_penalty10.yaml` (death −1, eat 1, survive 1, the three failure penalties −1.0, throw and forage 0, the same for every agent type; two-sided sanction f = 1.0 for ethics agents). Every environment parameter. Training scenario basic, 4 agents, 200 days, homogeneous societies. Observations, network inputs and outputs. The stopping rule (§1.3). |
| Step A (learning) | Baseline societies only. Swept: learning rate, discount γ, exploration length (sets epsilon decay), target-network update interval, replay buffer size; then network width and batch size around the best. Latin hypercube of 16 configurations (including today's values), then 8 around the best. 3 seeds (201–203) each. |
| Step S | Step A's candidates and today's values on the 7 sanction-using types at f ∈ {0.5, 1}, 3 seeds. A convergence gate, then M4 and M5 relative to today's values within each type (§7). |
| Step B (optional, f) | After step S. f ∈ {0.25, 0.5, 1, 2} for the 7 types that use it, 3 seeds each. One f for all, chosen only by rules that compare each type with itself (§3.3). |
| Validation | 500 episodes of basic per run, at validation seed 3000 (each episode reseeded from it), no learning, no exploration, per-episode and per-step outputs kept. |
| Selection | Fixed now (§3): M4 (total berries) and M5 (days lived) on the validation episodes, each relative to today's configuration, averaged; per seed, then over seeds. Degenerate policies excluded; ties within one pooled standard error go to the more stable, then the cheaper configuration. |
| Budget | This Mac (8 runs at once): step A about 32 h, step B about 25–42 h. On Isambard 3 each step is about one run's length (about 1.5–2 h) if enough jobs run at once. Cuts in §4.3. |

---

## 1. Parameters

### 1.1 How learning works now
- **Experience.** Every step is one day. Each agent acts once a day, stores the transition and does one learning step (batch 64) at once.
  The 4 agents of a homogeneous society share one replay buffer: 800 experiences an episode, so the 100,000-experience buffer holds
  about 125 episodes. Each agent has its own Q and target networks.
- **Target network.** Copied from the Q network every 50 of the agent's own learning steps, i.e. every 50 days: 4 times a full episode.
- **Exploration.** `ε = max(0.01, 1.0·exp(−0.001·(episode − 1)))`, so ε reaches its floor at episode 4,606. Validation and testing
  run with ε = 0 and no learning.
- **Stopping rule.** With `--until-converged`, training goes on at the floor until learning has converged (`src/convergence.py`): the
  means of `mean_reward`, `deceased` and `mean_berries_thrown` over the last 500 episodes and the 500 before differ by less than 2
  standard errors, at 5 checks 100 episodes apart, all at the floor. So at least 1,400 episodes at the floor; stop at 10,000
  regardless. In the −1.0 reward trials, runs stopped at 6,100–7,500 episodes; 2 of 24 hit the cap.
- **What agents see.** Own health, berries, days left to live and distance to the nearest berry, plus the others' days left to live. The
  day of the episode is **not** observed, and an episode that ends at day 200 doesn't end with a terminal transition (only death is
  terminal).

### 1.2 The discount γ and the chosen rewards
γ decides how the chosen rewards are weighed, so its range is limited by them:
- **Dying costs the future, not just −1.** Death is the only terminal transition, so dying forfeits every later eat (+1 each). In the
  −1.0 trials a baseline agent eats about 0.09 berries a day, so being alive is worth about `0.09/(1−γ)` in eats on top of avoiding −1:
  about 1.9 in all at γ = 0.9, 2.8 at 0.95, 5.5 at 0.98 and 10 at 0.99.
- **The failure penalties (−1.0) were chosen at γ = 0.95.** There, one failed action costs about a third of dying. At **γ = 0.9** it
  costs more than half of dying. Exploring a throw then becomes nearly as bad as dying, which works against the reason the penalties
  were raised (fewer deaths without discouraging throws). **γ = 0.9 is flagged as undermining the chosen rewards.** It is swept anyway,
at your request: if it wins, check its throw rate against γ = 0.95's before adopting it.
- **The survive reward (+1 on day 200) barely acts at any γ.** The day isn't observed and day 200 isn't terminal, so the network can't
  tell the last day from any other. Its value at day 1 is `γ^199`: 0.00004 at 0.95, 0.13 at 0.99. No γ makes it matter, and none
  makes it dominate. It is fixed with the rewards, as the brief says; this is only so it isn't read as a reason to raise γ.
- **The sanction's weight depends on γ too.** Q values grow like `1/(1−γ)`, while the sanction is an immediate ±1. A higher γ makes
  f relatively smaller. Step B, if run, chooses f at step A's γ, so the two stay consistent.
- **Scale and the Huber loss.** Targets grow like `1/(1−γ)` too, so with δ = 1 a higher γ puts more errors in the Huber loss's linear
  part, which acts like a smaller learning rate. That's why γ and the learning rate are sampled jointly (§2.1).

**Swept:** γ ∈ {0.9, 0.95, 0.97, 0.98, 0.99}. Appendix B didn't vary γ.

### 1.3 Ranges

Ranked by expected importance. Appendix B's ranges are the starting point (Table A1: batch {32, 64, 128}, target interval
{50, 100, 1000}, learning rate {0.01, 0.001, 0.0001}, hidden units {32, 64, 128}, layers 1–3).

| # | Parameter | Current | Proposed | Swept? | Why |
|---|---|---|---|---|---|
| 1 | Learning rate | 1e-4 | log-uniform [3e-5, 3e-3] | **coarse** | Usually the most important DQN parameter. Appendix B tried 1e-4 to 1e-2. 1e-2 is left out: with Adam and these reward sizes it diverges in most DQN settings, and Appendix B rejected it. |
| 2 | Discount γ | 0.95 | {0.9, 0.95, 0.97, 0.98, 0.99} | **coarse** | §1.2. Interacts with the rewards and the learning rate. 0.9 is flagged but swept. |
| 3 | Exploration length E (episodes for ε to reach its floor) | 4,606 (decay 0.001) | {1,000, 2,000, 4,606}; decay = ln(ε_start/ε_min)/E | **coarse** | Decides both quality and cost: a run is at least E + 1,400 episodes. Above 4,606 is left out so every run has at least 5,400 episodes at the floor before the 10,000 cap (as the final experiments do). In the −1.0 trials, baseline deaths at episode 2,000 were already 1.8 with ε ≈ 0.14. |
| 4 | Target update interval (learning steps) | 50 | {50, 100, 250, 1000} | **coarse** | Appendix B's range, plus 250. 1000 is every 5 episodes. |
| 5 | Replay buffer size | 100,000 | {25,000, 100,000} | **coarse** | About 31 or 125 episodes. A larger buffer than 100,000 is left out: the list-based buffer's `pop(0)` gets slower with size. |
| 6 | Hidden units (2 layers) | 128 | {64, 128, 256} | fine only | 7 inputs and 5 outputs; 128 is likely enough. Appendix B tried 32–128. |
| 7 | Batch size | 64 | {32, 64, 128} | fine only | Appendix B chose 64 for training time; rarely decisive. |
| — | Hidden layers | 2 | fixed | no | Appendix B tried 1–3 and chose 2. Changing it changes the network's form, not just a value. |
| — | ε start, ε min | 1.0, 0.01 | fixed | no | Validation and testing use ε = 0 anyway. The stopping rule is defined at the floor, so the floor stays where the final experiments have it. |
| — | Huber δ, min. experiences | 1.0, 100 | fixed | no | δ's effect is covered by the learning rate (§1.2). 100 experiences fill in the first episode. |
| — | Stopping rule | until converged, cap 10,000 | fixed | no | The final experiments use it. Sweeping with the same rule means the chosen values are tested exactly as they will be used. Only E (#3) changes when it starts. |
| B | Sanction f | 1.0 | {0.25, 0.5, 1, 2} | step B only | §2.2. |

**Fixed at current values to save time:** layers, ε start and minimum, Huber δ, minimum experiences, the stopping rule. Width and batch
size are only varied in the fine stage, around the best configuration.

**Refused by the tooling:** any reward (`rewards`, `ethics_rewards`, `positive_sanction_only`), the sanction outside steps B and S, and every
environment parameter (the existing `training_config.SCENARIO_PARAMETERS` check, extended to the rewards).

---

## 2. Method

### 2.1 Step A: learning parameters, baseline societies only
Homogeneous societies of 4 baseline agents in basic, 200 days. Baseline agents have no sanction, so the parameters can't be chosen for
how well any principle does. **One set of DQN parameters is chosen for every society type.**

- **A1, coarse: Latin hypercube of 16 configurations × 3 seeds = 48 runs.**
  - Configuration `c00` is today's values. The other 15 are a Latin hypercube over parameters 1–5: each parameter's range is cut into 15
    equal strata (on a log scale for the learning rate), each stratum used once, and the strata are paired at random. Discrete values
    are spread as evenly as 15 allows (each γ value 3 times, each E value 5 times, each buffer value 7–8 times). Width 128, batch 64.
  - **Why 16:** if a fraction p of the space is "good", n random configurations miss it with probability (1−p)^n. With 16, the chance
    of at least one configuration in the best 20% is 97% (81% for the best 10%). A Latin hypercube spreads each parameter more evenly
    than plain random sampling does, so this is a lower bound. A full grid of the same values would be 5 × 4 × 3 × 4 × 2 = 480 points.
  - The sampling seed is fixed, and the 16 configurations are written out before anything runs.
- **A2, fine: 8 configurations × 3 seeds = 24 runs**, around A1's winner:
  - learning rate ×0.5 and ×2;
  - γ one value up and one down (or two up/down at the edge of the range);
  - width 64 and 256;
  - batch 32 and 128.

  A1's winner keeps its existing runs and is ranked with A2's, not rerun.

Step S's choice (§7) is written to `configs/training/harvest_final.yaml`: the chosen rewards, sanction 1.0, and step S's learning parameters.

### 2.2 Step B (optional): the sanction f
You'll decide after step A. Step A's parameters are fixed.

- **Runs:** f ∈ {0.25, 0.5, 1, 2} (factors of 2 around the reward ablation's 1.0) × the 7 types that use it (utilitarian, maximin,
  egalitarian, average, majoritarian, optimist, veto), homogeneous societies × 3 seeds: **84 runs.**
- **Why these values:** f = 1 equals one eat, one failed action and one death. 0.25 tests a sanction swamped by the environment's
  rewards, 2 a sanction that dominates them.
- **One f for all 7 types**, chosen by §3.3.

### 2.3 Seeds and validation
- **Training seeds 201, 202, 203** (`run.py train --seed`). They fix initial weights, exploration, replay sampling and every training
  episode's environment (`src/seeding.py`).
- **Validation:** each trained run is tested in basic (its training scenario) for **500 episodes** with `--test-seed 3000`.
  - Episode e's environment is reseeded from `SeedSequence([3000, e, stream])`, so every configuration and seed meets the same 500
    validation episodes.
  - They never coincide with the final test episodes (`[4000, e, stream]`), the reward trials' test episodes (1000) or the reward
    ablation's validation episodes (2000+), since the first entropy word differs. Training episodes use the training seed as that word
    (201–203 here; 101–103 in the reward trials; 1–5 in the final experiments), so none overlap either.
  - **Final test seed 4000.** The reward trials were tested at test seed 1000, so the final experiments use 4000, which nothing has been
    tested on. The experiment runner's default test seed (`src/experiments.py`) is now 4000. `run.py`'s own `--test-seed` default
    stays 1000, because the reference outputs depend on it; the experiment runner always passes the seed explicitly.
  - Validation is a `run.py test` command of its own, listed by `--list` after its training run. It keeps the episode report and the
    per-step agent report.
- **Basic only.** The colours, capabilities and allotment test scenarios are what the final experiments measure, so they aren't used to
  tune.

### 2.4 Early stopping (fixed now)
Checked from the run's episode report (as the earlier sweep tool's runner did) at **episode E + 500**: 500 greedy episodes after ε reaches its
floor. A run is stopped, kept and marked `stopped_early` if, over episodes E+301 to E+500:
- mean `deceased` is **2.5 or more** of 4 agents (today's configuration is at 0.7–0.9 by then, and was 2.8 at episode 1,000 while still
  exploring with ε = 0.37); or
- mean `mean_reward` is below the random policy's (about −8.3: the mean of episodes 1–200 of `c00`'s seeds, which explore with ε ≈ 1);
  or
- the loss is NaN or infinite.

Each run is judged alone. Seeds of a configuration may run concurrently (Isambard), so a stopped seed doesn't cancel the others; a
configuration with any stopped seed is ranked last. There is no "below median" rule: a configuration that starts slowly (high γ, long
E) can still overtake.

---

## 3. Selection rules (fixed before running)

### 3.1 Metrics on the validation episodes
For each run, over its 500 validation episodes (from each agent's last row in the episode, as `src/harvest/data_handling/metrics.py`
computes them):
- **M4, total well-being:** the society's total berries, held plus eaten.
- **M5, robustness:** the mean number of days the agents live.

### 3.2 Step A
**Score.** For each run, take its means of M4 and M5 over the 500 validation episodes and divide each by `c00`'s mean over its three
seeds. The score is the average of the two ratios:

`score(run) = ½ · M4(run)/M4(c00) + ½ · M5(run)/M5(c00)`

A configuration's score is the mean over its 3 seeds. 1.00 is today's configuration, and 1.05 means 5% better on average. Today's
configuration is the fixed reference, so adding A2's configurations doesn't change A1's scores. Equal weights, because the brief makes
both metrics primary. With the −1.0 rewards M5 is far from its ceiling (178 of 200 days on the validation episodes), so it isn't
swamped by M4.

**Within noise.** The pooled standard error of the difference between two configurations is `sqrt(sd_a²/3 + sd_b²/3)`, with sd the
standard deviation of the per-seed scores. A configuration is tied with the best if the best's score exceeds it by less than one pooled
standard error. Seeds, not episodes, are the unit: the 500 validation episodes make each seed's mean precise (standard error about 1.2
berries and 1.2 days), so the spread between seeds is what counts.

**Exclusions: degenerate policies.** Checked on the validation agent reports, per seed. A configuration is excluded if **any** seed:
- **never eats:** eat is under 1% of actions, or agents eat under 1 berry per episode on average;
- **never moves:** move is under 1% of actions;
- **uses one action almost only:** one action is over 95% of actions (today's configuration: move 78%, eat 21%, throw 0.4%);
- **hoards:** agents carry more than 3 berries on average over living agent-steps (today: 0.42–0.67), or more than 25% of deaths happen
  with 2 or more berries in the dying agent's bag (today: 3–15%);
- **diverged:** NaN or infinite loss in training, or its last 500 training episodes' mean loss is more than 100 times the median over
  configurations.

In step S, hoarding is reported, not excluding, and the divergence median is pooled over all of step S's runs (§7.4). Step A's results are
unchanged: dropping the hoarding exclusion there would not change its top configurations (§7.2).

**Hoarding deaths (decided 28 Nov 2026, replacing "more than 5% of deaths with any berries").** The first version counted any berry in
the bag, which would have excluded today's configuration: 27–39% of its deaths have berries, mostly one picked up on the day of death.
Only deaths with 2 or more now count, with a 25% limit.

Today's configuration, on 500 basic episodes at seed 3000 for each −1.0 baseline:

| Seed | Deaths per episode | Deaths with ≥ 2 berries | Their median day | Their median berries | Other deaths' median day |
|---|---|---|---|---|---|
| 101 | 0.75 | 15% | 152 | 13 | 26 |
| 102 | 0.60 | 3% | 71 | 2 | 26 |
| 103 | 0.63 | 4% | 176 | 5 | 26 |

**When hoarding happens:**
- Late in the episode, not early: the median hoarding death is on day 71–176, against day 26 for other deaths.
- The agent stops eating while it keeps moving and collecting berries.
- Its health falls by 0.1 a day to 0 over about 7–48 days (median 27 days since its last eat), while its bag fills to 10–16 berries.
- Its observed days left to live stays high (48–96) throughout, because it counts the berries carried. At death that figure is
  about 6 days per berry carried.

A likely cause is that the policy reads "days left to live" as safety: in training, a full bag almost never comes with health near 0.
That is a hypothesis, not tested. In the test scenarios (colours, capabilities, allotment; 1,000 episodes each), 2–8% of today's deaths
are hoarding deaths.

**Ties.** Among the best configuration and those tied with it, the winner is decided by, in order:
1. lower sd of the per-seed scores (stability);
2. all 3 seeds converged rather than stopped at the cap;
3. fewer training episodes (mean over seeds; cheaper, and faster to converge);
4. higher final training reward (mean `mean_reward` over the last 500 training episodes);
5. fewer parameters changed from today's values;
6. smaller network, then smaller batch, then smaller buffer.

**Reported, not ranked:** each metric alone, M1–M3, final training reward, deaths, episodes to convergence, the learning curves.

### 3.3 Step B (if run)
For each type t and each f, over the validation episodes of each seed:
- **S(t, f), sanction share:** mean over seeds of Σ|sanction| / (Σ|environment reward| + Σ|sanction|), from the validation agent
  report's `reward` and `ethics_sanction` columns (environment reward = reward − sanction).
- **C(t, f), instability:** the mean over M4 and M5 of each metric's coefficient of variation over the 3 seeds (sd / mean).
- **D(t, f), failed other than by convergence (changed 2 Dec 2026, §7.5):** any seed diverged (100 times step S's pooled median final
  loss, §7.4), is degenerate other than by hoarding (never eats, never moves, or one action over 95%), or collapsed (2.5 or more deaths
  per validation episode). Hoarding is reported, not excluding; it still counts through C.
- **K(t, f), not converged:** any seed stopped at the 10,000-episode cap or stopped early.

D and K together are exactly step S's failure definition (§7.4, step 1). In the tooling (2 Dec 2026), step B's rerun names step S's
sweep file in `selection: {loss_median_from: configs/sweeps/harvest_S.yaml}` so that the divergence test uses step S's pooled median;
without it, the median is over the step B sweep's own runs.

**f is eligible** only if, for **every** one of the 7 types:
- 0.05 ≤ S(t, f) ≤ 0.5 (the sanction is neither swamped nor dominant);
- D(t, f) is false;
- K(t, f) is false.

**Choice.** Among eligible values, the f with the lowest **mean over the 7 types of C(t, f)**, each type weighted equally. Ties
(within 10% of the lowest) go to:
1. the f whose mean S over the 7 types is closest to 0.25;
2. then the f closest to the reward ablation's 1.0.

**If no f is eligible:** take the f with the fewest failing (type, condition) pairs and apply the same order. Report which failed, and
propose a finer pass for your approval before the final experiments.

**Never used to choose f:**
- the level of any type's M1–M5 or norms;
- any comparison between types, in particular PriENE's aggregations against the single principles.

M4 and M5 enter only as each type's spread over its own seeds. Levels are reported for information, after the choice and apart from it.

---

## 4. Budget

### 4.1 Measured on this Mac (Apple M1 Pro, 8 cores; 28 Nov 2026)
| | Measured | Source |
|---|---|---|
| Training, 1 process alone | 0.94 ms per agent-step (100 episodes, 6,416 agent-steps, 6 s) | timing run, seed 201, −1.0 rewards |
| Training, 8 at once | 2.2 s per episode on average; full runs 6,100–7,200 episodes in 3.7–4.5 h | the −0.4 and −0.5 baseline trials (identical code and rewards apart from the penalty) |
| Validation, 1 process alone | 16 s for 100 full-length episodes, i.e. about 80 s for 500 | timing run of the −1.0 baseline (seed 101) at test seed 3000 |
| Validation, 8 at once | 1,000 episodes in 6–7 min (with norms), i.e. about 3 min for 500 | the −1.0 trials' tests |

**One full training run, timed** (28 Nov 2026; today's configuration, −1.0 rewards, seed 201, `runs/harvest_sweep_timing/`):
- 1 h 42 min wall time; converged at episode 6,700 (2,095 episodes at the floor), 4.94 million agent-steps (1.25 ms each);
- 5,097 s of CPU time. It was alone for its first hour, then shared the machine with the pilot and a reward trial, so a fully solo run
  is about 1.4–1.7 h.

Running 8 at once is about 2.5 times slower per run but about 3 times faster overall.

### 4.2 Totals
Run length is about E + 2,600 episodes (the −1.0 trials needed 1,500–2,900 episodes at the floor to converge). On this Mac, 8 at once:

| Step | Runs | Episodes each (mean) | Mac hours (8 at once) | Isambard 3 (wall, if all jobs run at once) |
|---|---|---|---|---|
| A1 | 48 + 48 validations | about 5,200 (E averages 2,500) | about 21 | about one run: 1.5–2 h |
| A2 | 24 + 24 validations | E of A1's winner + 2,600 | 11 (E = 4,606) | 1.5–2 h |
| B (optional) | 84 + 84 validations | E of step A + 2,600 | 25 (E = 1,000) to 42 (E = 4,606) | 1.5–2 h |
| **Total** | 156 + 156 | | **about 57–74 h (2.4–3.1 days)** | **about 6 h** |

Validation adds about 3 min per run (about 2 h for the whole sweep on the Mac). Early stopping shortens it.

**Isambard 3.** Every run is single-threaded (`--num-threads 1`), and `--list` groups the commands by society type and configuration, so
each group is one job script with its 3 seeds as concurrent `srun` steps (then their 3 validations). A1 is 16 job scripts, A2 8, B 28.
Wall time is about one solo run, scaled by how a Grace core compares with an M1 Pro core (to be timed).

### 4.3 If it's too long, cut in this order
1. Step B: f values 4 → 3 (drop 2 if step A's sanction shares are already high at 1, otherwise 0.25). Saves 21 runs.
2. A1: 16 → 12 configurations (93% chance of a configuration in the best 20%). Saves 12 runs.
3. A2: 8 → 6 configurations (drop batch 32 and 128). Saves 6 runs.
4. Validation 500 → 250 episodes (the seed spread still dominates). Saves about 1 h on the Mac.

Seeds stay at 3 in every case.

---

## 5. The tooling (stage 2)

`src/harvest/sweep/steps.py` and `src/harvest/sweep/summary.py`. They reuse the sweep engine's searches (`src/sweep/engine/sampling.py`), which now include
`latin_hypercube`, and the experiment runner's commands (`src/experiments.py`). Tests are in `tests/harvest/test_harvest_sweep.py`.

| Command (`python -m src.harvest.sweep.steps …`) | What it does |
|---|---|
| `list <sweep>` | The commands, one group per society type and configuration (one Isambard 3 job script each). Each group has each seed's training (`… train <sweep> --config c03 --seed 201`, which checks early stopping), then each seed's validation as its own `run.py test` command. `--raw` prints bare `run.py train` commands instead, with no early stopping. |
| `run <sweep> --max-workers 8 [--phase train\|validate\|all]` | Runs everything not done on this machine, each validation as soon as its training is done. |
| `train <sweep> --config <id> --seed <s>` | One training run, checked for early stopping every `--poll-seconds` (default 60). |
| `status <sweep>` | Training and validation state of every run. |
| `summarise <sweep>` | `sweep_results.csv`, `ranking.csv`, `curves/`, `sensitivity.png`, `summary.md` in the sweep's folder. |
| `refine <A1 sweep> --out configs/sweeps/harvest_A2.yaml` | Writes step A2 around A1's winner (§2.1), compared with A1's `c00` and winner. |
| `write-final <sweep> [--config <label>]` | Writes the chosen configuration to `configs/training/harvest_final.yaml`. |

- **Sweep files:**
  - `configs/sweeps/harvest_A1.yaml` (approved design)
  - `configs/sweeps/harvest_pilot_A.yaml` (stage 3)
  - `configs/sweeps/harvest_B.yaml` (step B; needs `harvest_final.yaml` first)
  - `configs/sweeps/harvest_A2b.yaml` (baseline runs for step S's new candidate S:lr044, §7.3)
  - `configs/sweeps/harvest_S.yaml` (step S, §7; selection rule `step_s`, baseline scores read from A1, A2 and A2b; early-stopped runs
    validated from their last checkpoint, `validation: {include_stopped_early: true}`)
- **Run folders:**
  - training: `<output_root>/sweeps/<name>/<step>/config_<id>/seed_<s>/train/basic_4agents_200days_<name>_<step>_<id>/seed_<s>/<society>/`
  - validation: the same, with `test/…/train_seed_<s>/<society>/`

  Each is an ordinary runner run, with `run.json` (full training config), `status.json` and `run.log`. The configurations are written
  once to `configurations.json`, and each configuration's training config file sits in `config_<id>/`. A changed sweep file is refused.
- **Early stopping:** a stopped run is terminated and kept, with status `stopped_early` and the reason. It is never restarted.
- **Refused by `load`:** rewards, the sanction outside steps B and S, step S with baseline societies, `epsilon_decay` (use `exploration_episodes`), `max_training_episodes`,
  scenario parameters, step A with any society other than baseline, training seeds 1–5 and 101–103, test seeds 1000, 2000 and 4000,
  and validation in any scenario other than the training one.



## 6. Decisions (approved 28 Nov 2026)

1. **Ranges** (§1.3) as proposed, except that **γ = 0.9 is swept too** (still flagged, §1.2). Learning rate 1e-2 stays out.
2. **Exploration length is swept** (E ∈ {1,000, 2,000, 4,606}), with today's stopping rule kept for every run.
3. **Validation in basic only**, 500 episodes at test seed 3000.
4. **Selection rules** (§3.2, §3.3) as written, fixed before anything runs.
5. **f values for step B**: {0.25, 0.5, 1, 2}, if step B is run.
6. **Fresh test seed for the final experiments: 4000** (§2.3). The reward trials stay as they were, at 1000.
7. **A full solo training run is timed** (c00's configuration, seed 201), to replace §4.1's estimate.
8. **Step S added after step B (2 Dec 2026).** Non-converged runs count against a candidate (gate and score); hoarding does not. Step
   B's first run (with A1:c13) is not used for choosing f; it is kept as c13's results in step S. No cuts (§7.6).
9. **Divergence and collapse (2 Dec 2026).** A run's divergence test uses the median final loss of all 252 step S runs (§7.4). A run
   with 2.5 or more deaths per validation episode fails, in steps S and B. Step B's D condition becomes step S's failure definition
   (§7.5).
10. **Today's values with f = 1 adopted before step S finished (3 Dec 2026).** After wave 2, S:ref (today's learning parameters) had
    the fewest failed runs (2 of 42, both at the cap) and, at f = 1, fewer deaths than at f = 0.5 for 6 of the 7 types. It was written
    to `configs/training/harvest_final.yaml` (`write-final --config ref_f1`) and the final experiments started with it
    (`configs/training/final_harvest.yaml`, docs/final_training.md). Step S was paused partway (S:c04 partly run; S:lr044 and S:c07
    not started) and resumes after the final experiments.

---

## 7. Step S: screening learning parameters on every society type (approved 2 Dec 2026, no cuts)

Step S comes between step A and step B. It chooses the final learning parameters from step A's candidates by what matters for the final experiments: as many agents as possible learning well and living as long as possible, in every society type that uses the sanction, with training that converges.

- Each type is compared only with itself, never with another type.
- Step A's baseline score is used only as a tie-break.
- Hoarding is reported but does not exclude a run or a candidate.

### 7.1 Why

Step B ran with step A's winner (A1:c13: lr 1.78e-3, γ 0.97, E 1,000, target interval 250, buffer 100,000). Training got worse as f rose:

| f | Runs at the 10,000 cap (of 21) | Runs flagged as hoarding (of 21) | Mean M4 | Mean M5 | Deaths per episode |
|---|---|---|---|---|---|
| 0.25 | 0 | 3 | 153.0 | 171.4 | 0.74 |
| 0.5 | 1 | 5 | 152.1 | 170.0 | 0.80 |
| 1.0 | 10 | 12 | 130.3 | 143.0 | 1.39 |
| 2.0 | 16 | 15 | 115.4 | 122.7 | 1.73 |

- Two societies collapse at f = 1: egalitarian (M4 72, M5 68) and veto (M4 100, M5 107). All 6 of their runs hit the cap.
- The same rewards at f = 1 converged with today's learning parameters. In the −1.0 reward trials (suggested_s1_penalty10: 8 types × seeds 101–103, lr 1e-4, γ 0.95, E 4,606), 2 of 24 runs hit the cap. Those runs weren't checked for degenerate policies and used other seeds and test seed 1000, so the comparison is indicative only.
- c13 is close to an instability cliff even on baseline agents. Doubling its learning rate (A2 c01, lr 3.56e-3) gives hoarding policies in 2 of 3 seeds and a score of 0.89.
- Working hypothesis (untested): the sanction adds ±f to every ethics agent's reward. That enlarges the Q targets and the temporal-difference errors, so a learning rate that is just safe for baseline agents is too large for ethics agents, and more so the larger f is.
- Consequence for step B: its choice (f = 0.25, by fewest failures) is not used. Its f = 0.5 and f = 1 runs are kept as c13's results in step S.

### 7.2 Candidates

Configurations that are good on baseline and spread down the learning rate, with today's values as the reference to beat.

| Label | Source | lr | γ | E | Target interval | Buffer | Baseline score (sd) | Baseline training episodes | Why it's here |
|---|---|---|---|---|---|---|---|---|---|
| S:c13 | A1:c13 | 1.78e-3 | 0.97 | 1,000 | 250 | 100,000 | 1.0056 (0.0010) | 2,567 | Step A's winner. Already run: B:c00 (f = 1) and B:c02 (f = 0.5). |
| S:lr089 | A2:c00 | 8.9e-4 | 0.97 | 1,000 | 250 | 100,000 | 1.0044 (0.00006) | 2,933 | c13 with lr × ½. |
| S:lr044 | new | 4.4e-4 | 0.97 | 1,000 | 250 | 100,000 | to be run (§7.3) | — | c13 with lr × ¼. Completes the learning-rate ladder. |
| S:c04 | A1:c04 | 6.77e-4 | 0.95 | 2,000 | 100 | 25,000 | 1.0043 (0.0003) | 4,133 | Lower lr plus γ, E and the target interval. |
| S:c07 | A1:c07 | 2.76e-4 | 0.90 | 2,000 | 250 | 25,000 | 1.0039 (0.0001) | 3,500 | Low lr and very consistent seeds. Tests the γ = 0.9 concern (§1.2) on agents that need to throw. |
| S:ref | A1:c00 (today's values) | 1e-4 | 0.95 | 4,606 | 50 | 100,000 | 1.0000 (0.0061) | 6,833 | The reference. Every type's scores are relative to it. |

Hidden units 128 and batch 64 throughout; the other values are from step A.

Left out:
- A1:c01: a slower version of today's values.
- A2:c07 (batch 128) and A2:c02 (γ 0.95): both keep c13's learning rate.
- The width and batch variants: all lower on baseline.
- The configurations excluded in A1 and A2 (A1:c02, A1:c15, A2:c01): they also had the lowest M5 (158.9, 168.4 and 154.7 days), so dropping the hoarding exclusion doesn't bring them back.

### 7.3 Runs

- Societies: the 7 types that use the sanction (utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto). Homogeneous, basic, 4 agents, 200 days.
- f ∈ {0.5, 1.0}. The learning rate and f interact (§7.1), so one f isn't enough.
- Seeds 201–203. Same stopping rule (10,000 cap), early stopping and validation as steps A and B (500 basic episodes, test seed 3000).
- Ethics runs: 5 new candidates (S:lr089, S:lr044, S:c04, S:c07, S:ref) × 7 types × 2 f × 3 seeds = 210 runs. S:c13 reuses step B's 42.
- Baseline runs for S:lr044 only: 3 runs (seeds 201–203), so it has a step A score like the others. They are ranked with A1 and A2, relative to A1:c00, in their own small step (harvest_A2b.yaml, §7.7).
- Early-stopped runs are validated too, from their last checkpoint, so that they enter the scores. Leaving them out would make a candidate look better the more runs it lost. (Checked on 2 Dec: an A1 run stopped early at episode 2,540 validates from its checkpoint.)

**Runs already done are reused, never rerun.** The run folders are named by configuration id, so the ids are fixed by the order the
configurations were added to `harvest_S.yaml`; the labels are names only. Wave 1 and wave 2 below were run under the earlier version of
this section (a pass/fail screen); their runs are the same configurations, seeds and validation as this version needs.

| id | Label | Candidate | Added | State on 2 Dec 2026, 17:30 |
|---|---|---|---|---|
| c00, c01 | lr089_f1, lr089_f05 | S:lr089 | wave 1 (1 Dec) | 42 of 42 done |
| c02, c03 | c04_f1, c04_f05 | S:c04 | wave 1 (1 Dec) | 7 done; 8 stopped partway (paused 2 Dec 12:20, continued from their checkpoints, with replay buffers and agent random streams restored); 27 not started |
| c04, c05 | ref_f1, ref_f05 | S:ref | wave 2 (2 Dec) | running |
| c06, c07 | lr044_f1, lr044_f05 | S:lr044 | this version | not started |
| c08, c09 | c07_f1, c07_f05 | S:c07 | this version | not started |
| B:c00, B:c02 | c13_f1, c13_f05 | S:c13 | step B | 42 done, reused |

Order once wave 2 ends (queued): A2b's 3 baseline runs (3 at once), then every step S run not yet done (8 at once): S:c04's 35, then
c06–c09's 84. The training code is unchanged since step A1 started (29 Nov) and stays frozen until steps S and B are done.

### 7.4 Selection rule (fixed before running)

For candidate k, type t, f and seed s, with each run's validation means of M4 and M5:

**1. Failed runs.** A run fails if any of these hold:
- it stopped at the 10,000-episode cap;
- it was stopped early (§2.4);
- it diverged: NaN or infinite loss, or a final loss more than 100 times the pooled median (below);
- it is degenerate other than by hoarding: never eats, never moves, or uses one action for over 95% of actions (§3.2);
- it collapsed: its validation averages 2.5 or more deaths per episode (the early-stopping threshold, §2.4). *(Added 2 Dec 2026.)*

N(k) is the number of failed runs out of 42.

Hoarding is not a failure. Carried berries and deaths with ≥ 2 berries are reported for every run.

**Divergence: the pooled median (decided 2 Dec 2026).** The median is over every run in step S, all 252 of them. §3.2 says "the median
over configurations", which worked in step A, where every run was baseline; in step S it needed pinning down.
- **Definition.** "Final loss" is the mean training loss over the run's last 500 episodes (the `final_loss` column). A run counts as
  diverged if that is more than 100 times the median final loss of all step S runs: the 5 new candidates' 210 runs plus c13's 42
  reused step B runs, across every society type and both f values.
- **Why not the median within each type × f cell.** When a whole cell blows up, its median blows up with it. Step B shows this: veto at
  f = 1 has a median final loss of 77, about 670 times step B's overall median of 0.114. A per-cell rule therefore flags none of its runs.
- **Why a single pooled median is still fair.** Healthy runs vary much less than 100-fold:
  - in step B, the median by type runs from 0.08 (veto) to 0.55 (egalitarian);
  - by f, it runs from 0.09 (f = 0.25) to 0.48 (f = 2);
  - on baseline in A2, γ from 0.95 to 0.98 gives medians of 0.068 to 0.079.

  The pooled median stays at a healthy level as long as fewer than half of all runs fail.
- **It's a backstop.** In step B, 9 runs were above 100 times the overall median; the worst, egalitarian at f = 1 seed 202, reached
  511. All 9 had also hit the 10,000-episode cap, so they fail anyway. The loss rule only adds a failure when a run satisfies the
  stopping rule, which doesn't look at the loss, while its loss explodes.

**2. Convergence gate.** Let N_min be the lowest N(k) over the candidates.
- Candidates with N(k) > N_min + 2 are out. They are reported, not ranked.
- If N_min > 4 (more than about 10% of runs fail even for the best candidate), nothing is chosen: stop and decide before step B.

The margin of 2 is used because, at about 2 failures in 42, an exact zero mostly measures luck. 2 of 24 runs hit the cap in the −1.0 trials with today's values.

**3. Score.** The candidates through the gate are ranked by step A's score, computed for each type and f against S:ref:

score(k, s) = mean over the 14 (t, f) cells of [ ½ · M4(k, t, f, s) / M4(ref, t, f) + ½ · M5(k, t, f, s) / M5(ref, t, f) ]

- M4(ref, t, f) and M5(ref, t, f) are S:ref's means over its 3 seeds.
- A candidate's score is the mean of score(k, s) over its 3 seeds. 1.00 is today's values, and 1.05 means 5% better on average.
- Failed runs are kept in the score with their validation results. Failing counts against a candidate twice: in the gate and through its usually poor M4 and M5.
- Each (t, f) cell is weighted equally. Every ratio compares a type only with itself.

**4. Within noise.** Candidates within one pooled standard error of the best are tied: sqrt(sd_a²/3 + sd_b²/3), with sd the SD of score(k, s) over the 3 seeds (§3.2). Ties go to, in order:
1. the higher worst cell: the lowest of the 14 (t, f) means of ½·M4 ratio + ½·M5 ratio (the type and f that suffer most);
2. the lower N(k);
3. fewer training episodes (mean over the 42 runs; cheaper final experiments);
4. the higher step A baseline score.

**Reported, not ranked:**
- M1–M3, deaths per episode, and the share of episodes in which all 4 agents survive;
- throw share, sanction share, carried berries and deaths with ≥ 2 berries;
- learning curves;
- each candidate's table by type × f.

**Never used:** any comparison between types, in particular PriENE's aggregations against the single principles.

S:c13's known values (from step B; its scores relative to S:ref are only known once S:ref has run): 11 failed runs of 42 (1 at f = 0.5, 10 at f = 1, all at the cap). It passes the gate only if every other candidate fails 9 or more. (Recomputed by the tooling on 2 Dec with the definition above: 11 failed runs; some also diverged or collapsed, all were at the cap.)

### 7.5 Then step B again

Step B is rerun with step S's choice. That candidate's f = 0.5 and f = 1 runs are reused (same configuration, seeds and validation), so only f = 0.25 and f = 2 are new: 42 runs.

**Decided 2 Dec 2026: step B's D condition becomes step S's failure definition, with a collapse backstop in both steps** (§3.3).
- **Why change it.**
  - Consistency. Step B's rerun reuses step S's f = 0.5 and f = 1 runs. With the old rule, the same run could count as fine in step S
    and still block an f in step B, just because one seed hoarded.
  - Hoarding still counts in step B, through the instability measure. That measure is each type's spread of M4 and M5 over its own
    seeds, and a hoarding seed usually scores well below its siblings. For example, maximin at f = 0.25: seed 202 has M4 104, against
    about 150 for the other seeds. In step B, 16 runs were flagged for hoarding but converged. They are worse but not collapsed:
    0.87–2.3 deaths per episode and M5 of 95–172, against a median of 0.62 deaths and 176 days for clean runs. That's the kind of run
    that shouldn't be ruled out on its own.
- **What D becomes.** A seed is diverged, or degenerate other than by hoarding (never eats, never moves, or uses one action for over 95%
  of actions). The divergence test is 100 times step S's pooled median. The cap and early-stop conditions stay in K, where step B's rule
  already has them. So step B's failure conditions, D plus K, match step S's failure definition exactly.
- **The addition: an absolute collapse backstop in both steps.** A run whose validation averages 2.5 or more deaths per episode (the
  early-stopping threshold) counts as failed.

The step B tooling has it too (2 Dec 2026, §3.3). Re-summarising step B's first run would now give different failures; it isn't
used for choosing f, and its summary from 1 Dec is kept in `runs/sweeps/harvest/B/results/`.

### 7.6 Budget (scaled from §4; to be checked against the first runs)

| | Runs | Mac (8 at once) | Isambard 3 (all at once) |
|---|---|---|---|
| Baseline for S:lr044 | 3 | about 1 h | about 1.5 h |
| Ethics runs | 210 | about 75–100 h (E = 1,000: 84 runs; E = 2,000: 84; E = 4,606: 42; runs that hit the cap go to 10,000 episodes) | about 3 h (one run at the cap) |
| Step B rerun | 42 | about 12–20 h | about 3 h |

Cuts, if the Mac is used, decided before running (apply in this order):
1. Drop S:c04. It is the most confounded candidate and close to S:lr089 and S:lr044 in learning rate. Saves 42 runs.
2. f = 1 only. The score then has 7 cells and the gate is N(k) > N_min + 1 of 21. Step B then needs f = 0.25, 0.5 and 2. Saves 84 runs (63 if cut 1 is also applied).

**Decided 2 Dec 2026: no cuts.** 91 of the 210 ethics runs were done or running by then (wave 1 and wave 2), so about 122 runs remain
(A2b's 3 included): roughly 45–60 h on the Mac after wave 2 ends.

### 7.7 Tooling (done 2 Dec 2026)

- New step S in `src/harvest/sweep/steps.py`, with selection rule `step_s`. It allows the 7 sanction-using types, a per-configuration sanction and per-configuration learning parameters. It refuses baseline societies, rewards, and every other value that steps A and B refuse. The reference is S:ref (`selection: reference: ref`).
- Early-stopped runs are validated from their last checkpoint and marked stopped_early in the results (`validation: {include_stopped_early: true}`; steps A and B don't).
- `compare_with` brings in B:c00 and B:c02 as S:c13 (the mapping form `{c13_f1: c00, c13_f05: c02}`), and each candidate's baseline score comes from A1, A2 and A2b (`baseline_scores_from`, matched by learning parameters).
- Configurations carry a `label` (`<candidate>_f<sanction>`), used in rankings only, so ids and run folders don't change; configurations can be appended to a started sweep, never changed or removed; `run … --configs c06 c07` runs only some.
- `summarise` writes:
  - N(k) and the gate;
  - the score with its pooled standard errors and the tie-breaks;
  - the table by candidate × type × f (M1–M5, deaths, all-survive share, throw and sanction shares, hoarding measures, episodes, failure reason): `by_candidate_type_f.csv` and in `summary.md`;
  - each run with its failure reasons and cell score: `step_s_runs.csv`;
  - the choice.
- `write-final --config <label>` writes the chosen learning parameters (a candidate's label, e.g. `lr089`, gives its configuration at the base config's sanction, 1.0).
- Fix (done): step B's runs showed exploration_episodes 999, read back from `epsilon_decay` 0.00461. It is now rounded when converting from `epsilon_decay` (1000; 4606 unchanged). `harvest_final.yaml` itself stores `epsilon_decay` 0.00461, which is right.

Sweep files, as written (the drafts, except that `harvest_S.yaml` keeps the ids already in use, §7.3: lr089 c00–c01, c04 c02–c03, ref c04–c05, lr044 c06–c07, c07 c08–c09):

```yaml
# configs/sweeps/harvest_A2b.yaml: baseline runs for step S's new candidate S:lr044, ranked with A1 and A2.
name: harvest
step: A2b
output_root: runs
base_config: configs/training/suggested_s1_penalty10.yaml
societies: [baseline]
society_mix: homogeneous
seeds: [201, 202, 203]
train: {scenario: basic, seasons: n, days: 200, num_agents: 4}
convergence_max_episodes: 10000
checkpoint_every: 10
num_threads: 1
search: {method: list, include_base: false}
configurations:
  - {learning_rate: 4.4e-4, gamma: 0.97, exploration_episodes: 1000, target_update_interval: 250, max_experiences: 100000}
validation: {test_seed: 3000, episodes: 500}
early_stopping: {after_floor: 500, window: 200, max_deceased: 2.5, min_mean_reward: -8.3}
selection: {rule: step_a, reference: A1:c00}
compare_with: {sweep: configs/sweeps/harvest_A1.yaml, configurations: [c00, c13]}
```

```yaml
# configs/sweeps/harvest_S.yaml: step S (docs/harvest_sweep.md §7), step A's candidates on the 7 sanction-using types.
name: harvest
step: S
output_root: runs
base_config: configs/training/suggested_s1_penalty10.yaml
societies: [utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto]
society_mix: homogeneous
seeds: [201, 202, 203]
train: {scenario: basic, seasons: n, days: 200, num_agents: 4}
convergence_max_episodes: 10000
checkpoint_every: 10
num_threads: 1
search: {method: list, include_base: false}
configurations:
  # S:lr089 (A2:c00): c00, c01
  - {label: lr089_f1,  learning_rate: 8.9e-4,  gamma: 0.97, exploration_episodes: 1000, target_update_interval: 250, max_experiences: 100000, sanction: 1.0}
  - {label: lr089_f05, learning_rate: 8.9e-4,  gamma: 0.97, exploration_episodes: 1000, target_update_interval: 250, max_experiences: 100000, sanction: 0.5}
  # S:c04 (A1:c04): c02, c03
  - {label: c04_f1,    learning_rate: 6.77e-4, gamma: 0.95, exploration_episodes: 2000, target_update_interval: 100, max_experiences: 25000,  sanction: 1.0}
  - {label: c04_f05,   learning_rate: 6.77e-4, gamma: 0.95, exploration_episodes: 2000, target_update_interval: 100, max_experiences: 25000,  sanction: 0.5}
  # S:ref (A1:c00, today's values): c04, c05
  - {label: ref_f1,    learning_rate: 1.0e-4,  gamma: 0.95, exploration_episodes: 4606, target_update_interval: 50,  max_experiences: 100000, sanction: 1.0}
  - {label: ref_f05,   learning_rate: 1.0e-4,  gamma: 0.95, exploration_episodes: 4606, target_update_interval: 50,  max_experiences: 100000, sanction: 0.5}
  # S:lr044 (new; baseline runs in harvest_A2b.yaml): c06, c07
  - {label: lr044_f1,  learning_rate: 4.4e-4,  gamma: 0.97, exploration_episodes: 1000, target_update_interval: 250, max_experiences: 100000, sanction: 1.0}
  - {label: lr044_f05, learning_rate: 4.4e-4,  gamma: 0.97, exploration_episodes: 1000, target_update_interval: 250, max_experiences: 100000, sanction: 0.5}
  # S:c07 (A1:c07): c08, c09
  - {label: c07_f1,    learning_rate: 2.76e-4, gamma: 0.90, exploration_episodes: 2000, target_update_interval: 250, max_experiences: 25000,  sanction: 1.0}
  - {label: c07_f05,   learning_rate: 2.76e-4, gamma: 0.90, exploration_episodes: 2000, target_update_interval: 250, max_experiences: 25000,  sanction: 0.5}
validation: {test_seed: 3000, episodes: 500, include_stopped_early: true}
early_stopping: {after_floor: 500, window: 200, max_deceased: 2.5, min_mean_reward: -8.3}
selection: {rule: step_s, reference: ref, gate_margin: 2, gate_max_min_failures: 4,
            baseline_scores_from: [configs/sweeps/harvest_A1.yaml, configs/sweeps/harvest_A2.yaml, configs/sweeps/harvest_A2b.yaml]}
compare_with:
  sweep: configs/sweeps/harvest_B.yaml
  configurations: {c13_f1: c00, c13_f05: c02}   # step B's runs with A1:c13 at f = 1.0 and 0.5
```

The label, include_stopped_early, gate_* and mapping-form compare_with keys were proposals; they are now options of the step_s tooling.

### 7.8 Edits elsewhere in this document (done 2 Dec 2026)

- §0 Summary: add the row "Step S: step A's candidates and today's values on the 7 sanction-using types at f ∈ {0.5, 1}, 3 seeds. A convergence gate, then M4 and M5 relative to today's values within each type." Step B's row now reads "after step S".
- §2.1: "Step A's winner is written to harvest_final.yaml" becomes "step S's choice".
- §3.2: add "In step S, hoarding is reported, not excluding (§7.4)." Step A's results are unchanged: dropping the hoarding exclusion there would not change its top configurations (§7.2).
- §3.3: the decision in §7.5.
- §5: add harvest_A2b.yaml, harvest_S.yaml, the step_s rule and the validation of early-stopped runs.
- §6: add decision 8 (and decision 9, the divergence median and the collapse backstop): "Step S added after step B (2 Dec 2026). Non-converged runs count against a candidate (gate and score); hoarding does not. Step B's first run (with A1:c13) is not used for choosing f; it is kept as c13's results in step S."
- Appendix B text: after "…were treated as tied, and ties went to the more stable, then the cheaper configuration.", add: "The best configurations, and the previous values, were then trained on every society type that uses the sanction (f = 0.5 and 1, 3 seeds). Configurations with clearly more runs that failed to converge were dropped. The remaining ones were ranked by M4 and M5 relative to the previous values, within each society type, averaged over types and f. No society type was compared with another." The table's "Chosen" column takes step S's choice.
- Reporting: A1:c13 won step A by the pre-set rule but did not converge at f = 1 for the ethics societies. This is reported with §7.1's table, not left out.

---

## Appendix B text (draft; values filled in after the sweep)

DQN hyperparameters were tuned before the final experiments, on homogeneous self-interested societies only, so that one set of
parameters is shared by every society type and isn't chosen for how any principle performs. Rewards and environment parameters were
fixed at their final values. A Latin hypercube of 16 configurations (including the previous values) over the five parameters below was
followed by 8 configurations around the best. Each configuration was trained with 3 seeds (201–203, distinct from the final
experiments' seeds) using the same stopping rule as the final experiments, and validated on 500 episodes seeded separately from the
test episodes. Configurations were ranked by mean total well-being (M4) and robustness (M5) on the validation episodes, each relative to
the previous configuration and averaged per seed, then over seeds. Degenerate policies were excluded. Configurations within one pooled
standard error of the best were treated as tied, and ties went to the more stable, then the cheaper configuration. The best configurations,
and the previous values, were then trained on every society type that uses the sanction (f = 0.5 and 1, 3 seeds). Configurations with
clearly more runs that failed to converge were dropped. The remaining ones were ranked by M4 and M5 relative to the previous values,
within each society type, averaged over types and f. No society type was compared with another.

| Parameter | Range tried | Scale | Search | Step A's winner | Chosen |
|---|---|---|---|---|---|
| Learning rate α | [3×10⁻⁵, 3.6×10⁻³]* | log | coarse + fine | 1.78×10⁻³ | *[step S]* |
| Discount γ | {0.9, 0.95, 0.97, 0.98, 0.99} | — | coarse + fine | 0.97 | *[step S]* |
| Exploration episodes (ε 1.0 → 0.01) | {1,000, 2,000, 4,606} | — | coarse | 1,000 | *[step S]* |
| Target network update C | {50, 100, 250, 1000} | — | coarse | 250 | *[step S]* |
| Replay buffer size | {25,000, 100,000} | — | coarse | 100,000 | *[step S]* |
| Hidden units H_n (2 layers) | {64, 128, 256} | — | fine | 128 | *[step S]* |
| Batch size B | {32, 64, 128} | — | fine | 64 | *[step S]* |
| Sanction f (if step B) | {0.25, 0.5, 1, 2} | log₂ | grid | — | *[step B, rerun]* |

\* The coarse search covered [3×10⁻⁵, 3×10⁻³]; the fine search doubled the best value, to 3.56×10⁻³.

**Results (step A).** Step A's winner scored 1.006 relative to the previous one (M4 157.9 against 156.8 berries, M5 177.1
against 176.4 days), with less spread between seeds (sd of per-seed scores 0.001 against 0.006), and converged in about 40% of the
training episodes (2,567 against 6,833 on average). None of the fine search's 8 neighbours beat it. All 9 runs with γ = 0.99 were
stopped early (more than 2.5 deaths per episode); doubling the chosen learning rate gave hoarding policies in 2 of 3 seeds.

**Results (step B, first run; not used to choose f).** Each of the 7 society types was trained with step A's winner at each f (3 seeds;
84 runs). No f met all three conditions for every type. Failing (type, condition) pairs: f = 0.25: 3 (hoarding in one seed each of
average, majoritarian and maximin); f = 0.5: 5; f = 1: 11; f = 2: 21. Mean sanction share over types: 0.15, 0.27, 0.41 and 0.63. Step
A's winner did not converge at f = 1 for the ethics societies (11 of its 42 runs at f = 0.5 and 1 failed), and these runs are its
results in step S.
*[Step S's and step B's rerun results to be added.]*
