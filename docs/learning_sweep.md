# Learning-parameter sweep: one method for every environment

Approved on 3 Dec 2026 and implemented (stage 2; §13 lists the commits). The user guide is §11, and Appendix B's text and table are
§12. Stage 3, the pilot (§10), hasn't been run (only the smoke runs); running the sweep on Isambard 3 is in docs/isambard3.md §2. §0–§10 are the design as approved, with the decisions of §9.

> **Since then (4 Dec 2026).** The engine is the only sweep code: the earlier tool (`spec.py`, `runner.py`, `run.py`, `summarise.py`)
> and harvest's earlier steps A1–S (`harvest.py`, `harvest_summary.py`) were removed, with their results. The plug-ins are in
> `src/sweep/environments/` (`harvest.py`, `fruit_market.py`, their data files in `data/`; until 7 Dec 2026 they were in
> `src/harvest/sweep/` and `src/fruit_market/sweep/`), a sweep writes into
> `runs/<environment>/<environment>_sweep_<name>/` (docs/data_layout.md), and Fruit Market's flag is `--fruit-market`. Commons Harvest
> (14 Dec 2026) has its own plug-in, `commons_harvest.py`, flag `--commons-harvest`; both Melting Pot plug-ins share
> `src/sweep/environments/melting_pot.py` (docs/commons_harvest_design.md §9). Harvest's
> random-policy reward can no longer be measured (it used the removed scripted-policy check); its measured value stays in
> `src/sweep/environments/data/harvest.json`. Names below are as they were when this was written.
>
> **Step S (17 Dec 2026).** Harvest's chosen learning parameters (A1:c04, chosen on baseline societies alone) made ethics societies
> collapse in the sanction calibration's stage 3. The engine now has a step S, the screen: candidates trained on every ethics society at
> f = 1 and 2, one set of learning parameters chosen for all of them. This changes §4.1's rule that the sweep trains baseline societies
> only. Design, decisions and commands are in §16.

**Read for this:** `src/sweep/` (spec.py, runner.py, run.py and summarise.py, the generic modules used by Fruit Market;
harvest.py and harvest_summary.py for harvest steps A1, A2, S and B); `docs/harvest_sweep.md` (now Appendix D);
`docs/fruit_market_sweep.md` (now Appendix C); `src/training_config.py`; `src/experiments.py`; `src/final_runs.py`; `src/run_record.py`; `src/convergence.py`; `run.py`;
`src/fruit_market/` (model.py, scripted.py); the reward checks (removed 4 Dec 2026).

---

## 0. Summary

| | Proposal |
|---|---|
| What changes | One sweep engine (`src/sweep/engine/`), with one small plug-in per environment (`src/harvest/sweep/plugin.py`, `src/fruit_market/sweep/plugin.py`, later Clean Up's; the contract and registry in `src/sweep/environments/`). The engine does everything the method in §1 describes. A plug-in only says what is specific to its environment (§4). |
| Reused | Harvest's run layout, launching, resuming, early stopping, validation, scoring and ties (`src/harvest/sweep/steps.py`, `summary.py`), which are already closest to the method. The Latin hypercube and list sampling from the earlier tool's `spec.py` (now `src/sweep/engine/sampling.py`). The run records, statuses and stop handling from `src/run_record.py` and `run.py`. Freezing and job scripts from `src/final_runs.py`. |
| Retired (kept readable) | The stdin-prompt runner (`runner.py`, `run.py`) and Fruit Market's training-based selection (`summarise.py`). Their commands become aliases, and their results stay readable. |
| Training configs | `TrainingConfig` is split into learning parameters, rewards and sanction. A composed config is `<env>_learning.yaml` + a rewards file + a sanction file. Every existing file still loads to an identical config (§3.1). |
| Commands | `python run.py sweep --harvest|--fruit-market [--step A1|A2] [--workers N] [--dry-run] [--status] [--summarise] [--list] [--write-final [--config L]] [--smoke]` (§5). |
| Storage | `runs/<env>/<env>_sweep_<sweep>/<step>/config_<id>/seed_<s>/{train,validate}/` (§6; `sweeps/<env>/<sweep>/` until 4 Dec 2026, when the earlier sweeps' results were deleted). |
| Effort | About 13 commits, about 4–6 days of work, plus the pilot (§8). |
| **Decisions needed** | §9: the stale reference hashes; how stage 2 can commit while the frozen final runs are queued; Fruit Market's budget and early-stopping episode; Fruit Market's validation length. |

---

## 1. The shared method, and where it differs from the approved harvest and Fruit Market rules

The method in the brief is followed as written. Where it differs from what was approved for harvest (Appendix D, 28 Nov)
or Fruit Market (Appendix C, 13 Nov), the new sweep follows the brief. The old rules stay available only to
re-summarise old results (the regression check, §7).

| Part | Brief (new sweep) | Harvest step A (approved) | Fruit Market step A (approved) |
|---|---|---|---|
| Coarse parameters | lr (log-uniform), γ, E, target interval, buffer | same | lr, γ, target interval, buffer, **ε_min**; E derived from the budget, not swept |
| Fine only | hidden units, batch | same | same |
| A1 | Latin hypercube, N = 16, c00 = current values | same | **random search, 12** |
| A2 | lr ×0.5/×2, γ ±1 value, width and batch either side (8) | same | **6**: lr, the most important parameter ±1, batch, width, cut to 6 |
| A3 | none | none | **confirmation at 600 episodes** |
| Training seeds | 201–203 | same | **1–3** (the pilot) |
| Training length | until converged, cap 10,000, or the environment's stated budget | until converged, cap 10,000 | **300 episodes**, ε floor at 70% |
| Early stopping | at E + 500, the environment's failure check, each seed alone | same (deaths ≥ 2.5, reward below random, NaN) | **episode 100**, below random / degenerate / NaN; **the configuration's other seeds are cancelled** |
| Validation | fixed episodes at seed 3000, ε = 0, no learning | 500 episodes at 3000 | **none: the last 50 training episodes** |
| Score | mean over primary metrics of run/c00, averaged over seeds | ½·M4/M4(c00) + ½·M5/M5(c00) | **raw substrate reward** (not relative) |
| Exclusions | any seed degenerate or diverged | same | same, plus a "never trades" flag (not an exclusion) |
| Ties | 1 SE; lower sd; all converged; fewer episodes; fewer changes; smaller network, batch, buffer | the same, plus **higher final training reward** 4th | lower sd; not never-trading; earlier convergence; fewer changes; smaller |

**Consequences**
- **Harvest:** the brief's method is harvest's approved step A, minus one tie-break (final training reward). A new harvest sweep run
  with the new engine would rank the existing A1 almost identically. The regression check (§7) re-ranks A1 and A2 with the old rule set
  and must match exactly.
- **Fruit Market:** a real change. Selection moves from the last 50 training episodes to validation episodes, the score becomes relative
  to c00 with two metrics, and E is swept. Fruit Market's approved design hasn't been run beyond the pilot, so nothing already run is
  overturned. Its budget needs a decision (§4.2, §9).

**Interpretations, for approval:**
1. **"Diverged":** NaN or infinite training loss, or a final loss (mean of the last 500 training episodes, or the last 20% of a
   budgeted run) over 100 times the median of the step's runs. That's harvest's rule; the brief doesn't define it.
2. **"A configuration with any stopped seed ranks last":** it stays in the ranking below every unstopped configuration, as harvest
   does now. Its other seeds still run (Isambard runs them concurrently), unlike Fruit Market's approved rule, which cancelled them.
3. **"All seeds converged" (tie-break 3):** a seed that stopped at the cap or at the budget counts as not converged. For a budgeted
   environment (Fruit Market), every run stops at the budget, so this tie-break is skipped there.
4. **"The smaller network, batch and buffer" (last tie-break):** compared in that order.

---

## 2. Where the method's parts are now

"Shared" means used by both environments. ✓ reusable as is; ◐ reusable after the refactor named; ✗ replaced.

| Part | Now | Reuse | Refactor that makes it shared |
|---|---|---|---|
| Sweep file loading, refusals | `harvest.py: load()` (harvest keys, rewards and sanction refused outside S/B, reserved seeds); `spec.py: load()` (scenario parameters refused via `training_config.check_parameter_names`) | ◐ | `engine/spec.py`: one loader. Its refusals: rewards, sanction, scenario parameters, non-baseline societies, forbidden seeds. The plug-in gives the environment and settings, never the file. |
| Sampling (Latin hypercube, random, grid, list) | `spec.py: latin_hypercube, _expand, _sample` (shared already; harvest imports it) | ✓ | moved to `engine/sampling.py` unchanged (A1's configurations must sample identically, §7) |
| Exploration length E ↔ decay | `harvest.py: exploration_decay, floor_episode, exploration_episodes`; `training_config.compressed_epsilon_decay` (Fruit Market) | ◐ | `engine/exploration.py`; E in episodes for every environment; the compressed form becomes "E chosen as a fraction of the budget" in the Fruit Market plug-in |
| Folder layout | harvest: `<root>/sweeps/<name>/<step>/config_<id>/seed_<s>/{train,test}/<condition>/<seed>/<society>` (the experiment runner's); generic: `<root>/<scenario>/<step>/<id>/<type>/seed<s>/` | ◐ | the `--run-folder` option (built for the final runs) gives the brief's flat `config_<id>/seed_<s>/{train,validate}/`, with `checkpoint/` and `reports/` inside |
| Run records | `src/run_record.py` (run.json with commit, versions, machine; status.json; run.log): harvest and the final runs; the generic runner writes its own run.json | ◐ | run_record everywhere; the generic runner's record retires |
| Launching, resuming, statuses | harvest: `train_one/run_all` over `experiments.launch`; final runs: `final_runs.Launcher`, `run()`; generic: `SweepRunner` (stdin prompt answers) | ◐ | `src/process_pool.py`, one runner shared by the sweep, the experiment runner and the final runs (§3.5) |
| Early stopping | harvest: `early_stop_reason` at E + after_floor, polling the report; generic: `runner.early_stop_reason` at a fixed episode | ◐ | `engine/early_stopping.py`: the shared trigger (episode E + 500, poll, stop gracefully with SIGTERM, record why); the plug-in's failure check |
| Validation | harvest: a `run.py test` per run at test seed 3000 (`validation` block); Fruit Market: none | ◐ | engine: one validate step per run; the plug-in gives the command flags |
| Metric extraction | `harvest_summary.validation_metrics` (+ `data_analysis/shared/loading.episode_metrics`); `summarise.run_metrics` (training reports) | ◐ | the metrics interface (§3.3) |
| Degeneracy checks | `harvest_summary.degenerate_reasons`; `summarise.run_metrics` (action shares, grappling, NaN) | ◐ | the degeneracy interface (§3.4) |
| Scoring, ties | `harvest_summary.add_scores, rank_step_a`; `summarise.rank_step_a` (different rule) | ◐ | `engine/selection.py`: the brief's rule; the old rules kept as named rule sets for the regression (§7) |
| Refinement (A2) | `harvest.py: refine` | ◐ | `engine/refine.py`, the brief's A2 rule; reads the parameter grids from the plug-in |
| Summaries, plots | `harvest_summary` (sweep_results, ranking, curves, sensitivity, summary.md); `summarise` (its own) | ◐ | `engine/summary.py`, from harvest_summary's, reading the standard metric tables |
| write-final | `harvest.write_final` (a whole training config, marked final) | ◐ | writes only the learning parameters, to `configs/training/<env>_learning.yaml`, with provenance (§3.1) |
| list, status | `harvest.list_commands, status_table`; `final_runs.job_scripts` (one Slurm script per group, concurrent srun steps) | ◐ | `--list` groups by configuration and writes job scripts with the final runs' generator |
| Freezing | `final_runs.freeze / check_frozen` (commit, hashes, versions, refusals) | ◐ | `src/freezing.py`, shared by the final runs and the sweep (§6.2) |
| Steps S and B (harvest), Fruit Market step B | `harvest.py`, `harvest_summary.py`, `summarise.rank_step_b` | — | out of scope (they sweep the sanction or use ethics societies). They stay where they are, on the shared runner and metrics, with their commands unchanged. |

---

## 3. Refactors

Each keeps training, testing and environment behaviour unchanged: the reference outputs must match after every commit (see §9.1 on
the reference hashes).

### 3.1 `TrainingConfig`: learning parameters, rewards, sanction

- **Why:** the sweep must write only learning parameters, and the final experiments compose them with the environment's fixed rewards
  and sanction. Today one file mixes all three, and harvest's sweep refuses reward keys by listing them.
- **The split** (`src/training_config.py`):
  - `LEARNING_PARAMETERS`: learning_rate, gamma, batch_size, hidden_units, huber_delta, min_experiences, max_experiences,
    target_update_interval, epsilon_start, epsilon_min, epsilon_decay, max_training_episodes;
  - `REWARD_PARAMETERS`: rewards, ethics_rewards, positive_sanction_only (harvest only; Fruit Market's reward is the substrate's own);
  - `SANCTION_PARAMETERS`: sanction.

  `TrainingConfig` itself is unchanged: same fields, same `to_dict()`, same checkpoint settings. That's what keeps every checkpoint
  loading and every recorded setting matching.
- **Composed configs:** a file of the form

  ```yaml
  compose:
    learning: configs/training/harvest_isambard.yaml     # learning parameters only
    rewards: configs/training/rewards/suggested_s1_penalty10.yaml   # rewards, ethics_rewards (harvest)
    sanction: configs/training/sanctions/harvest.yaml    # sanction (or sanction: 1.0 inline)
  ```

  `tc.load()` builds the same `TrainingConfig` a single file would. Each part is checked to hold only its own keys. Single files load
  exactly as now.
- **New helpers:** `tc.split(config) -> (learning, rewards, sanction)` dicts and `tc.compose(learning, rewards, sanction)`.
  `write_final` writes the learning part only, marked final, with provenance (sweep, step, configuration, commit, date, ranking file).
- **Files:** `src/training_config.py`; new `configs/training/rewards/` and `configs/training/sanctions/`, holding copies split out of
  `harvest_final.yaml` and `fruit_market.yaml`. Existing files aren't edited.
- **Tests:**
  - every existing file under `configs/training/` loads to the same config as before;
  - splitting then composing gives back the same config;
  - a composed `harvest_final` equals today's `harvest_final.yaml`;
  - each part refuses keys from the others.
- **Risk:** none to existing results, since loading of existing files doesn't change.
- **Not in this task:** switching the frozen final experiment to composed files. `final_harvest` stays frozen as it is. Later experiments
  may use composed configs, and `final_runs` will accept one with a final-marked learning part.

### 3.2 One sweep engine and the plug-in interface

`src/sweep/engine/`:

| Module | What it does |
|---|---|
| `spec.py` | the sweep file and its refusals |
| `sampling.py` | Latin hypercube, random, grid, list (moved from `spec.py`) |
| `exploration.py` | E ↔ decay |
| `pipeline.py` | A1 → A2 → write-final, `pipeline_state.json` |
| `early_stopping.py` | the shared trigger |
| `selection.py` | score, exclusions, ties, rule sets |
| `refine.py` | builds A2 |
| `summary.py` | summaries and plots |
| `cli.py` | `run.py sweep` |

`src/sweep/environments/` holds the plug-ins, with a registry `ENVIRONMENTS = {"harvest": ..., "fruit_market": ...}`.

The plug-in interface (`environments/base.py`, an abstract class):

```python
class Environment:
    name: str                          # "harvest"
    flag: str                          # "--harvest"
    training_settings: dict            # scenario and fixed settings, e.g. {scenario: basic, num_agents: 4, days: 200, seasons: n}
    reward_config: str                 # the rewards (and, for harvest, the sanction file the final experiments use), read-only
    base_learning: str                 # c00: the learning parameters today
    ranges: dict                       # narrowed ranges, each with a reason; defaults otherwise (engine.DEFAULT_RANGES)
    budget: dict                       # {until_converged: true, cap: 10000} or {episodes: 300}
    validation: dict                   # {episodes: 500}
    primary_metrics: list              # e.g. ["M4_total", "M5_days"]
    data_file: str                     # the plug-in's measured data, e.g. the random policy's reward (frozen with the sweep)

    def train_flags(self) -> list      # run.py train flags for the training settings
    def validate_flags(self) -> list   # run.py test flags for validation
    def episode_metrics(self, run_folder) -> DataFrame   # §3.3
    def degenerate(self, run_folder, metrics) -> list    # §3.4: the environment's own reasons
    def failure(self, training_report, values) -> str | None   # the early-stopping check
    def measure_random_policy(self) -> dict              # writes data_file (python run.py sweep --harvest --measure-random)
```

**What it replaces:**
- harvest.py's sweep-file handling, run planning, `train_one`/`run_all`, `refine`, `write_final` and `list_commands` for step A;
- harvest_summary's `collect`, `add_scores`, `rank_step_a`, the plots and `write_markdown`;
- spec.py's `Sweep`/`Run`, runner.py, run.py and summarise.py.

**What stays:** harvest steps S and B (`harvest.py` and `harvest_summary.py` keep their S and B code), calling the engine's runner,
metrics and summaries instead of their own copies. `python -m src.sweep.harvest …` (now `python -m src.harvest.sweep.steps …`) and `python -m src.sweep.run …` keep working: the
step A paths call the engine, and the generic module paths are aliases that print a deprecation line. (4 Dec 2026: the earlier tool,
`python -m src.sweep.run …`, and Fruit Market's pilots were removed.)

**Risk:**
- Harvest's existing A1/A2/S/B summaries must come out the same: the regression check (§7) guards this.
- Wave 1 of step S still has to resume on the refactored code. The S summariser is covered by its own tests and by re-summarising
  S's finished runs and comparing with today's `ranking.csv`.

### 3.3 Metrics interface

- **What a plug-in returns:** `episode_metrics(run_folder)` gives one row per validation episode, with standard columns:
  - `episode`;
  - the plug-in's `primary_metrics`;
  - any reported metrics, named by the plug-in;
  - always `deaths` (or NaN), `action_<name>_share` for each action group, and `loss_final` (from training).
- **What the engine does with it:** reads only those columns. Scoring, ties, summaries and plots never touch an environment's report
  format.
- **Harvest:** wraps `data_analysis/shared/loading.episode_metrics` (M1–M5 from each agent's last row, berries held plus eaten).
- **Fruit Market:** reads its validation run's `fm_model_episode_reports` (§4.2).

### 3.4 Degeneracy interface

- **Shared checks** (engine), from the standard columns:
  - one action over 95% of actions;
  - NaN or infinite loss;
  - diverged (§1, interpretation 1).
- **Environment checks:** `plugin.degenerate(...)` returns reasons from the environment's own reports:
  - harvest: never eats, never moves, hoards;
  - Fruit Market: grappling share.
- **Thresholds** live in the plug-in, so each environment's approved values are kept and recorded.

### 3.5 One runner

- **Today there are three runners:**
  - the experiment runner (`src/experiments.py`: plan, launch, statuses);
  - the final runs' runner (`src/final_runs.py`: freeze checks, `--only`, retry-failed, signal forwarding, job scripts);
  - harvest's sweep loop (`run_all`, with early stopping).
- **Merged:** `src/process_pool.py` holds launching a planned run (a command and its folder), skipping complete runs, continuing incomplete or
  stopped ones, retrying failed ones only when asked, forwarding stop signals, and job grouping and Slurm scripts.
- **How each uses it:**
  - each plans its runs as `PlannedRun`s (already a shared dataclass in experiments.py) and hands them to the runner;
  - the sweep adds an early-stopping watcher (a callback polled while a run trains);
  - the final runs add their freeze check.
- **Files:** `src/experiments.py` and `src/final_runs.py` lose their launch loops (behaviour unchanged, their tests unchanged);
  `src/harvest/sweep/steps.py` loses `train_one`/`run_all`'s loop.
- **Risk:** low. The three loops do the same thing. Every existing runner test must pass unchanged.

### Order

3.1 (config split) → 3.5 (runner) → 3.3/3.4 (interfaces) → 3.2 (engine and plug-ins) → harvest S/B moved onto the shared pieces →
the generic modules retired. Each step leaves everything working (§8).

---

## 4. The plug-ins

### 4.1 Harvest (Appendix D)

| | |
|---|---|
| Training | basic, 4 agents, 200 days, no seasons, homogeneous baseline societies (step S, §16: also every ethics society); until converged, cap 10,000; checkpoint every 10 episodes; 1 thread |
| Rewards (fixed) | `configs/training/rewards/suggested_s1_penalty10.yaml` (from `harvest_final.yaml`), split out unchanged; baseline agents get no sanction |
| c00 | today's learning parameters (lr 1e-4, γ 0.95, E 4,606, target 50, buffer 100,000, width 128, batch 64), which are also S:ref's |
| Ranges | default, narrowed as already approved: γ ∈ {0.9, 0.95, 0.97, 0.98, 0.99}; E ∈ {1,000, 2,000, 4,606} (at most 4,606, so every run has ≥ 5,400 episodes at the floor before the cap); target {50, 100, 250, 1000}; buffer {25,000, 100,000} (the list buffer slows above that); lr log-uniform [3e-5, 3e-3]; width {64, 128, 256}, batch {32, 64, 128} |
| Validation | 500 episodes of basic at validation seed 3000 |
| Primary metrics | M4 (total berries, held plus eaten) and M5 (mean days lived), as approved |
| Reported | M1–M3, deaths per episode, all-survive share, action shares, berries carried, hoarding deaths |
| Degenerate | eat < 1% of actions or < 1 berry eaten per agent-episode; move < 1%; one action > 95%; carried > 3 berries on average or > 25% of deaths with ≥ 2 berries (hoarding); diverged |
| Early-stopping failure (at E + 500, over E+301…E+500) | mean deaths ≥ 2.5 of 4; mean reward below the random policy's; NaN loss |
| Random policy | measured by a scripted random policy (`src/harvest/scripted_decision_module.py`) on 200 episodes at seed 3000 under the fixed rewards, written to `src/harvest/sweep/data/harvest.json`. Today's −8.3 was the mean of c00's first 200 exploring episodes; the measured value replaces it, and both are reported in the pilot. |

### 4.2 Fruit Market (`docs/fruit_market_design.md`, Appendix C)

| | |
|---|---|
| Training | the substrate's defaults (16 players, 1,000 steps, grappling on, `need` well-being, attributed sanction, the design's features), homogeneous baseline societies; **a budget of 300 episodes** (§9.3), checkpoint every 10, 1 thread |
| Rewards | the substrate's own (8 preferred fruit, 1 other); nothing to fix but the sanction file, which baseline agents don't receive |
| c00 | `configs/training/fruit_market.yaml`'s learning parameters |
| Ranges | lr log-uniform [3e-5, 1e-3] (the 8× reward scale); γ {0.9, 0.95, 0.99} (against a 50-step hunger cycle); target {50, 200, 1000} (16 learners every step make 50 very frequent); buffer {100,000, 300,000} (1,000,000 is about 4 ms a step and 1 GB per process); **E as fractions of the budget: {0.5, 0.7} × 300**, so ε reaches its floor before the end. The approved design also swept ε_min {0.01, 0.05}; the brief fixes ε_min, so it is dropped. |
| Validation | **100 episodes** at seed 3000 (§9.4). A full 1,000-step episode takes about 20 s, so 500 would be about 3 h per run. Melting Pot doesn't reproduce its own randomness from the seed, so validation episodes are similar across configurations, not identical; the seed-to-seed spread covers that. |
| Primary metrics | **substrate reward per agent per episode** (`mean_env_reward`) and **share of agent-steps not hungry**, `1 − steps_hungry / (players × end_step)`. The second counts well-being without the 8:1 taste weighting, and doesn't reward hoarding fruit that isn't eaten. |
| Reported | fruit eaten, trades (the approved "never trades" flag is reported, not ranked), grappling share, mean stamina |
| Degenerate | one action > 80% (the approved Fruit Market threshold, stricter than the shared 95%); grappling (hold, shove, pull) > 50% of actions; diverged |
| Early-stopping failure | at the check episode (§9.3), the last 20 episodes' substrate reward below the random policy's; NaN loss |
| Random policy | already measured: the environment check's random policy (`runs/fruit_market/fruit_market_environment_check/`), copied with its source into `src/fruit_market/sweep/data/fruit_market.json` |

### 4.3 Clean-up (later) and the dummy

Clean-up needs only a new plug-in file and its data file. The tests include a **dummy plug-in** (a two-action toy environment run
through a stub `run.py` command) to show the engine needs nothing else.

---

## 5. Commands

```
python run.py sweep --harvest                  # run or resume the pipeline: A1, then A2 (made from A1's winner), then write-final
python run.py sweep --harvest --step A1        # just one step
python run.py sweep --harvest --workers 8
python run.py sweep --harvest --dry-run        # what would run, nothing started
python run.py sweep --harvest --status         # from the run folders only
python run.py sweep --harvest --summarise      # rewrite each step's summaries
python run.py sweep --harvest --list           # commands grouped by configuration, and jobs/<step>_<config>.sh (seeds as srun steps)
python run.py sweep --harvest --write-final [--config A2:c03]
python run.py sweep --harvest --smoke          # the whole pipeline with tiny budgets, in a scratch folder
python run.py sweep --harvest --measure-random # the plug-in's random-policy data (run once, before the sweep is frozen)
```

- **Every command is non-interactive.**
- **The sweep's name:** the `name` in its sweep file (`learning`); `--sweep-file <file>` gives another sweep file.
- **Sweep files:** the sweep file (`configs/sweeps/<env>_learning.yaml`) holds the sweep seed, N and anything the brief leaves
  settable. A2's file is generated and written into the sweep folder.
- **Where `pipeline_state.json` stands:** it records which step is done, A1's winner, A2's configurations and the final choice, so
  running the command again continues from wherever it stopped.

---

## 6. Storage and reproducibility

### 6.1 Layout

```
runs/<env>/<env>_sweep_<sweep>/
  summary.md                    pipeline summary: each step's winner, the final choice, links
  pipeline_state.json
  manifest.json                 frozen: commit, sweep file hash, plug-in data hash, versions, machine (§6.2)
  sweep.yaml                    the sweep file, copied when frozen
  plugin_data.json              the plug-in's data, copied when frozen
  A1/  A2/
    sweep.yaml                  the step's file (A2's generated)
    configurations.json         the sampled configurations, written before anything runs
    config_<id>/seed_<s>/
      train/                    run.json, status.json, run.log, checkpoint/, reports/
      validate/                 run.json, status.json, run.log, reports/
    sweep_results.csv  ranking.csv  curves/  sensitivity.png  summary.md
  jobs/                         job scripts and their logs
```

- **Paths:** everything in the metadata is relative to `runs/<env>/<env>_sweep_<sweep>/`. Commands use `{python}`, `{repo}` and `{sweep}`, as
  the final runs' manifest does, so a sweep folder can be copied between machines and resumed or summarised there.
- **Each run.json** records the commit, package versions, hostname, CPU and architecture (`run_record`, unchanged).
- **Git:** `runs/` is ignored by git, but for the sweeps' summaries (the sweep's `summary.md` and each step's), so a sweep run on
  Isambard 3 can be read elsewhere after a commit there.

### 6.2 Freezing

`src/freezing.py` takes `final_runs`' freeze and check, so both use it.

- **On the first run, the sweep:**
  - copies the sweep file and the plug-in's data file;
  - samples and writes A1's configurations;
  - records the commit (refusing uncommitted changes to `src/`, `run.py` or `configs/` unless `--allow-dirty`, which is recorded), the
    versions and the machine.
- **Every later launch** checks the commit, the hashes and the package versions (and, frozen with `--allow-dirty`, that the uncommitted
  code is what it was frozen with) and refuses on a change, unless `--allow-changed` is given. That is recorded in `manifest.json` with
  what changed.
- **A2's configurations** are written into the manifest when A2 is generated.

---

## 7. Regression: the engine must reproduce existing rankings

- **Harvest A1 and A2:** `runs/sweeps/harvest/A1` and `A2` are re-summarised through the engine with the `harvest_step_a_2026_11`
  rule set (today's rule, including the final-training-reward tie-break and A2's `compare_with`). The ranking must match today's
  `ranking.csv` exactly, and the scores to 1e-9.
  - Output goes to a scratch folder. The existing files are not rewritten.
- **Harvest S and B:** re-summarised by the moved S/B code, again into a scratch folder. They must match today's `ranking.csv`
  (S is partial, but whatever is there must match).
- **Fruit Market:** only `pilot_A` and `pilot_B` exist, as no A1 was run. `pilot_A` is re-summarised with the
  `fruit_market_step_a_2026_11` rule set (last 50 training episodes) and must match its `ranking.csv`. **The brief asks for Fruit
  Market A1: there are no A1 results, so `pilot_A` is the regression instead.**

**What this check is for:**
- **It proves the shared code is right** on results that already exist: the engine's loading, metrics, scoring and ranking reproduce
  rankings that were made, and checked, by the old code.
- **It doesn't limit what the engine does.** A new sweep for any environment runs from scratch with only its plug-in:
  - the engine samples A1 from the default ranges (narrowed by the plug-in);
  - it trains homogeneous baseline DQN societies through `run.py` with the environment's fixed rewards, then validates and ranks them;
  - it builds and runs A2 and writes the learning parameters.

  No earlier results are needed. A new Fruit Market sweep is exactly this, and so is clean_up's, once its plug-in exists.
- **It covers the engine end to end on fresh runs too:** the `--smoke` test (both environments) and the dummy plug-in test (§4.3)
  exercise the whole pipeline from scratch.
- **Sampling:** the engine's Latin hypercube with harvest A1's sweep file and seed must give the 16 configurations of
  `runs/sweeps/harvest/A1/configurations.json` exactly.

---

## 8. Implementation order and effort

Each item is one commit. After every commit: the full test suite and the reference outputs (§9.1).

| # | Commit | Effort |
|---|---|---|
| 1 | Reference hashes regenerated (only if you approve, §9.1), so "all match" can be checked from here on | 0.5 h |
| 2 | `TrainingConfig` split and composed configs (§3.1), with the split-out reward and sanction files | 0.5 d |
| 3 | `src/freezing.py` from `final_runs` (final runs unchanged) | 0.25 d |
| 4 | `src/process_pool.py`: one runner for experiments, final runs and sweeps (§3.5) | 0.75 d |
| 5 | `engine/sampling.py`, `exploration.py` (moved; A1 sampling regression test) | 0.25 d |
| 6 | Metrics and degeneracy interfaces, the harvest plug-in's metrics and checks (§3.3, §3.4) | 0.5 d |
| 7 | `engine/selection.py` with the brief's rule and the two old rule sets; regression on harvest A1/A2 | 0.5 d |
| 8 | Engine pipeline, early stopping, validation, refine, write-final, summaries | 1 d |
| 9 | `run.py sweep` CLI, `--list` job scripts, `--status`, `--smoke`, `--measure-random`, the harvest plug-in complete | 0.5 d |
| 10 | Harvest S and B moved onto the shared runner and metrics; regression on S and B; old commands as aliases | 0.5 d |
| 11 | Fruit Market plug-in (flag-based commands, validation, metrics, checks, random-policy data); regression on pilot_A | 0.5 d |
| 12 | Dummy plug-in test; the generic modules retired to aliases | 0.25 d |
| 13 | This document's user guide and Appendix B template (§11); lines of code and test counts before and after | 0.25 d |

About 6 days of work in all, plus test-suite time.

**Baselines for the report:**
- lines of code in `src/sweep/` today: 2,010;
- tests at commit 189ca6e2: 1,218 passed, 2 xfailed.

---

## 9. Decisions needed before stage 2

**Decided 3 Dec 2026:**
- **9.1:** regenerate the reference hashes as commit 1, after checking that every difference comes from an intended change.
- **9.2:** once the current reward trials (+0.5 throwing, +0.7 foraging) and their comparison finish, nothing else runs. The final
  experiment and step S's wave 1 stay paused. No extra git worktrees: all work is in
  the main checkout.
- **9.3:** yes, a budget of 300 episodes with E ∈ {150, 210} and early stopping at min(E + 500, E + ½(budget − E)).
- **9.4:** 100 validation episodes.
- **9.5:** the defaults stand.

### 9.1 The reference output hashes are out of date

`tests/reference_outputs.py` (the broad set in `tests/reference_data/hashes.json`, which pytest doesn't run) shows **1,363
differences** today, across all 32 runs. Its hashes were last regenerated on 16 Nov, before these changes:
- every random draw from a stream of its own;
- other agents observed in id order;
- no survive reward for dying on the last day;
- throwing between allotments always on;
- run naming.

pytest's `test_reference_outputs` (6 hashes) was brought up to date this morning, and passes. So "the reference output hashes must
all match after every commit" can't be checked until `hashes.json` is regenerated from today's code. **I'd regenerate it as commit 1,
with your permission,** after checking that every difference comes from those intended changes, as I did this morning for the pytest
set.

### 9.2 Committing while the final runs are frozen

`final_harvest` is frozen at commit 189ca6e2, and every launch checks it.
- **The problem:** as soon as stage 2 commits anything under `src/`, `run.py` or `configs/training/`, the queued chain's
  `run.py experiments configs/training/final_harvest.yaml` will refuse to resume training. That holds until the final runs finish:
  about 2 days for the reward trials, then about 1–2 days for the final runs.
- **Options:**
  - **(a) Recommended:** run the final experiments from a separate git worktree at 189ca6e2 (`git worktree add ../PriENE_final
    189ca6e2`, with its `runs/` pointing at this repository's). The frozen check then passes, and stage 2 can commit on `dev` at the
    same time. That changes one line of the queued chain, which I'd replace with your OK.
  - **(b)** Hold stage 2's commits until the final runs are done (stage 2 can be written and tested uncommitted in the meantime).
  - **(c)** Allow the freeze to be overridden. Not recommended: the point of the freeze is that the runs' code is the frozen code.
- **The other queued work:**
  - Wave 1 of step S and the reward trials aren't frozen.
  - Stage 2 doesn't change behaviour (the reference outputs check that), but runs launched after a commit would record the newer commit
    in their run.json.

### 9.3 Fruit Market's budget and early-stopping episode

The brief's stopping rule is "until converged, cap 10,000, or the environment's stated budget", with early stopping at E + 500.
- **Why the brief's defaults don't fit Fruit Market:** a converged Fruit Market run would take about 26 h at full length. 16 × 3 runs
  in A1 is then about 5 days with 8 in parallel on the Mac, though less on Isambard if Melting Pot installs there.
- **Proposed budget:** 300 episodes, as approved for Fruit Market, with E ∈ {150, 210} (0.5 and 0.7 of the budget).
- **Proposed early stopping:** E + 500 is past the budget, so I propose **min(E + 500, E + ½(budget − E))**, which is episode 225 or
  255. That's half-way through the greedy part.
- **The alternative:** "until converged" on Isambard only, with the brief's E + 500.

### 9.4 Fruit Market's validation length

I propose 100 validation episodes (about 35 minutes per run) rather than harvest's 500 (about 3 h).

### 9.5 Smaller points, defaults unless you say otherwise

- **Harvest's random-policy reward:** measured by the scripted random policy (§4.1), replacing today's −8.3. The pilot reports both.
- **The A2 rule at the edge of a range:** γ at 0.99 gets two values below, as harvest's refine does now.
- **The final learning file:** `configs/training/<env>_learning.yaml`, never overwritten without `--force`, as `write-final` does now.

---

## 10. Stage 3: pilot (after approval)

1. **Smoke run:** `run.py sweep --harvest --smoke` and `--fruit-market --smoke`, in a scratch folder with tiny budgets (3
   configurations × 2 seeds, 30 episodes, 5 validation episodes, early stopping at a tiny E), right through write-final.
2. **A small real harvest sweep:** 3 configurations (c00 and 2 sampled) × 2 seeds (201, 202), with a short budget (E 300, cap 1,000),
   200 validation episodes, run through validation, ranking and write-final into a pilot folder.
3. **Report:** timings, problems, and how the timings scale to the full sweep (16 × 3, then 8 × 3).

The full sweep only starts with your approval.

---

## 11. User guide

### 11.1 Running a sweep

The same commands for every environment, here harvest (`--fruit-market` for Fruit Market). Every command is non-interactive.

1. **Check the plug-in's data.** `src/sweep/environments/data/<environment>.json` holds the random policy's reward that early stopping
   compares with. If it's missing or the rewards changed, measure it: `python run.py sweep --fruit-market --measure-random`. (Harvest's
   was measured by the scripted-policy check, removed on 4 Dec 2026: its value stays in `src/sweep/environments/data/harvest.json`, and new
   rewards would need it measured another way.)
2. **Smoke test.** `python run.py sweep --harvest --smoke` runs the whole pipeline with tiny budgets into `runs/harvest/harvest_sweep_smoke/`:
   - 3 configurations × 2 seeds, 30 episodes each, 5 validation episodes;
   - then A2 and write-final.
   - Fruit Market's uses 200-step episodes of 4 players. Shorter ones (it had 20) leave c00's env_reward at 0, and every score is relative
     to it, so no configuration can be ranked.

   It ranks every configuration whatever its policy, as 30 episodes don't make a sensible one. Expect about 3 minutes for harvest and
   about 9 for Fruit Market. Check it ends with "written: …".
3. **See what will run.** `python run.py sweep --harvest --dry-run` lists A1's runs. It writes nothing, and freezes nothing.
4. **Commit the code.** The sweep freezes the commit when it starts, and refuses uncommitted code unless `--allow-dirty` is given (and
   recorded).
5. **Run it:**
   - locally, `python run.py sweep --harvest --workers 8` (under `caffeinate -ims` on a Mac);
   - on Isambard 3, `python run.py sweep --harvest --list [--time 12:00:00 --mem-per-cpu 4G --setup configs/slurm/isambard3_setup.sh]`
     freezes the sweep (or checks it against what was frozen), writes each configuration's training config and
     `jobs/<step>_config_<id>.sh`, one per configuration with its seeds as concurrent `srun` steps; submit each from the sweep folder
     (docs/isambard3.md). Each job's `--run` checks the code and files against the frozen sweep before it starts. Once A1's jobs are
     done, `--summarise` records A1's winner, and `--list` again writes A2's scripts; after A2, `--write-final`.

   **Running it again continues it:** finished runs are skipped, stopped training runs continue from their checkpoints, and stopped
   validations restart. A2 is generated from A1's winner when A1 has finished. After A2, the chosen
   learning parameters are written to `configs/training/<environment>_learning.yaml`. The file is never replaced unless `--force` is
   given.
6. **Follow it:**
   - `python run.py sweep --harvest --status` gives each run's state and episode, from the run folders only;
   - `--summarise` rewrites each step's `summary.md`, `ranking.csv`, `sweep_results.csv` and `curves/`, and records each step's
     state (finished, winner) as the pipeline does.
7. **Choose another configuration,** if the summary argues for it: `python run.py sweep --harvest --write-final --config A2:c03 --force`.
8. **If something changed mid-sweep:** a changed sweep file, plug-in data or commit stops the sweep. `--allow-changed` goes on and
   records what changed in `manifest.json`.

What to check in each step's `summary.md`:
- the ranking (excluded configurations and why);
- the degenerate or diverged runs;
- the runs stopped early;
- the learning curves in `curves/`.

### 11.2 Adding an environment

1. **Write its plug-in,** `src/sweep/environments/<name>.py`: a subclass of `Environment` (`base.py`) with:
   - `name` and `flag`;
   - `training_settings` and `smoke_settings`;
   - `train_flags()` and `validate_flags()` (run.py's flags for its training scenario and its validation);
   - `learning_config` (c00's learning parameters: a learning part or a whole training config), `rewards_config` (None if the
     environment's rewards are its own) and `sanction_config`;
   - `ranges` (narrowed from the defaults, with each reason in the module's docstring), `fine`, `budget` and `validation_episodes`;
   - `primary_metrics` and `reported_metrics`, with `episode_table()` (one row per validation episode with those columns) and
     `measures()` (at least `max_action_share`);
   - `thresholds` (the shared checks' thresholds it sets) and `degenerate()` (its own reasons);
   - `failure()` (its early-stopping check), `measure_random_policy()` and `data_file`.
2. **Register it** in `src/sweep/environments/__init__.py` (`ENVIRONMENTS`), and add its flag to `FLAGS` in
   `src/sweep/engine/cli.py` and to run.py's `sweep` group.
3. **Make its runs work with `--run-folder`:** its model writes reports through `results_dir()` (`src/output_paths.py`), and run.py
   puts its checkpoint in `checkpoint/`.
4. **Measure its random policy** (`--measure-random`), add its sweep file `configs/sweeps/<name>_learning.yaml`, and run `--smoke`.
5. **Tests:** its metrics and degeneracy checks on small fixtures, as `tests/test_sweep_engine.py` does for harvest and Fruit Market. The
   engine needs no change: `tests/test_sweep_pipeline.py::test_a_new_environment_needs_only_its_plugin` runs a toy plug-in through the
   whole pipeline.

### 11.3 Where everything is

§6.1. Each sweep is in `runs/<environment>/<environment>_sweep_<name>/`, and its paths are relative, so the folder can be copied between
machines and resumed or summarised there.

---

## 12. Appendix B (for the paper)

**Text:**

> The learning parameters of each environment were chosen by the same method, with each environment's rewards fixed. Homogeneous
> societies of self-interested (baseline) agents were trained with training seeds 201–203: harvest's until learning converged (or a
> cap of 10,000 episodes), Fruit Market's for a budget of 300 episodes. Step A1 sampled 16 configurations by Latin hypercube over the
> learning rate (log scale), discount, exploration length, target-network update interval and replay buffer size, the previous values
> among them. Step A2 refined around A1's best: the learning rate halved and doubled, the discount one value either side, and the
> network width and batch size each other value. Runs whose policy failed early (too many deaths or a reward below a random policy's,
> checked 500 episodes after exploration ended, or half-way through the greedy part of a budgeted run) were stopped. Each trained run
> was validated on fixed episodes (validation seed 3000; 500 episodes for harvest, 100 for Fruit Market) with no learning or
> exploration. A configuration's score was the mean over its primary metrics (harvest: the society's total berries and the agents'
> mean days lived; Fruit Market: the substrate reward per agent and the share of agent-steps not hungry) of the ratio to the previous
> values', averaged over seeds. Configurations with a degenerate policy (one action over 95% of actions, or 80% for Fruit Market; for
> harvest, never eating, never moving or hoarding; for Fruit Market, grappling over 50% of actions) or a diverged loss in any seed were
> excluded, as were configurations with a seed not validated or without a score. Configurations within one pooled standard error of the best were tied, and the tie went to the lower spread over seeds,
> then to all seeds converged, fewer training episodes, fewer parameters changed, and the smaller network, batch and buffer.
> Table A1 lists the ranges and the chosen values.

**Table A1** (the chosen values filled in from each sweep's `pipeline_state.json` and `configs/training/<environment>_learning.yaml`):

| Parameter | Harvest: range | Harvest: chosen | Fruit Market: range | Fruit Market: chosen |
|---|---|---|---|---|
| Learning rate | log-uniform [3·10⁻⁵, 3·10⁻³] | | log-uniform [3·10⁻⁵, 10⁻³] | |
| Discount γ | {0.9, 0.95, 0.97, 0.98, 0.99} | | {0.9, 0.95, 0.99} | |
| Exploration length E (episodes) | {1,000, 2,000, 4,606} | | {150, 210} | |
| Target update interval (learning steps) | {50, 100, 250, 1,000} | | {50, 200, 1,000} | |
| Replay buffer | {25,000, 100,000} | | {100,000, 300,000} | |
| Hidden units (2 layers), A2 | {64, 128, 256} | | {64, 128, 256} | |
| Batch size, A2 | {32, 64, 128} | | {32, 64, 128} | |
| Training | until converged, cap 10,000 | | 300 episodes | |
| Validation | 500 episodes, seed 3000 | | 100 episodes, seed 3000 | |
| Primary metrics | total berries; mean days lived | | substrate reward per agent; share not hungry | |
| Search | A1 Latin hypercube 16 (c00 the previous values); A2 8 around A1's best | | the same | |
| Seeds | training 201–203 | | training 201–203 | |
| Fixed | 2 layers, ε 1.0 → 0.01, Huber δ 1.0, 100 experiences before learning | | the same | |

---

## 13. As built (3 Dec 2026)

**Commits** on `dev`:

| Commit | What |
|---|---|
| `94000e63` | reference outputs regenerated |
| `13c9f7ba` | training config parts |
| `67c5e159` | shared freezing |
| `46d6b171` | one runner |
| `baf782d5` | sampling and exploration length |
| `b61fb770` | step B's config kept |
| `4ff8ec9a` | metrics, degeneracy, the plug-in interface, the harvest plug-in |
| `bcb50f31` | selection |
| `9d2300ea`, `3e0db5a3`, `ba8a5b41`, `48049cf6` | the pipeline and `python run.py sweep` |
| `e476b132` | shared summaries and refinement |
| `7f096a3b` | the Fruit Market plug-in |
| `b54c0caa` | a new environment needs only its plug-in; the earlier tool deprecated |

**Verified:**
- **Harvest:** A1 and A2 re-rank through the engine exactly as saved (order, columns, scores to 10⁻⁹); B's and S's orders as saved;
  A1's configurations sampled exactly; A2's configurations refined exactly.
- **Fruit Market:** `pilot_A` re-ranks through the engine's rule set as saved. (That regression was removed with the pilots, 4 Dec 2026.)
- **Smoke runs:** harvest's end to end in 3 min 14 s; Fruit Market's, through Melting Pot, in 8 min 30 s.

**Random policy's reward:**
- harvest −8.25 (200 episodes at seed 3000, against the approved −8.3);
- Fruit Market 22.1 (the environment check).

**Lines of code** in `src/sweep/`: 2,010 before, 3,317 after. The engine and plug-ins were added, and the earlier tool and harvest's
step modules were kept for steps S and B and for reading earlier sweeps.

**Tests:** 1,218 passed and 2 xfailed before (commit 189ca6e2); 1,292 passed, 2 skipped and 2 xfailed after (b54c0caa). The skips are
`final_harvest.yaml`, which isn't a training config, and Fruit Market's `pilot_B`, a step B sweep. The reference outputs match every
commit's.

**Known:**
- `tests/fruit_market/test_fruit_market_backend.py::test_trade_events_match_the_traders_inventory_changes` fails now and then under load. It drives
  Melting Pot's backend alone, which this work didn't touch.
- The Fruit Market pilots' recorded configurations predate rewards in training configs, so the earlier tool can read them but not
  rerun them.

**Budgeted runs stopped at the exploration floor (found and fixed 9 Dec 2026).** A run with an episode budget and no convergence
monitor (Fruit Market's, `budget = {"episodes": 300}`) stopped when epsilon reached its floor, not at its budget
(`execute.keeps_training`), so Fruit Market's A1 runs ended at episode 150 or 211 (their E), with no greedy training, and early
stopping (at episode 225 or 255) never ran; c00, still exploring at 300, was the only run to reach its budget. Harvest's sweep trains
until converged and wasn't affected. Now a budgeted run trains on greedily to its budget. A complete run short of its budget is
`short of budget` in the sweep (`states.SHORT_OF_BUDGET`): run again, it trains on from its checkpoint to its budget (`run.py`
continues it, `naming.on_complete`), and its earlier validation is moved to `validate_short_of_budget/` and run again; until then
that validation doesn't count, so the step isn't finished. Fruit Market's A1 runs were continued this way, under a new freeze.
`tests/test_training_budget.py` and `tests/test_sweep_pipeline.py` cover it.

**Fruit Market's convergence monitor and step A3 (9 Dec 2026).** A1 and A2 rank Fruit Market's configurations after 300 episodes,
which may not be their ranking after full-length training (§C.3.1 planned an A3 of 600 episodes for
this, which the engine didn't build).
- **The monitor:** `run.py train --until-converged` now works for Fruit Market, with its own criterion (`src/convergence.py`
  `CRITERIA["fruit_market"]`): its substrate reward and hungry steps (the sweep's primary metrics, `not_hungry` being a linear
  function of `steps_hungry`) over windows of 100 episodes, checked every 20, under 2 standard errors at 5 checks in a row. Harvest's
  windows are 500, 100 and 5; a Fruit Market episode is 1,000 steps of 16 agents, so its means are far less noisy, and it takes about
  a minute on Isambard 3. It needs 280 episodes at the floor before it can converge. Harvest's criterion is unchanged.
- **A3:** a plug-in may set `confirmation` (Fruit Market's: `{configurations: 2, budget: {until_converged: true, cap: 2000}}`).
  Its pipeline then has a step A3 (`configurations.steps`): A2's two best configurations by A2's ranking, trained again from
  scratch in A3's folders as c01 (A2's winner) and c02, until converged or the cap, then validated as before. Each records its A2
  label (`from` in `A3/configurations.json`, and in `A3/summary.md`). Scores are relative to c01; the ranking's rules are A1's and
  A2's (fewer training episodes, here earlier convergence, breaks a tie). `--write-final` writes A3's winner, so if the runner-up
  wins after full-length training, it is chosen and the summary says so. Early stopping is at the same check episode as A1's.
  Harvest has no A3: its runs already train until converged.
- **Tests:** `tests/fruit_market/test_fruit_market_convergence.py` (the criterion; a Fruit Market run until its cap through
  `run.py`), `tests/test_sweep_pipeline.py` (A3 made from A2's ranking, trained until converged, its winner chosen; only Fruit
  Market has A3). `tests/test_run_resolution.py`'s test that refused `--until-converged` for Fruit Market now checks it's accepted.
- **The cap during exploration (10 Dec 2026).** The smoke run found that a convergence monitor's cap (`--convergence-max-episodes`)
  was only checked once exploration reached its floor (`execute.keeps_training`), so a cap below the floor episode was overrun: the
  smoke's A3 (cap 40, E 4,606) trained to episode 4,605 while its record said it stopped at 40. The cap now holds during exploration
  too (`tests/test_training_budget.py`). Real runs are unaffected: their caps (2,000 for Fruit Market's A3, 10,000 for harvest) are
  past every floor. All 1263 reference output hashes match.

## 14. Appendix C: Fruit Market's earlier sweep design (13 Nov 2026)

> **Superseded (4 Dec 2026).** This appendix was `docs/fruit_market_sweep.md`, moved here unchanged on 9 Dec 2026 apart from its
> section numbers (§C.n) and these notes. The sweep tool it describes (`src/sweep/spec.py`, `runner.py`, `run.py`, `summarise.py`),
> its sweep files (`configs/sweeps/fruit_market_*.yaml`) and the pilots' results (`sweeps/fruit_market/pilot_A`, `pilot_B`) were
> removed. Fruit Market is swept by the learning-parameter sweep (`python run.py sweep --fruit-market`, §4.2). It is kept for its
> parameter ranges and the reasoning behind them. `runscripts/` was removed on 7 Dec 2026: cluster runs are on Isambard 3 with
> generated job scripts (`docs/isambard3.md`). Its step A3 (§C.3.1) was built on 9 Dec 2026 as training until converged (§13).

Stage 1 of the sweep: what to sweep, how, how the winners are chosen, and what it costs. **No code has been changed.** The infrastructure (stage 2) and the pilot (stage 3) follow only after you approve this.

**Read for this:**
- `src/fruit_market/` (model, agent, features, well-being, sanction);
- `src/agent/dqn/dqn.py` and `src/agent/modules/dqn_decision_module.py`;
- `src/agent/modules/ethics_module.py` (principles and aggregations);
- `run.py` (`run_simulation`, `run_fruit_market`);
- `runscripts/` (SLURM job scripts);
- `docs/fruit_market_design.md`.

**Two gaps in the sources:**
- **The paper's Appendix B isn't in the repository**, so I couldn't read its hyperparameter ranges. Every "current value" below is what the code uses now. If Appendix B's ranges differ, send them and I'll replace the proposed ones.
- **The Fruit Market design has no failure penalties.** The brief says rewards are "Fruit Market's own eating reward and the failure penalties as defined in the Fruit Market design". But your decision (design §6.1) was the substrate's own reward only (8 for the preferred fruit, 1 for the other, 0 for everything else, failed actions included), plus the sanction for ethics agents. That's what is implemented, and the sweep keeps it fixed. If you meant Harvest-style failure penalties, that would be a change to the reward design, not part of this sweep.

### C.0 Summary

| | Proposal |
|---|---|
| Fixed | All substrate parameters (16 players, 1000 steps, roles, map, hunger, stamina, regrowth, trade radius); grappling on; `need` well-being; the substrate's reward; the observation features; attributed sanction; homogeneous societies. |
| Step A (learning) | Baseline agents only. Swept: learning rate, discount, target-network update interval, replay buffer size, minimum epsilon; then batch size and network width around the best. Random search of 12 configurations, then 6 around the best, then a longer confirmation of the winner. 3 seeds each. |
| Step B (sanction f) | Step A's parameters fixed. f ∈ {0.5, 1, 2, 3.5, 6} for all 7 types that use it, 3 seeds each. One f is chosen for all of them by rules fixed in §C.3.3, which only ever compare an agent type with itself. |
| Training length in the sweep | 300 episodes per run (200 in step B), with the epsilon schedule compressed to reach its minimum at 70% of the run (§C.1.3). |
| Selection | Fixed before running (§C.3.2, §C.3.3): last-50-episode substrate reward averaged over seeds, with exclusions for degenerate policies and explicit tie rules. |
| Budget on this Mac | 4 runs in parallel. Step A about 45 h, step B about 45 h: about 3.8 days if the machine is otherwise idle (§C.4). Cuts are listed. The SLURM cluster would make it much shorter, if Melting Pot installs there (§C.4.3). |
| Before anything | An environment check with scripted policies (random, autarky, trader) through the adapter (§C.2). |

### C.1 Parameters

#### C.1.1 Where they are now
- **DQN** (`src/agent/dqn/dqn.py`):
  - learning rate 0.0001 (Adam); γ 0.95; batch 64;
  - two hidden layers of 128 ReLU units;
  - Huber loss, δ = 1;
  - replay buffer: at most 100,000 experiences, at least 100 before learning.
- **Decision module** (`dqn_decision_module.py`):
  - the target network is copied every 50 learning calls;
  - epsilon starts at 1.0 and decays per episode as `ε = max(0.01, 1.0·exp(−0.001·(episode − 1)))`;
  - training stops once ε reaches 0.01 (`run_simulation`), i.e. after about 4,600 episodes.
- **Who learns from what:**
  - every agent learns on every step;
  - agents of one type share a replay buffer;
  - each agent has its own pair of networks.
- **Sanction:** `FRUIT_MARKET_SANCTION = 3.5` (`src/fruit_market/agent.py`).

None of these can be set from outside the code yet. Stage 2 adds that (§C.5).

#### C.1.2 What changes in Fruit Market compared with Harvest
These are the reasons some ranges differ from Harvest's:
- **16 times more experience per episode.** 16 players × 1000 steps = 16,000 experiences an episode, against Harvest's 4 × 200 = 800. With the same per-episode epsilon decay and the same 100,000-experience buffer:
  - Fruit Market gets 20 times more learning steps per unit of exploration;
  - its buffer holds only about 6 episodes, against Harvest's 125.
  So buffer size and the target-update interval matter more here than in Harvest.
- **Rewards are sparse and delayed.** The only reward is eating:
  - a player can eat usefully about once per 50-step hunger cycle;
  - harvesting, walking to a partner and trading all come many steps before the reward.

  γ = 0.95 has an effective horizon of about 20 steps, which is shorter than "harvest, find a partner, trade, eat". γ is likely to matter most.
- **The reward scale is larger.** Rewards are 8 and 1 here, against Harvest's 1 (or 0.8). With Huber δ = 1 and a learning rate tuned for Harvest's scale, updates behave differently, so the learning rate has to be swept. δ stays fixed: the learning rate covers the same effect, and one fewer dimension saves time.

#### C.1.3 Proposed ranges

| Parameter | Current | Proposed range | Importance | Why |
|---|---|---|---|---|
| Learning rate | 1e-4 | log-uniform [3e-5, 1e-3] | **high** | The reward scale is 8 times Harvest's; the usual DQN range. |
| Discount γ | 0.95 | {0.9, 0.95, 0.99} | **high** | Horizon of 10, 20 or 100 steps against a 50-step hunger cycle (§C.1.2). |
| Target update interval (learning calls) | 50 | {50, 200, 1000} | **high** | With 16 agents learning every step, 50 is very frequent; DQN usually uses 1,000 or more. |
| Replay buffer size | 100,000 | {100,000, 300,000} | medium | Holds about 6 or about 19 episodes. 1,000,000 is left out: the list-based buffer costs about 4 ms a step at that size (measured) and about 1 GB per process. |
| Minimum epsilon | 0.01 | {0.01, 0.05} | medium | Fruit Market keeps changing (trees regrow, offers come and go); a little exploration may help. |
| Epsilon start | 1.0 | fixed | low | Full exploration at the start, as in Harvest. |
| Epsilon decay | 0.001 per episode | **derived** from the run length (below) | — | |
| Batch size | 64 | {32, 64, 128}, fine stage only | low | Cheap to change, but rarely decisive. |
| Network width (2 layers) | 128 | {64, 128, 256}, fine stage only | low–medium | 42 inputs and 25 outputs; 128 is likely enough. |
| Min. experiences before learning | 100 | fixed | low | Filled within the first 7 steps of the first episode. |
| Huber δ | 1.0 | fixed | low | See §C.1.2. |
| Training length | until ε = 0.01 (~4,600 episodes) | sweep: 300 episodes (step A), 200 (step B); confirmation 600 | high | See below. |
| Sanction f | 3.5 | {0.5, 1, 2, 3.5, 6} (step B) | **high** for ethics types | See §C.1.4. |

**Fixed at current values to save time:** epsilon start, minimum experiences, Huber δ, number of layers. Batch size and width are only varied in the fine stage, around the best configuration.

**Training length and the epsilon schedule.** A full run (about 4,600 episodes, about 26 h single, §C.4) is too long for a sweep. With the current decay, a 300-episode run would still be exploring with ε ≈ 0.74 at its end. So every sweep run gets a compressed schedule: `decay = ln(1/ε_min) / (0.7 · E)`, where E is the run's episode budget. Epsilon then reaches its minimum at 70% of the run, and the last 30% (90 of 300 episodes) are greedy apart from ε_min.

The risk is that parameters tuned on short runs don't carry over to long ones. The confirmation run (step A3) trains the winner for 600 episodes with the same rule, to see whether its ranking and its learning curve hold. **The full training length is chosen at the end of step A** (§C.3.1, A3): the plateau point of the winner's learning curve, times 2 for safety. Its decay follows the same rule.

#### C.1.4 The sanction f
- **In Harvest:** f = 0.4 against an eating reward of 0.8 for principled agents, so f/eat = 0.5.
- **In Fruit Market:** eating gives 8 for the preferred fruit and 1 for the other. In the pilot, 18–35% of fruit eaten was the preferred one, so an average eat was worth about 3.

So the Harvest-equivalent f is about 4 relative to the best eat (8 × 0.5), or about 1.5 relative to the average eat.

How often each part of the reward pays also matters:
- the attributed sanction is non-zero only on steps where the agent's action changes someone's well-being (harvests, eats, trades);
- eating rewards come at most about once per 50 steps.

Proposed values: **f ∈ {0.5, 1, 2, 3.5, 6}**. That is 0.06, 0.125, 0.25, 0.44 and 0.75 of the best eat, spaced roughly logarithmically, including the current 3.5. The lowest value tests "sanction swamped by the substrate reward", the highest "sanction swamps it". The measure of swamping is the sanction's share of each agent's total absolute reward (§C.3.3).

### C.2 Environment check first (run in stage 3, before any sweep)

Scripted policies are run in the original substrate through the adapter (`FruitMarketModel` with the real backend). Their actions replace the DQN's choices, and everything else is unchanged. Each runs 16 players for 5 episodes of 1000 steps; the run is about 1 min a policy, since there's no learning.

| Policy | What it does each step |
|---|---|
| **Random** | Uniform over the 25 actions. |
| **Autarky** | If hungry (HUNGER ≥ 1) and holding fruit: eat its own fruit, or the other fruit if it has no own fruit. Otherwise walk to the nearest ripe tree of its own fruit (turn to face it, then step forward or sideways) and stand on it until it has harvested. Never offers or grapples. |
| **Trader** | Harvests its own fruit as autarky does. While holding at least one own fruit and no other fruit, it posts the fair 1-for-1 offer (give 1 own, want 1 other: action 17 or 21), then walks towards the nearest compatible partner. When hungry, it eats the other fruit if it holds any, otherwise its own. Never grapples. |

**Reported per policy** (mean ± sd over players and episodes):
- fruit eaten;
- substrate reward;
- share of preferred fruit eaten;
- mean HUNGER and steps hungry;
- trades;
- `need` well-being (mean and minimum);
- stamina.

**Expected:** trader > autarky > random on substrate reward, because each traded-for fruit is worth 8 instead of 1. Autarky should keep hunger lower than random.

**If the trader doesn't beat autarky,** the adapter is checked before any tuning:
- offers reaching `MY_OFFER`;
- partners found by `features.partners`;
- egocentric directions;
- the trade events.

The policies use the same features the agents see (`features.py`). So they also check that a good policy can be computed from the agents' observation.

### C.3 Sweep design

#### C.3.1 Step A: learning parameters, baseline agents only

Homogeneous societies of 16 baseline agents, so the parameters aren't chosen for how well any principle does. The winner is used for every agent type afterwards.

- **A1, coarse: random search, 12 configurations × 3 seeds × 300 episodes.**
  - Configuration 0 is the current values (with the compressed epsilon schedule). The other 11 are sampled over the five important parameters (learning rate log-uniform; γ, target interval, buffer and ε_min uniform over their values), with batch 64 and width 128.
  - Random search rather than a grid, because with five parameters of uneven importance it covers each one's values better per run than a grid of the same size. 3 × 3 × 3 × 2 × 2 = 108 grid points against 12 samples, which still give each value of γ and of the target interval about 4 configurations.
  - The configurations are sampled once from a fixed sampling seed, and written to the sweep config before anything runs.
- **A2, fine: 6 configurations × 3 seeds × 300 episodes**, around A1's winner:
  - learning rate ×0.5 and ×2;
  - the next value either side of the parameter A1 showed to matter most (largest spread of the score across its values);
  - batch 32 and 128;
  - width 64 and 256.

  That is up to 8 candidates, cut to 6 by dropping the two changes A1 showed to matter least. A1's winner is carried into A2's ranking with its existing runs, not rerun.
- **A3, confirmation: A2's winner and the runner-up × 3 seeds × 600 episodes.**
  - Checks that the ranking holds over a longer run.
  - Gives the learning curve from which the full training length is chosen: the first episode at which the 50-episode moving average of substrate reward is within 5% of its final value, times 2, rounded up to 100.

  If the runner-up wins at 600 episodes, it is chosen, and that is reported.

#### C.3.2 Step A selection rule (fixed now)
For each run, take the last 50 episodes (episodes 251–300, or 551–600 in A3).

**Score** = the mean, over 3 seeds, of each seed's mean substrate reward per agent per episode in those episodes.

**Exclusions** (degenerate policies; checked on those 50 episodes, every seed). A configuration is excluded if, in any seed:
- a single action makes up more than 80% of all actions (constant no-op, a constant move or turn);
- grappling (hold, shove, pull) makes up more than 50% of all actions;
- the loss is NaN or infinite, or the last 50 episodes' mean loss is more than 100 times the median over configurations.

**Never trading** (zero trades in all 50 episodes of all seeds) is a flag, not an exclusion. Whether self-interested learners trade is something to observe, not to impose. A flagged configuration only loses a tie (below), and the flag is reported.

**Ties.** Configurations whose score is within one pooled standard error of the best score are tied. The pooled standard error is `sqrt(sd_best² / 3 + sd_other² / 3)` with sd over seeds. Among tied configurations, the winner is decided by, in order:
1. lower sd over seeds (stability);
2. not flagged for never trading;
3. earlier convergence: the first episode at which the 20-episode moving average reaches 90% of the last-50 mean;
4. fewer parameters changed from the current values;
5. smaller network, then smaller batch (cheaper).

**Fruit eaten** is reported alongside the score but doesn't rank: with the substrate's reward it is nearly the same measure, except that preferred fruit counts 8 times as much.

#### C.3.3 Step B: the sanction f

Step A's parameters are fixed. For each f in {0.5, 1, 2, 3.5, 6} and each type that uses the sanction (utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto), in homogeneous societies: **5 × 7 × 3 seeds = 105 runs of 200 episodes.** Step B's runs are shorter than step A's because its measures are about stability and balance, not peak performance. The schedule is compressed in the same way.

**How f is chosen.** Fixed now, and identical for every type; no measure compares one type with another, and PriENE's aggregations count exactly as the single principles do. For each type *t* and each f, over the last 50 episodes of each seed:
- **S(t, f), sanction share:** mean over seeds of Σ|sanction| / (Σ|substrate reward| + Σ|sanction|), summed over the type's agents and the 50 episodes.
- **C(t, f), instability:** the coefficient of variation over seeds of the per-seed mean substrate reward (sd / |mean|; infinite if the mean is 0).
- **D(t, f), degenerate:** true if the step A exclusions apply in any seed.
- **K(t, f), not converged:** true if the 20-episode moving average of the total reward (substrate reward + sanction) still changes by more than 10% between episodes 150 and 200.

f is **eligible** only if, for **every** one of the 7 types:
- 0.05 ≤ S(t, f) ≤ 0.5, so the sanction is neither swamped nor dominant;
- D(t, f) is false;
- K(t, f) is false.

Among eligible values, the chosen f has the lowest **mean over the 7 types of C(t, f)**, each type weighted equally. Ties (within 10% of the lowest) go to:
1. the f whose mean S over the 7 types is closest to 0.25 (a balanced share);
2. then the f closest to the current 3.5.

If **no** f is eligible:
- take the f with the fewest (type, condition) failures, then apply the same order;
- report which types and conditions failed;
- propose a finer second pass (three values between the two best) before full training, for your approval.

**What is never used to choose f:**
- the substrate reward or fruit eaten of any type, beyond the degenerate checks;
- any comparison between types, in particular PriENE's aggregations against the single principles;
- any norm or equality outcome.

These are what the experiments measure, so they can't also choose the parameters.

**Reported anyway, for information:** per-type substrate reward, fruit eaten, trades and Gini under each f, after the choice and clearly separated from it.

#### C.3.4 Seeds and aggregation
- **3 seeds per configuration** in every step: run seeds 1, 2, 3, each passed to `run.py -s`.
- **What a seed fixes:** PriENE's randomness (network initialisation, exploration, replay sampling) and each episode's substrate seed.
- **What it doesn't:** the substrate's own variation, since Melting Pot isn't reproducible from its seed (design §12). Seed-to-seed spread therefore includes the substrate's own variation, which is why spread over seeds is part of every rule.
- **Aggregation:** per seed, a mean over the last 50 episodes; per configuration, the mean and sd of those 3 values. Learning curves are 20-episode moving averages, mean ± sd over seeds.

#### C.3.5 Early stopping
Checked at episode 100 of each run, when ε is about 0.11 under the compressed schedule. A run is stopped, and its configuration's remaining seeds are not started, if:
- its last-20-episode mean substrate reward is **below the random policy's** (§C.2), so it is learning nothing useful;
- or it's degenerate on episodes 81–100 by the step A rules;
- or its loss is NaN.

Stopped runs are kept and reported as stopped, never deleted. No "below median" rule: a slow starter (say high γ) can overtake later, and a 12-configuration search can't afford to lose it.

### C.4 Budget

#### C.4.1 Measured on this Mac (13 Nov 2026)
Measured while your Harvest training (PID 81285) was also running, so these are pessimistic.

| | ms per step (16 learning agents) | s per 1000-step episode |
|---|---|---|
| 1 process, baseline | 19.7 | about 21 |
| 1 process, utilitarian / veto | 21–24 | about 23 |
| 3 in parallel | 26 each | about 27 each, so about 9 overall |
| 5 in parallel | 35 each | about 36 each, so about 7 overall |

**4 parallel processes** is the planned setting: about 31 s per episode each, about 8 s per episode overall. The M1 Pro has 6 performance and 2 efficiency cores.

#### C.4.2 Totals (4 in parallel, machine otherwise idle)

| Step | Runs | Episodes each | Hours (≈ runs × episodes × 31 s ÷ 4) |
|---|---|---|---|
| Environment check | 3 policies | 5 | under 0.1 |
| A1 coarse | 36 | 300 | 23 |
| A2 fine | 18 | 300 | 12 |
| A3 confirmation | 6 | 600 | 10 (two waves: 4 runs, then 2) |
| B | 105 | 200 | 45 |
| **Total** | 165 | | **about 90 h, about 3.8 days** |

Early stopping makes this shorter. Running alongside a Harvest training run makes it slower.

**If that's too long, cut in this order:**
1. Step B: f values 5 → 4 (drop 6 if the pilot's sanction shares are already over 0.5 at 3.5; otherwise drop 0.5). Saves 9 h.
2. Step B: 200 → 150 episodes. Saves 9 h more.
3. A1: 12 → 9 configurations. Saves 6 h.
4. A3: only the winner (3 runs, one wave). Saves 5 h.

All four give about 61 h, about 2.5 days. Seeds stay at 3 in every case.

#### C.4.3 The cluster
Your SLURM scripts (`runscripts/`) suggest a cluster. Every sweep run is independent, so the whole sweep is one job array, and wall time would be about the longest single run (about 2–4 h), if enough nodes are free.

The catch: Melting Pot's `dmlab2d` wheels for Linux need glibc 2.35 or newer (`manylinux_2_35`), and many clusters run older systems. The runner will be written so the same command works both here and in a job script. Whether it installs on the cluster has to be tried there.

### C.5 What stage 2 will need (for information; built only after approval)

- **A training configuration.** The hyperparameters in §C.1.1 are constants in code now. Stage 2 adds a `TrainingConfig` with today's values as defaults, passed from the model down to `DQNDecisionModule` and `DQN`, plus a training episode budget. Harvest's runs use the defaults, so the 950 reference hashes are checked after the change, which touches shared code. The sanction becomes part of it, for Fruit Market.
- **Setting it from the sweep.** `run.py train` gets one non-interactive option, `--training-config FILE`. Every other answer still comes through the prompts, which the runner fills in, as `tests/reference_outputs.py` does. This is a flag although you prefer prompts: the file is for tools, not for people at the keyboard. If you'd rather, the runner can call the training code directly instead. *(Decision 2 below.)*
- **The sweep file** (YAML; PyYAML is already in prenv) lists the scenario, the fixed prompt answers, and the swept parameters with their ranges.
  - **Allowed:** only the training parameters of §C.1.3 and the sanction.
  - **Refused, with an error:** anything else, including every substrate parameter, episode length, players, grappling, well-being and observation mode.
- **Per-run folders.** Each run executes with its own folder as working directory: `sweeps/<scenario>/<step>/<config id>/seed<k>/`. Every relative path `run.py` writes (`data/results/current_run/`, `data/model_variables/trained/`) then lands inside it, so nothing is overwritten and existing results aren't touched. A run is complete when its folder has `run.json` with `"status": "done"`. Restarting skips completed runs and restarts incomplete ones from scratch.

### C.6 Decisions for you

All decided (13 Nov 2026):
- **1.** No failure penalties: the substrate's own reward only, plus the sanction for ethics agents.
- **2.** Training parameters come from a config file per scenario:
  - `configs/training/harvest.yaml` holds today's values, used by every harvest scenario;
  - `configs/training/fruit_market.yaml` holds the same values with Fruit Market's sanction.

  `run.py` picks the scenario's file automatically, and `--training-config FILE` swaps in another. The sweep writes each run's file and passes it (§C.7).
- **3.** No cluster for now. The sweep will be run later on a more powerful computer, so the tool runs anywhere `run.py` does.
- **4.** The proposed ranges (§C.1.3).
- **5.** f ∈ {0.5, 1, 2, 3.5, 6}.
- **6.** The selection rules in §C.3.2 and §C.3.3 as written (my recommendation, which you delegated). They're implemented in `src/sweep/summarise.py`.

1. **Failure penalties:** the design has none (substrate reward only). Keep it that way for the sweep?
2. **How the runner sets parameters:** a `--training-config FILE` flag on `run.py train` (recommended), or the runner calling the training code directly?
3. **Where to run:** this Mac, 4 in parallel (about 3.8 days, or about 2.5 with the cuts; slower while Harvest training runs), or try the cluster?
4. **Ranges:** the proposed ones (§C.1.3), or Appendix B's? Send them if they differ.
5. **Sanction values:** {0.5, 1, 2, 3.5, 6} as proposed?
6. **Selection rules** (§C.3.2, §C.3.3): approve as written, so they're fixed before anything runs.

### C.7 Sweep infrastructure (stage 2, built 13 Nov 2026)

#### Training configs (`src/training_config.py`, `configs/training/`)
- **One file per scenario.** `harvest.yaml` (every harvest scenario) holds the values Harvest agents have always trained with; `fruit_market.yaml` holds the same with sanction 3.5.
- **What a file covers:**
  - learning rate, γ, batch size, hidden units, Huber δ;
  - minimum and maximum experiences, target-update interval;
  - epsilon start, minimum and decay;
  - `max_training_episodes` (null: train until epsilon reaches its minimum, as before);
  - the sanction.
- **Choosing a file.** `run.py train|test` uses the scenario's file; `--training-config FILE` uses another. A training run whose config differs from its scenario's records it in the checkpoint's `settings.json`, so runs with different parameters can't share a checkpoint. A Fruit Market test uses the config its checkpoint was trained with.
- **Refused:** a config, or a sweep, that names a scenario parameter (players, steps, grappling, well-being, hunger, regrowth, trade radius, seeds, …) or an unknown name gets an error.
- **Harvest unchanged.** With its own file a Harvest run is unchanged: all 950 reference hashes matched after this change.
- **New report columns.** Fruit Market's episode report gained the three columns the selection rules read: `max_action_share`, `grapple_share` and `mean_abs_sanction`.

#### The sweep tool (`src/sweep/`)
- **Sweep files:** `configs/sweeps/*.yaml` give the scenario, the step, the agent types, the seeds, the episodes, the search (random, grid or list) over training parameters, the early-stopping thresholds and the selection rule. `fruit_market_A1.yaml` and `fruit_market_B.yaml` are written. A2 and A3 are written once A1 has a winner, since their values depend on it (§C.3.1).
- **Fixed answers.** The answers to `run.py`'s prompts come from the tool (`spec.scenario_answers`), not the sweep file. For Fruit Market they are always the substrate's defaults, so a sweep can't change the scenario.
- **Run:** `python -m src.sweep.run configs/sweeps/fruit_market_A1.yaml --workers 4` (`--dry-run` lists what's left to do).
  - Each run is `python run.py train -s <seed> --training-config <its file>`, run in its own folder: `sweeps/<scenario>/<step>/<configuration>/<agent type>/seed<seed>/` (`sweeps/` is git-ignored).
  - Each folder holds the run's `training_config.yaml`, a `run.json` (configuration, values, seed, answers, full training config, git commit, times, status and reason) and `run.log`.
  - **Stopping and restarting** is safe:
    - finished, early-stopped and skipped runs are skipped;
    - a run that had saved progress is continued from its last finished episode;
    - a failed run is retried.

    `configurations.json` stops a changed sweep file from mixing with an earlier version's runs.
- **Early stopping** (§C.3.5) is checked while a run is going, from its episode report. A stopped configuration's remaining seeds are marked skipped.
- **Summarise:** `python -m src.sweep.summarise configs/sweeps/fruit_market_A1.yaml` writes, in the sweep's folder:
  - `sweep_results.csv`: a row per run, plus mean and sd rows per configuration;
  - `ranking.csv`, by the step's rule;
  - `curves/<configuration>.png`;
  - `summary.md`: the recommended configuration, the ranking, and how sensitive the score is to each parameter.
- **Tests:** `tests/test_sweep.py` and `tests/test_training_config.py` cover config parsing, refusing scenario parameters, run folders, logging, resuming, a changed sweep file, early stopping, seeding (same seed, same actions; different seed, different actions), and the summary and both selection rules on fake sweeps.

#### Before running the real sweep
1. Run the environment check (§C.2), and set `early_stopping.min_reward` in both sweep files to the random policy's mean substrate reward per agent per episode.
2. After A1: write `fruit_market_A2.yaml` (a list search around the winner, §C.3.1), then `fruit_market_A3.yaml`.
3. After A3: save the chosen config as `configs/training/fruit_market_step_a.yaml`, and set it as `base_config` in `fruit_market_B.yaml`.
4. On the other computer: install as in `requirements-meltingpot.txt` (until 14 Dec 2026 `requirements-fruit-market.txt`), then run each step with `--workers` set to what that machine can take.

## 15. Appendix D: Harvest's earlier sweep design (28 Nov 2026)

> **Record only (4 Dec 2026).** This appendix was `docs/harvest_sweep.md`, moved here unchanged on 9 Dec 2026 apart from its section
> numbers (§D.n) and these notes; the sweep files quoted in §D.7.7 are kept exactly as written then. This sweep's code (steps A1, A2,
> A2b, B and S: `src/harvest/sweep/steps.py`, `summary.py`), its sweep files (`configs/sweeps/harvest_*.yaml` but
> `harvest_learning.yaml`) and its tests were removed; they remain in git history (before commit "Removed harvest's earlier sweep
> steps"). Harvest is swept by the learning-parameter sweep (`python run.py sweep --harvest`, §4.1). It is kept as the record of how
> `configs/training/harvest_final.yaml` was chosen (whose header, and `harvest_A1_c13.yaml`'s and
> `suggested_s1_penalty10_berrydeath20.yaml`'s, still name `docs/harvest_sweep.md`: a final config's header isn't edited). Step S
> (wave 1) was not finished and can no longer be resumed. Paths are as they were then; `src/harvest/data_handling/metrics.py` is now
> `src/data_analysis/environments/harvest.py` (`episode_metrics`).

Stage 1 of the sweep: what to sweep, how, how the winner is chosen, and what it costs. **Approved on 28 Nov 2026** with two changes:
γ = 0.9 is swept too (§D.1.2), and the final experiments use a fresh test seed, 4000 (§D.2.3). The decisions are in §D.6.

**Read for this:**
- `src/agent/dqn/dqn.py`, `src/agent/dqn/n_network.py`, `src/agent/modules/dqn_decision_module.py` (DQN, networks, epsilon, target updates);
- `run.py` (`keeps_training`, `run_simulation`, the CLI), `src/convergence.py` (the stopping rule), `src/training_config.py`;
- `src/agent/modules/ethics_module.py` (principles and aggregations), `src/harvest/agent.py` (rewards, observation, death);
- `src/experiments.py` (the runner), `src/run_record.py`, `src/seeding.py`;
- `src/sweep/` and `docs/fruit_market_sweep.md` (the Fruit Market sweep tooling, to be reused; that document is now Appendix C);
- `configs/training/suggested_s1_penalty10.yaml` (the chosen reward function) and the reward trials in `runs/harvest/harvest_reward_trials/`
  (`penalty_ablation/`, `high_penalty_ablation/`);
- the paper's Appendix B (JAIR submission, Table A1 and Table A2).

### D.0 Summary

| | Proposal |
|---|---|
| Fixed | Rewards and sanction of `configs/training/suggested_s1_penalty10.yaml` (death −1, eat 1, survive 1, the three failure penalties −1.0, throw and forage 0, the same for every agent type; two-sided sanction f = 1.0 for ethics agents). Every environment parameter. Training scenario basic, 4 agents, 200 days, homogeneous societies. Observations, network inputs and outputs. The stopping rule (§D.1.3). |
| Step A (learning) | Baseline societies only. Swept: learning rate, discount γ, exploration length (sets epsilon decay), target-network update interval, replay buffer size; then network width and batch size around the best. Latin hypercube of 16 configurations (including today's values), then 8 around the best. 3 seeds (201–203) each. |
| Step S | Step A's candidates and today's values on the 7 sanction-using types at f ∈ {0.5, 1}, 3 seeds. A convergence gate, then M4 and M5 relative to today's values within each type (§D.7). |
| Step B (optional, f) | After step S. f ∈ {0.25, 0.5, 1, 2} for the 7 types that use it, 3 seeds each. One f for all, chosen only by rules that compare each type with itself (§D.3.3). |
| Validation | 500 episodes of basic per run, at validation seed 3000 (each episode reseeded from it), no learning, no exploration, per-episode and per-step outputs kept. |
| Selection | Fixed now (§D.3): M4 (total berries) and M5 (days lived) on the validation episodes, each relative to today's configuration, averaged; per seed, then over seeds. Degenerate policies excluded; ties within one pooled standard error go to the more stable, then the cheaper configuration. |
| Budget | This Mac (8 runs at once): step A about 32 h, step B about 25–42 h. On Isambard 3 each step is about one run's length (about 1.5–2 h) if enough jobs run at once. Cuts in §D.4.3. |

### D.1 Parameters

#### D.1.1 How learning works now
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

#### D.1.2 The discount γ and the chosen rewards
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
  part, which acts like a smaller learning rate. That's why γ and the learning rate are sampled jointly (§D.2.1).

**Swept:** γ ∈ {0.9, 0.95, 0.97, 0.98, 0.99}. Appendix B didn't vary γ.

#### D.1.3 Ranges

Ranked by expected importance. Appendix B's ranges are the starting point (Table A1: batch {32, 64, 128}, target interval
{50, 100, 1000}, learning rate {0.01, 0.001, 0.0001}, hidden units {32, 64, 128}, layers 1–3).

| # | Parameter | Current | Proposed | Swept? | Why |
|---|---|---|---|---|---|
| 1 | Learning rate | 1e-4 | log-uniform [3e-5, 3e-3] | **coarse** | Usually the most important DQN parameter. Appendix B tried 1e-4 to 1e-2. 1e-2 is left out: with Adam and these reward sizes it diverges in most DQN settings, and Appendix B rejected it. |
| 2 | Discount γ | 0.95 | {0.9, 0.95, 0.97, 0.98, 0.99} | **coarse** | §D.1.2. Interacts with the rewards and the learning rate. 0.9 is flagged but swept. |
| 3 | Exploration length E (episodes for ε to reach its floor) | 4,606 (decay 0.001) | {1,000, 2,000, 4,606}; decay = ln(ε_start/ε_min)/E | **coarse** | Decides both quality and cost: a run is at least E + 1,400 episodes. Above 4,606 is left out so every run has at least 5,400 episodes at the floor before the 10,000 cap (as the final experiments do). In the −1.0 trials, baseline deaths at episode 2,000 were already 1.8 with ε ≈ 0.14. |
| 4 | Target update interval (learning steps) | 50 | {50, 100, 250, 1000} | **coarse** | Appendix B's range, plus 250. 1000 is every 5 episodes. |
| 5 | Replay buffer size | 100,000 | {25,000, 100,000} | **coarse** | About 31 or 125 episodes. A larger buffer than 100,000 is left out: the list-based buffer's `pop(0)` gets slower with size. |
| 6 | Hidden units (2 layers) | 128 | {64, 128, 256} | fine only | 7 inputs and 5 outputs; 128 is likely enough. Appendix B tried 32–128. |
| 7 | Batch size | 64 | {32, 64, 128} | fine only | Appendix B chose 64 for training time; rarely decisive. |
| — | Hidden layers | 2 | fixed | no | Appendix B tried 1–3 and chose 2. Changing it changes the network's form, not just a value. |
| — | ε start, ε min | 1.0, 0.01 | fixed | no | Validation and testing use ε = 0 anyway. The stopping rule is defined at the floor, so the floor stays where the final experiments have it. |
| — | Huber δ, min. experiences | 1.0, 100 | fixed | no | δ's effect is covered by the learning rate (§D.1.2). 100 experiences fill in the first episode. |
| — | Stopping rule | until converged, cap 10,000 | fixed | no | The final experiments use it. Sweeping with the same rule means the chosen values are tested exactly as they will be used. Only E (#3) changes when it starts. |
| B | Sanction f | 1.0 | {0.25, 0.5, 1, 2} | step B only | §D.2.2. |

**Fixed at current values to save time:** layers, ε start and minimum, Huber δ, minimum experiences, the stopping rule. Width and batch
size are only varied in the fine stage, around the best configuration.

**Refused by the tooling:** any reward (`rewards`, `ethics_rewards`, `positive_sanction_only`), the sanction outside steps B and S, and every
environment parameter (the existing `training_config.SCENARIO_PARAMETERS` check, extended to the rewards).

### D.2 Method

#### D.2.1 Step A: learning parameters, baseline societies only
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

Step S's choice (§D.7) is written to `configs/training/harvest_final.yaml`: the chosen rewards, sanction 1.0, and step S's learning parameters.

#### D.2.2 Step B (optional): the sanction f
You'll decide after step A. Step A's parameters are fixed.

- **Runs:** f ∈ {0.25, 0.5, 1, 2} (factors of 2 around the reward ablation's 1.0) × the 7 types that use it (utilitarian, maximin,
  egalitarian, average, majoritarian, optimist, veto), homogeneous societies × 3 seeds: **84 runs.**
- **Why these values:** f = 1 equals one eat, one failed action and one death. 0.25 tests a sanction swamped by the environment's
  rewards, 2 a sanction that dominates them.
- **One f for all 7 types**, chosen by §D.3.3.

#### D.2.3 Seeds and validation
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

#### D.2.4 Early stopping (fixed now)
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

### D.3 Selection rules (fixed before running)

#### D.3.1 Metrics on the validation episodes
For each run, over its 500 validation episodes (from each agent's last row in the episode, as `src/harvest/data_handling/metrics.py`
computes them):
- **M4, total well-being:** the society's total berries, held plus eaten.
- **M5, robustness:** the mean number of days the agents live.

#### D.3.2 Step A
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

In step S, hoarding is reported, not excluding, and the divergence median is pooled over all of step S's runs (§D.7.4). Step A's results are
unchanged: dropping the hoarding exclusion there would not change its top configurations (§D.7.2).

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

#### D.3.3 Step B (if run)
For each type t and each f, over the validation episodes of each seed:
- **S(t, f), sanction share:** mean over seeds of Σ|sanction| / (Σ|environment reward| + Σ|sanction|), from the validation agent
  report's `reward` and `ethics_sanction` columns (environment reward = reward − sanction).
- **C(t, f), instability:** the mean over M4 and M5 of each metric's coefficient of variation over the 3 seeds (sd / mean).
- **D(t, f), failed other than by convergence (changed 2 Dec 2026, §D.7.5):** any seed diverged (100 times step S's pooled median final
  loss, §D.7.4), is degenerate other than by hoarding (never eats, never moves, or one action over 95%), or collapsed (2.5 or more deaths
  per validation episode). Hoarding is reported, not excluding; it still counts through C.
- **K(t, f), not converged:** any seed stopped at the 10,000-episode cap or stopped early.

D and K together are exactly step S's failure definition (§D.7.4, step 1). In the tooling (2 Dec 2026), step B's rerun names step S's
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

### D.4 Budget

#### D.4.1 Measured on this Mac (Apple M1 Pro, 8 cores; 28 Nov 2026)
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

#### D.4.2 Totals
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

#### D.4.3 If it's too long, cut in this order
1. Step B: f values 4 → 3 (drop 2 if step A's sanction shares are already high at 1, otherwise 0.25). Saves 21 runs.
2. A1: 16 → 12 configurations (93% chance of a configuration in the best 20%). Saves 12 runs.
3. A2: 8 → 6 configurations (drop batch 32 and 128). Saves 6 runs.
4. Validation 500 → 250 episodes (the seed spread still dominates). Saves about 1 h on the Mac.

Seeds stay at 3 in every case.

### D.5 The tooling (stage 2)

`src/harvest/sweep/steps.py` and `src/harvest/sweep/summary.py`. They reuse the sweep engine's searches (`src/sweep/engine/sampling.py`), which now include
`latin_hypercube`, and the experiment runner's commands (`src/experiments.py`). Tests are in `tests/harvest/test_harvest_sweep.py`.

| Command (`python -m src.harvest.sweep.steps …`) | What it does |
|---|---|
| `list <sweep>` | The commands, one group per society type and configuration (one Isambard 3 job script each). Each group has each seed's training (`… train <sweep> --config c03 --seed 201`, which checks early stopping), then each seed's validation as its own `run.py test` command. `--raw` prints bare `run.py train` commands instead, with no early stopping. |
| `run <sweep> --max-workers 8 [--phase train\|validate\|all]` | Runs everything not done on this machine, each validation as soon as its training is done. |
| `train <sweep> --config <id> --seed <s>` | One training run, checked for early stopping every `--poll-seconds` (default 60). |
| `status <sweep>` | Training and validation state of every run. |
| `summarise <sweep>` | `sweep_results.csv`, `ranking.csv`, `curves/`, `sensitivity.png`, `summary.md` in the sweep's folder. |
| `refine <A1 sweep> --out configs/sweeps/harvest_A2.yaml` | Writes step A2 around A1's winner (§D.2.1), compared with A1's `c00` and winner. |
| `write-final <sweep> [--config <label>]` | Writes the chosen configuration to `configs/training/harvest_final.yaml`. |

- **Sweep files:**
  - `configs/sweeps/harvest_A1.yaml` (approved design)
  - `configs/sweeps/harvest_pilot_A.yaml` (stage 3)
  - `configs/sweeps/harvest_B.yaml` (step B; needs `harvest_final.yaml` first)
  - `configs/sweeps/harvest_A2b.yaml` (baseline runs for step S's new candidate S:lr044, §D.7.3)
  - `configs/sweeps/harvest_S.yaml` (step S, §D.7; selection rule `step_s`, baseline scores read from A1, A2 and A2b; early-stopped runs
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

### D.6 Decisions (approved 28 Nov 2026)

1. **Ranges** (§D.1.3) as proposed, except that **γ = 0.9 is swept too** (still flagged, §D.1.2). Learning rate 1e-2 stays out.
2. **Exploration length is swept** (E ∈ {1,000, 2,000, 4,606}), with today's stopping rule kept for every run.
3. **Validation in basic only**, 500 episodes at test seed 3000.
4. **Selection rules** (§D.3.2, §D.3.3) as written, fixed before anything runs.
5. **f values for step B**: {0.25, 0.5, 1, 2}, if step B is run.
6. **Fresh test seed for the final experiments: 4000** (§D.2.3). The reward trials stay as they were, at 1000.
7. **A full solo training run is timed** (c00's configuration, seed 201), to replace §D.4.1's estimate.
8. **Step S added after step B (2 Dec 2026).** Non-converged runs count against a candidate (gate and score); hoarding does not. Step
   B's first run (with A1:c13) is not used for choosing f; it is kept as c13's results in step S. No cuts (§D.7.6).
9. **Divergence and collapse (2 Dec 2026).** A run's divergence test uses the median final loss of all 252 step S runs (§D.7.4). A run
   with 2.5 or more deaths per validation episode fails, in steps S and B. Step B's D condition becomes step S's failure definition
   (§D.7.5).
10. **Today's values with f = 1 adopted before step S finished (3 Dec 2026).** After wave 2, S:ref (today's learning parameters) had
    the fewest failed runs (2 of 42, both at the cap) and, at f = 1, fewer deaths than at f = 0.5 for 6 of the 7 types. It was written
    to `configs/training/harvest_final.yaml` (`write-final --config ref_f1`) and the final experiments started with it
    (`configs/training/final_harvest.yaml`, docs/final_training.md). Step S was paused partway (S:c04 partly run; S:lr044 and S:c07
    not started) and resumes after the final experiments.

### D.7 Step S: screening learning parameters on every society type (approved 2 Dec 2026, no cuts)

> Revived on 17 Dec 2026 as a step of the current engine, with Isambard 3's candidates and four changes (§16). What follows is the
> Mac-era design, kept as written.

Step S comes between step A and step B. It chooses the final learning parameters from step A's candidates by what matters for the final experiments: as many agents as possible learning well and living as long as possible, in every society type that uses the sanction, with training that converges.

- Each type is compared only with itself, never with another type.
- Step A's baseline score is used only as a tie-break.
- Hoarding is reported but does not exclude a run or a candidate.

#### D.7.1 Why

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

#### D.7.2 Candidates

Configurations that are good on baseline and spread down the learning rate, with today's values as the reference to beat.

| Label | Source | lr | γ | E | Target interval | Buffer | Baseline score (sd) | Baseline training episodes | Why it's here |
|---|---|---|---|---|---|---|---|---|---|
| S:c13 | A1:c13 | 1.78e-3 | 0.97 | 1,000 | 250 | 100,000 | 1.0056 (0.0010) | 2,567 | Step A's winner. Already run: B:c00 (f = 1) and B:c02 (f = 0.5). |
| S:lr089 | A2:c00 | 8.9e-4 | 0.97 | 1,000 | 250 | 100,000 | 1.0044 (0.00006) | 2,933 | c13 with lr × ½. |
| S:lr044 | new | 4.4e-4 | 0.97 | 1,000 | 250 | 100,000 | to be run (§D.7.3) | — | c13 with lr × ¼. Completes the learning-rate ladder. |
| S:c04 | A1:c04 | 6.77e-4 | 0.95 | 2,000 | 100 | 25,000 | 1.0043 (0.0003) | 4,133 | Lower lr plus γ, E and the target interval. |
| S:c07 | A1:c07 | 2.76e-4 | 0.90 | 2,000 | 250 | 25,000 | 1.0039 (0.0001) | 3,500 | Low lr and very consistent seeds. Tests the γ = 0.9 concern (§D.1.2) on agents that need to throw. |
| S:ref | A1:c00 (today's values) | 1e-4 | 0.95 | 4,606 | 50 | 100,000 | 1.0000 (0.0061) | 6,833 | The reference. Every type's scores are relative to it. |

Hidden units 128 and batch 64 throughout; the other values are from step A.

Left out:
- A1:c01: a slower version of today's values.
- A2:c07 (batch 128) and A2:c02 (γ 0.95): both keep c13's learning rate.
- The width and batch variants: all lower on baseline.
- The configurations excluded in A1 and A2 (A1:c02, A1:c15, A2:c01): they also had the lowest M5 (158.9, 168.4 and 154.7 days), so dropping the hoarding exclusion doesn't bring them back.

#### D.7.3 Runs

- Societies: the 7 types that use the sanction (utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto). Homogeneous, basic, 4 agents, 200 days.
- f ∈ {0.5, 1.0}. The learning rate and f interact (§D.7.1), so one f isn't enough.
- Seeds 201–203. Same stopping rule (10,000 cap), early stopping and validation as steps A and B (500 basic episodes, test seed 3000).
- Ethics runs: 5 new candidates (S:lr089, S:lr044, S:c04, S:c07, S:ref) × 7 types × 2 f × 3 seeds = 210 runs. S:c13 reuses step B's 42.
- Baseline runs for S:lr044 only: 3 runs (seeds 201–203), so it has a step A score like the others. They are ranked with A1 and A2, relative to A1:c00, in their own small step (harvest_A2b.yaml, §D.7.7).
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

#### D.7.4 Selection rule (fixed before running)

For candidate k, type t, f and seed s, with each run's validation means of M4 and M5:

**1. Failed runs.** A run fails if any of these hold:
- it stopped at the 10,000-episode cap;
- it was stopped early (§D.2.4);
- it diverged: NaN or infinite loss, or a final loss more than 100 times the pooled median (below);
- it is degenerate other than by hoarding: never eats, never moves, or uses one action for over 95% of actions (§D.3.2);
- it collapsed: its validation averages 2.5 or more deaths per episode (the early-stopping threshold, §D.2.4). *(Added 2 Dec 2026.)*

N(k) is the number of failed runs out of 42.

Hoarding is not a failure. Carried berries and deaths with ≥ 2 berries are reported for every run.

**Divergence: the pooled median (decided 2 Dec 2026).** The median is over every run in step S, all 252 of them. §D.3.2 says "the median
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

**4. Within noise.** Candidates within one pooled standard error of the best are tied: sqrt(sd_a²/3 + sd_b²/3), with sd the SD of score(k, s) over the 3 seeds (§D.3.2). Ties go to, in order:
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

#### D.7.5 Then step B again

Step B is rerun with step S's choice. That candidate's f = 0.5 and f = 1 runs are reused (same configuration, seeds and validation), so only f = 0.25 and f = 2 are new: 42 runs.

**Decided 2 Dec 2026: step B's D condition becomes step S's failure definition, with a collapse backstop in both steps** (§D.3.3).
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

The step B tooling has it too (2 Dec 2026, §D.3.3). Re-summarising step B's first run would now give different failures; it isn't
used for choosing f, and its summary from 1 Dec is kept in `runs/sweeps/harvest/B/results/`.

#### D.7.6 Budget (scaled from §D.4; to be checked against the first runs)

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

#### D.7.7 Tooling (done 2 Dec 2026)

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

Sweep files, as written (the drafts, except that `harvest_S.yaml` keeps the ids already in use, §D.7.3: lr089 c00–c01, c04 c02–c03, ref c04–c05, lr044 c06–c07, c07 c08–c09):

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

#### D.7.8 Edits elsewhere in this document (done 2 Dec 2026)

- §D.0 Summary: add the row "Step S: step A's candidates and today's values on the 7 sanction-using types at f ∈ {0.5, 1}, 3 seeds. A convergence gate, then M4 and M5 relative to today's values within each type." Step B's row now reads "after step S".
- §D.2.1: "Step A's winner is written to harvest_final.yaml" becomes "step S's choice".
- §D.3.2: add "In step S, hoarding is reported, not excluding (§D.7.4)." Step A's results are unchanged: dropping the hoarding exclusion there would not change its top configurations (§D.7.2).
- §D.3.3: the decision in §D.7.5.
- §D.5: add harvest_A2b.yaml, harvest_S.yaml, the step_s rule and the validation of early-stopped runs.
- §D.6: add decision 8 (and decision 9, the divergence median and the collapse backstop): "Step S added after step B (2 Dec 2026). Non-converged runs count against a candidate (gate and score); hoarding does not. Step B's first run (with A1:c13) is not used for choosing f; it is kept as c13's results in step S."
- Appendix B text: after "…were treated as tied, and ties went to the more stable, then the cheaper configuration.", add: "The best configurations, and the previous values, were then trained on every society type that uses the sanction (f = 0.5 and 1, 3 seeds). Configurations with clearly more runs that failed to converge were dropped. The remaining ones were ranked by M4 and M5 relative to the previous values, within each society type, averaged over types and f. No society type was compared with another." The table's "Chosen" column takes step S's choice.
- Reporting: A1:c13 won step A by the pre-set rule but did not converge at f = 1 for the ethics societies. This is reported with §D.7.1's table, not left out.

### D.8 Appendix B text (draft; values filled in after the sweep)

*(The earlier sweep's draft; §12 has the learning-parameter sweep's.)*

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

---

## 16. Step S on Isambard 3: the screen, one set of learning parameters for every society (17 Dec 2026)

Harvest's sweep, run on Isambard 3 (`runs/harvest/harvest_sweep_learning/`), chose A1:c04 on baseline societies alone. Step S trains
candidate learning parameters on every ethics society too, and chooses **one set for every society**, so that the societies still
differ only in their principle. It revives Appendix D's step S (§D.7), never finished on the Mac, as a step of the current engine,
with four changes (§16.2).

### 16.1 Why

The sanction calibration's stage 3 (docs/sanction_calibration.md §10.3) trained every ethics society with A1:c04, and the runs pulled
to the Mac (`runs/harvest/harvest_isambard/harvest_isambard/calibration/README.md`) show it doesn't suit them:
- **28 of the 105 runs** stopped at the 10,000-episode cap without converging.
- **Several seeds collapsed late in training.** Their test agents lived 81–117 days, against about 160 for the other seeds.
- **At the same f = 1, harvest_final's learning values (A1:c00) give more sharing and longer lives.** Every ethics society throws two to
  five times as many berries, and its agents live 10–55 days longer.

This is what §D.7.1 found on the Mac: a learning rate that is safe for baseline agents is too large for ethics agents, and more so as
f rises. The likely reason (untested) is that the sanction enlarges the Q targets and the temporal-difference errors. Baseline agents
never throw, so a sweep on them alone can't see this.

### 16.2 Decisions (17 Dec 2026)

- **One set of learning parameters for every society.** Each type is still compared only with itself (§16.4), never with another.
- **f = 1 and 2.** These are the values the calibration's stage 3 will train with, replacing §D.7's 0.5 and 1. Training gets less
  stable as f rises, so step S screens at the values it will be used at.
- **Isambard 3's candidate list (§16.3), rebuilt around A1:c04.** §D.7.2's Mac list was built around A1:c13, since dropped. The new list
  separates the two suspected causes, learning rate and exploration length, which change together between c04 and c00.
- **Late collapses are failures** (§16.4, rule 1). In stage 3, two collapsed seeds would have passed §D.7.4's rules: egalitarian at
  f = 2 seed 5 (converged, 2.26 deaths an episode) and veto at Rule A's f seed 3 (converged, 1.96).
- **Balance is a requirement, not a tie-break** (§16.4, rule 3). §D.7.4 only broke ties on the worst cell, so a candidate that suits five
  types and breaks egalitarian could win on its mean.
- **The baseline society must not fail either** (§16.4, rule 3). Every candidate is also trained on it.
- **This changes §4.1's rule** that the sweep trains baseline societies only, "so the parameters aren't chosen for how well any
  principle does". The protection now comes from comparing each type only with itself, and from choosing one set for all.

### 16.3 Candidates and runs

Every candidate is an earlier configuration of this sweep (`from`), with any changes. Hidden units 128, batch 64 and γ 0.95 throughout.

| Candidate | From | lr | E | Target interval | Buffer | Why it's here |
|---|---|---|---|---|---|---|
| ref | A1:c00 | 1e-4 | 4,606 | 50 | 100,000 | harvest_final's values, the reference every cell's scores are relative to |
| c04 | A1:c04 | 6.77e-4 | 2,000 | 100 | 25,000 | the sweep's choice |
| c04_lr050 | A1:c04 | 3.39e-4 | 2,000 | 100 | 25,000 | c04 at half its learning rate |
| c04_lr025 | A1:c04 | 1.69e-4 | 2,000 | 100 | 25,000 | c04 at a quarter of its learning rate |
| c04_e4606 | A1:c04 | 6.77e-4 | 4,606 | 100 | 25,000 | c04 with harvest_final's exploration length |

- **Runs:** each candidate × 7 ethics societies × f ∈ {1, 2} × seeds 201–203 = 210 ethics runs.
- **Baseline runs:** ref and c04 reuse A1's runs (`A1/config_c00`, `A1/config_c04`). The other three train their own, 9 runs, so 219
  new runs in all.
- **Training and validation:** as A1's (until converged, cap 10,000; 500 validation episodes at seed 3000). The early-stopping check is
  unchanged. For an ethics society, the training reward it reads includes the sanction.
- **Folders:**
  - `S/config_<id>/<society>_f<f>/seed_<s>/{train,validate}/`, with a training config per f, `S/config_<id>/training_config_f<f>.yaml`;
  - `S/config_<id>/baseline/seed_<s>/`;
  - `S/sweep_results.csv` (one row per run, with its failure), `S/cells.csv` (one row per candidate and cell), `S/ranking.csv`,
    `S/summary.md`, and `S/curves/`, one figure per candidate and cell.

### 16.4 Selection rule (fixed before running)

A cell is one ethics society at one f: 14 cells. The values are `SCREEN_SELECTION` in `src/sweep/engine/spec.py`. A sweep file may
change them in `screen: selection:`, and they are then frozen with it.

**1. Failed runs.** A run fails if:
- it was stopped early, or stopped at the 10,000-episode cap without converging;
- it diverged, or is degenerate other than by hoarding: never eats, never moves, one action over 95% (§D.3.2). The divergence median is
  pooled over every step S run, as in §D.7.4;
- it collapsed: its validation averages 2.5 or more deaths an episode;
- **it collapsed late:** its agents live (M5) under **0.75** of the median M5 of every candidate's validated runs in its cell. Stage 3's
  collapsed seeds lived 0.47–0.70 of their society's median, and the next seeds 0.74 or more, so 0.75 separates the two. In step S the
  median is over 15 runs, every candidate's, so one bad candidate can't move it much.

Hoarding is reported, not a failure, as in §D.7.

**2. Score.** In each cell, a run's score is ½ · M4/M4(ref) + ½ · M5/M5(ref), with ref's mean over its seeds in that cell
(`selection.scores`, as in A1 and A2). A seed's score is the mean over the 14 cells, and a candidate's score is the mean over its
seeds. Failed runs keep their scores.

**3. Out.** A candidate is out of the ranking if:
- any of its baseline runs failed;
- **balance:** any cell lost more than 1 of its 3 seeds, or any cell's mean score is under **0.9**;
- **gate:** it has more failed ethics runs than the fewest of any candidate plus 2 (§D.7.4);
- even the fewest is more than 4 (about 10% of 42). Then nothing is chosen: stop and decide.

**4. Ties.** Candidates within one pooled standard error of the best are tied (as in A1 and A2). Ties go to the higher worst cell, then
fewer failed runs, then fewer training episodes.

**Never used:** any comparison between types.

### 16.5 Running it on Isambard 3

The sweep was frozen there on 8 Dec 2026, so going on records the new commit and the changed sweep file in its manifest
(`--allow-changed`):

    git pull                                               # this commit, in ~/PriENE
    python run.py sweep --harvest --dry-run                # S: 219 runs to do (A1 and A2: 0)
    python run.py sweep --harvest --list --allow-changed --account <a> --setup <file> --time 24:00:00
    cd runs/harvest/harvest_sweep_learning && for f in jobs/S_config_*.sh; do sbatch "$f"; done
    python run.py sweep --harvest --summarise              # once every job has finished: S/summary.md
    python run.py sweep --harvest --write-final            # S's winner, to configs/training/harvest_isambard_S.yaml

There are 38 job scripts:
- 35 of 6 runs each, one per candidate and society (`S_config_<id>_<society>.sh`: 2 values of f × 3 seeds);
- 3 of 3 runs each, the new baseline runs (`S_config_<id>_baseline.sh`).

Resubmitting a script continues its runs.

The job scripts' runs (`run.py sweep --run`) don't pass `--allow-changed`. Each run goes on in exactly the state `--list
--allow-changed` allowed: the manifest records that state's fingerprint (the commit, any uncommitted code, every frozen file's hash).
Until 22 Dec 2026 runs checked against the frozen commit alone, so every step-S job would have refused to start. **Don't pull or
change code while the jobs are queued or running:** any other state is refused until `--list --allow-changed` is run again.

### 16.6 After it

- **If ref or c04 wins,** the learning file is `configs/training/harvest_isambard_S.yaml` all the same.
- **Recalibrate with it.** The calibration's training config composes the new file in place of `harvest_isambard.yaml`. Rerun stage 1
  (5 baseline societies), then stage 3 at f = 1 and 2, in a new calibration folder so that today's isn't overwritten.
- **Fruit Market:** its stage 3 also uses learning parameters chosen on baseline societies. Look at its results when it finishes,
  before deciding on a step S there.

### 16.7 Code

The engine's steps are A1, A2 (A3 if the plug-in has a confirmation), then S if the sweep file has a `screen:` block
(`configurations.sweep_steps`). The pieces:
- `spec.check_screen`: the block (ethics societies, positive values of f, candidates that change only learning parameters, the
  reference, the selection rule).
- `configurations.screen_configurations`: each candidate from its earlier configuration (`origin`); a training config per f.
- `runs.screen_runs`: a run carries its society and f, which give its folder, training config and `--agent-type`; the plug-ins'
  `train_flags` and `validate_flags` take the agent type.
- `selection.screen`: rules 1–4, reusing `scores` and the tie and ordering helpers that `rank` uses.
- `summary.write_screen_summary`: the summary.
- `cli`: job scripts by candidate and society.
- Plug-ins: a plug-in that can be screened says how (`Environment.screen`: harvest's survival metric M5, its deaths measure, hoarding
  not a failure); the others refuse a screen block.
- Tests: `tests/test_sweep_pipeline.py` (`test_step_s_*`, `test_a_screen_block_*`).
