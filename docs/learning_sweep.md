# Learning-parameter sweep: one method for every environment

Approved on 3 Dec 2026 and implemented (stage 2; §13 lists the commits). The user guide is §11, and Appendix B's text and table are
§12. Stage 3, the pilot (§10), hasn't been run (only the smoke runs); running the sweep on Isambard 3 is in docs/isambard3.md §2. §0–§10 are the design as approved, with the decisions of §9.

> **Since then (4 Dec 2026).** The engine is the only sweep code: the earlier tool (`spec.py`, `runner.py`, `run.py`, `summarise.py`)
> and harvest's earlier steps A1–S (`harvest.py`, `harvest_summary.py`) were removed, with their results. The plug-ins are in
> `src/sweep/environments/` (`harvest.py`, `fruit_market.py`, their data files in `data/`; until 7 Dec 2026 they were in
> `src/harvest/sweep/` and `src/fruit_market/sweep/`), a sweep writes into
> `runs/<environment>/<environment>_sweep_<name>/` (docs/data_layout.md), and Fruit Market's flag is `--fruit-market`. Harvest's
> random-policy reward can no longer be measured (it used the removed scripted-policy check); its measured value stays in
> `src/sweep/environments/data/harvest.json`. Names below are as they were when this was written.

**Read for this:** `src/sweep/` (spec.py, runner.py, run.py and summarise.py, the generic modules used by Fruit Market;
harvest.py and harvest_summary.py for harvest steps A1, A2, S and B); `docs/harvest_sweep.md`; `docs/fruit_market_sweep.md`;
`src/training_config.py`; `src/experiments.py`; `src/final_runs.py`; `src/run_record.py`; `src/convergence.py`; `run.py`;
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

The method in the brief is followed as written. Where it differs from what was approved for harvest (`docs/harvest_sweep.md`, 28 Nov)
or Fruit Market (`docs/fruit_market_sweep.md`, 13 Nov), the new sweep follows the brief. The old rules stay available only to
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
| Metric extraction | `harvest_summary.validation_metrics` (+ `multiseed_analysis.episode_metrics`); `summarise.run_metrics` (training reports) | ◐ | the metrics interface (§3.3) |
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
    learning: configs/training/harvest_learning.yaml     # learning parameters only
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
- **Harvest:** wraps `multiseed_analysis.episode_metrics` (M1–M5 from each agent's last row, berries held plus eaten).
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

### 4.1 Harvest (`docs/harvest_sweep.md`)

| | |
|---|---|
| Training | basic, 4 agents, 200 days, no seasons, homogeneous baseline societies; until converged, cap 10,000; checkpoint every 10 episodes; 1 thread |
| Rewards (fixed) | `configs/training/rewards/suggested_s1_penalty10.yaml` (from `harvest_final.yaml`), split out unchanged; baseline agents get no sanction |
| c00 | today's learning parameters (lr 1e-4, γ 0.95, E 4,606, target 50, buffer 100,000, width 128, batch 64), which are also S:ref's |
| Ranges | default, narrowed as already approved: γ ∈ {0.9, 0.95, 0.97, 0.98, 0.99}; E ∈ {1,000, 2,000, 4,606} (at most 4,606, so every run has ≥ 5,400 episodes at the floor before the cap); target {50, 100, 250, 1000}; buffer {25,000, 100,000} (the list buffer slows above that); lr log-uniform [3e-5, 3e-3]; width {64, 128, 256}, batch {32, 64, 128} |
| Validation | 500 episodes of basic at validation seed 3000 |
| Primary metrics | M4 (total berries, held plus eaten) and M5 (mean days lived), as approved |
| Reported | M1–M3, deaths per episode, all-survive share, action shares, berries carried, hoarding deaths |
| Degenerate | eat < 1% of actions or < 1 berry eaten per agent-episode; move < 1%; one action > 95%; carried > 3 berries on average or > 25% of deaths with ≥ 2 berries (hoarding); diverged |
| Early-stopping failure (at E + 500, over E+301…E+500) | mean deaths ≥ 2.5 of 4; mean reward below the random policy's; NaN loss |
| Random policy | measured by a scripted random policy (`src/harvest/scripted_decision_module.py`) on 200 episodes at seed 3000 under the fixed rewards, written to `src/harvest/sweep/data/harvest.json`. Today's −8.3 was the mean of c00's first 200 exploring episodes; the measured value replaces it, and both are reported in the pilot. |

### 4.2 Fruit Market (`docs/fruit_market_design.md`, `docs/fruit_market_sweep.md`)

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
