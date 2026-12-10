# Code review

A review of the whole codebase (`dev` at `dab31368`) for bugs, inconsistencies, reuse, speed, dependencies and unclear code.

Paths are as they were then. Since 7 Dec 2026: `src/data_handling/` is `src/data_analysis/` (its `data_analysis.py` is
`society_analysis.py`), harvest's analysis (`src/harvest/data_handling/data_analysis.py` and `metrics.py`) is
`src/data_analysis/environments/harvest.py`, and the sweep plug-ins (`src/<environment>/sweep/plugin.py`) are
`src/sweep/environments/<environment>.py`.

**Status:** Stage 3, fixes. Approved and made: the analysis bugs (B1, B2, B3, B8); test runs taking their days and number of agents
from their checkpoint (B7, B22); one launcher for both runners (R1, with B4, B12, I2); the freezing gaps (B13, B14); seasons (B10, which
changes results). Since then: B5, B6, B9, B11 and B15–B30, D1 (one environment file), I6 (one Gini), N1's mitigation (TensorFlow on one
thread in the tests) and N3. Not to be changed: Melting Pot's engine (B31). See [Stage 3](#stage-3-fixes) at the end.

Each finding gives:
- its **id**: B bug, I inconsistency, R reuse, S speed, D dependency, U unclear;
- its **severity**: high, medium or low;
- **where** it is;
- **what is wrong**;
- the **evidence**;
- the **fix**;
- the **effort**: S (under an hour), M (a few hours) or L (a day or more);
- **EXACT** (every reference output stays byte-identical) or **CHANGES RESULTS**.

Every finding below was confirmed by reading the code. Where marked "test", a snippet or a test was also run. Tool output was not
reported unless confirmed.

## Stage 1: the safety net

| Check | Result | Raw output |
|---|---|---|
| Test suite (`pytest -n 8`) | 1,264 passed, 2 xfailed, 1 failed (see below) in 3 min 20 s | `pytest_coverage.txt` |
| Coverage (in-process) | 85% of `src/` and `run.py` (7,936 statements, 1,188 missed) | `pytest_coverage.txt`, `uncovered_functions.txt` |
| Reference outputs (`tests/reference_outputs.py`) | All 1,314 hashes match, in both runs | `reference_outputs_run1.txt`, `reference_outputs_run2.txt` |
| Determinism (the reference runs twice, hashes compared) | Identical: the two runs' hash files are byte-identical | `determinism.txt` |
| ruff (lint, broad rule set) | 314 findings, nearly all style (127 import order, 52 mutable class defaults, 36 `open` without `with`) | `ruff.txt`, `ruff_statistics.txt` |
| mypy (lenient: `--ignore-missing-imports --check-untyped-defs`) | 154 errors in 33 files. Nearly all are `None` defaults on fields annotated `int`/`str` (U9); none is a runtime bug on today's call paths | `mypy.txt` |
| vulture (dead code) | 33 candidates; 6 confirmed dead (U10), the rest Keras or Mesa hooks, test helpers or test checks | `vulture.txt` |
| deptry (dependencies) | 27 issues; confirmed: 2 missing direct dependencies (D1); the Fruit Market list is needed transitively (D2) | `deptry.txt` |
| pip-audit | 82 known vulnerabilities in 9 packages; none in code this project runs in a way that exposes them (D6) | `pip_audit.txt` |

**The one failure is the coverage run's, not the code's.**
- The failing test is `tests/test_final_runs.py::test_a_run_given_its_folder_writes_its_checkpoint_and_reports_only_into_it`.
- It checks that nothing appears in the repository root during a run. With `--cov`, coverage's worker files (`.coverage.<host>.pid…`)
  appear there.
- It passes without coverage (1,265 passed at `dab31368`).

**The two xfails are one test with two parameters,
`tests/harvest/test_agent_norms_output.py::test_every_predicate_is_informative_under_trained_policy[baseline|utilitarian]`.**
- They need the paper's `200_days` checkpoints. Those were trained while other agents' observation slots were reshuffled every step.
- Under that old policy some slots never reach the top bins.
- The test is to be revisited with agents retrained on ordered slots, such as the final experiment's.

**Coverage understates what is tested.**
- Most of what is missed in `run.py` (57%) and `src/run_interface/execute.py` (46%) runs in subprocesses: the reference outputs and
  the `run.py` subprocess tests.
- Coverage doesn't follow subprocesses.
- Never run at all, in-process or by subprocess:
  - `src/fruit_market/check_environment.py` (0%);
  - the graphing and significance code in `src/data_handling/data_analysis.py` (44%) and `src/harvest/data_handling/data_analysis.py`
    (15%);
  - `norm_processing.process_norms` (54%);
  - `final_runs.preflight` and `main`;
  - the sweep plug-ins' `measure_random_policy`;
  - `fruit_market/scripted.py`'s policies.
- The full list of the 98 functions never executed in-process is in `docs/review_tooling/uncovered_functions.txt`.

**New tests:** `tests/test_review_findings.py` has one test for each of B1–B10.
- Each fails on today's code and is marked `xfail(strict=True)`.
- A fix makes its test pass, and strict then fails the run until the marker is removed and the test is moved beside its module's
  tests.
- The suite now gives 1,265 passed, 12 xfailed.

## Bugs

### Analysis (affects the paper's statistics)

**B1 | high | `src/data_handling/multiseed_analysis.py:250-251` | test**
- **What:** `mixed_model.csv`'s `seed_variance` and `episode_variance` are swapped.
- **Why:** statsmodels orders variance components by name. `fit.vcomp[0]` is `episode`, not `training_seed`.
- **Evidence:** a fit on data with seed sd 5 and episode sd ≈ 0 gives `exog_vc.names == ['episode', 'training_seed']` and
  `vcomp == [0.0005, 10.8]`. The code reports 0.0005 as the seed variance.
- **Fix:** `vc = dict(zip(fit.model.exog_vc.names, fit.vcomp))`, then `vc["training_seed"]` and `vc["episode"]`.
- **Effort:** S. **CHANGES RESULTS:** `mixed_model.csv` only. No reference output covers analysis.

**B2 | high | `multiseed_analysis.py:315, 331` (`norms_by_seed`, `learning_curves`) | test**
- **What:** both read `<run>/data/results/current_run/`. Since every run writes into its run folder's `reports/`, they find nothing.
  So `norms.csv` and `learning_curves.csv` come out empty, and summary.md has no norms section, with no warning.
- **Fix:** use `run_record.results_folders(run)`, as `episode_metrics` already does.
- **Effort:** S. **CHANGES RESULTS:** those files, empty until now.

**B3 | high | `multiseed_analysis.py:52-62, 459-460` | test (part a)**
- **What (a):** `run_folders` globs `<mode>/*/*/*/run.json`. The final experiment's training runs are `train/<society>/seed_<s>/`, one
  level shallower, so none is found.
- **What (b):** given the final experiment's file, `experiment_folder` and `analyse` plan it with `experiments.plan` (the generic
  layout). So every one of its 320 test runs is reported missing.
- **Fix:** find runs with `glob("**/run.json", recursive=True)` and filter on the recorded mode. For a final experiment
  (`final_runs.is_final_experiment`), take the expected runs from `final_runs.plan`.
- **Effort:** M. **CHANGES RESULTS:** analysis only.
- **This must be fixed before analysing `harvest_final`.**

**B8 | low | `src/data_handling/norm_processing.py:133-139` | test**
- **What:** `_merged.json` is opened with `"a+"`. Analysing again into the same folder appends a second JSON document, and the file is
  no longer valid JSON. The `_merged_keys.txt` written beside it uses `"w"`.
- **Fix:** open it with `"w"`.
- **Effort:** S. **EXACT** for a fresh folder.

**B11 | low | `src/data_handling/data_analysis.py:139-182`**
- **What:** `_test_all_variables_significance` raises `UnboundLocalError` when no column is numeric. Any ANOVA or Tukey error is caught
  by a bare `except Exception` and only printed. A failed Cohen's d returns `0`, not `None`, so it reads as "no effect".
- **Fix:** initialise the results, catch narrower exceptions, and return `None` on failure.
- **Effort:** S. **EXACT.**

### Experiments and final runs

**B4 | medium | `src/experiments.py:204-210` (`launch`) | test**
- **What (stopped runs):** any non-zero exit counts as "failed". A run that stopped when asked (exit 3, status "stopped") is reported
  failed.
- **What (running runs):** a run already running elsewhere exits non-zero with "already running", and is also reported failed.
- **Contrast:** `final_runs.Launcher` handles both cases (lines 425, 462).
- **Fix:** keep "stopped" for exit 3, and skip runs whose status is "running". Better still, share the launcher (R1).
- **Effort:** S. **EXACT.**

**B12 | medium | `src/experiments.py` (`run_experiment`)**
- **What:** the generic runner never calls `process_pool.forward_stop_signals()` (only final_runs does, `final_runs.py:447`). A SIGTERM
  to the runner kills it and orphans its children, which keep training unwatched with status "running".
- **Fix:** forward signals when the default `launch` is used, and check `process_pool.stopping()` before each launch.
- **Effort:** S. **EXACT.**

**B13 | medium | `src/final_runs.py:689`**
- **What:** `--verify` records `checkpoint_checksums`, and nothing ever reads them. A checkpoint changed after verify is tested
  silently.
- **Fix:** before launching test runs, recompute each trained run's hash and refuse any mismatch.
- **Effort:** S. **EXACT.**

**B14 | medium | `src/final_runs.py:330, 645-695`**
- **What (packages):** the manifest records `packages` (Python, TensorFlow, NumPy …), but neither `check_frozen` nor `verify` compares
  them with the running environment. A run continued under another TensorFlow passes every check.
- **What (`--allow-dirty`):** with it, any later uncommitted state is accepted, even content different from what was frozen.
- **Fix:** compare packages in `check_frozen`, accepting those in `code_history`. For `--allow-dirty`, record a hash of
  `git diff -- CODE_PATHS` and compare it.
- **Effort:** S–M. **EXACT.**

**B15 | low | `src/final_runs.py:816` (`preflight`)**
- **What:** the continuation run's return code is ignored. A crash shows only as "N files differ".
- **Fix:** check `returncode` first.
- **Effort:** S. **EXACT.**

**B16 | low | `src/process_pool.py:51-77`**
- **What:** a stop signal arriving between `popen()` and `_processes.add()` isn't forwarded to that child, and `launch` doesn't check
  `stopping()` before starting a process. If `wait()` raises, the child is dropped from `_processes` but left running.
- **Fix:** check `stopping()` under the lock after adding the process, and terminate a still-running child in a `finally`.
- **Effort:** S. **EXACT.**

### Run interface (`run.py`, `src/run_interface/`)

**B7 | high | `src/run_interface/resolve.py:205-215` | test**
- **What:** a recorded test run can't be run again with `--config <its folder>` unless its days are 200 (harvest), or its steps and
  players are 1000 and 16 (Fruit Market).
- **Why:** run.json records the days the checkpoint gave. Read back, they are a file value for `days`, which applies only to training,
  so it is refused.
- **This breaks** docs/data_layout.md's "`python run.py <mode> --config <the run's folder> --yes` runs it again", and goes against
  run_interface.md §2.4.3, where only a value that *differs* from the checkpoint's is refused.
- **Evidence:** a 50-day checkpoint's test, recorded and read back, gives
  `['--days: not a condition of colours test runs (only train)']`.
- **Fix:** in a test, accept a file's days, steps or players when they equal the checkpoint's, and refuse them only when they differ.
- **Effort:** S. **EXACT.**

**B17 | high | `run.py:521-526` (`described_run`)**
- **What:** a flag counts as given only when its value differs from argparse's default. So `--config <run> --seed 42` (or
  `--test-seed 1000`, `--checkpoint-every 1`, …) is dropped and the file's value wins. That reverses the documented precedence
  (flags > `--config`).
- **Evidence:** `if value is not None and value != parser.get_default(dest): flags[name] = value`.
- **Fix:** detect the flags actually given: parse a second time with `argparse.SUPPRESS` defaults.
- **Effort:** S. **EXACT** for runs given without such a flag.
- **Test:** to be written with the fix. It needs `run.py` as a subprocess, because run.py parses its arguments at import.

**B18 | medium | `src/run_interface/execute.py:147-153` (`training_config_of`)**
- **What:** a test given a training config equal to the default (e.g. `configs/training/harvest.yaml`) skips the check against the
  checkpoint's recorded config. It then tests with the default even when the checkpoint was trained with another.
- **Contrast:** `resolve._training_config` refuses this case, so described runs and prompt runs disagree.
- **Fix:** always compare `given` with what the checkpoint was trained with.
- **Effort:** S. **EXACT** for valid runs; a mismatched run now fails.

**B19 | medium | `execute.py:388-391` (Fruit Market test)**
- **What:** a Fruit Market test's `--training-config` is loaded with no check against the checkpoint's. Composed parts
  (`--learning/--rewards/--sanction`) are ignored.
- **Fix:** use `training_config_of(config, checkpoint_path)` as harvest does.
- **Effort:** S. **EXACT.**

**B20 | medium | `run.py:262-272, 620-630` (prompt flow)**
- **What:** without `--yes`, `--preset` or `--config`, the flags `--learning`, `--rewards`, `--sanction` and `--purpose` are silently
  ignored. The prompt flow builds `TrainingConfigRef(path=args.training_config)` and the default `SeedConfig.purpose`. So
  `python run.py train --learning X` trains with the scenario's default config without saying so.
- **Fix:** send runs given any of these flags to `described_run`, or refuse the flags.
- **Effort:** S. **EXACT.**

**B21 | medium | `src/run_interface/interactive.py:60-64, 100, 141`**
- **What (folder):** the summary's run folder and its "Same run: --config <folder>" line come from `naming.config_name`, which reads
  only `training.path`. `execute` names the folder with `training_config_of`, which also reads `training.learning`. With `--learning`
  parts, the summary shows (and the "same run" command uses) a folder the run never writes.
- **What ("will"):** "will" says "do nothing (complete)" for a complete direct test run. `enter_run_folder` actually reruns that run.
  It does the same for a complete direct training run given `--continue y`, which `enter_run_folder` continues.
- **Fix:** one function for the run's folder, and one for what happens to a run in a given state. Call each from both places.
- **Effort:** M. **EXACT** (run folders aren't outputs).

**B22 | medium | `resolve.py:237-257` (`_from_checkpoint`)**
- **What (Fruit Market):** in a test, the player count is `sorted(<n>_agents folders)[0]`, which sorts as text, so `16_agents` comes
  before `2_agents`. A described Fruit Market test of a checkpoint holding several player counts can't choose one.
- **What (harvest):** the checkpoint is read with the flag's or the default's `num_agents` before an answer or preset is known.
- **Fix:** sort numerically and refuse ambiguity without a flag. Settle `num_agents` before reading the checkpoint.
- **Effort:** M. **EXACT.**

**B23 | low | `src/convergence.py:121-126`, `execute.py:199`, `execute_fruit_market`**
- **What:** Fruit Market has no convergence monitor, so `--until-converged` is a no-op there. `training_finished` also globs
  `model_episode_reports_*`, but Fruit Market writes `fm_model_episode_reports_*`. So a complete Fruit Market run given
  `--until-converged` counts as unconverged, and every relaunch continues it.
- **Fix:** refuse `--until-converged` for Fruit Market, or support it. Pass the report prefix to `training_finished`.
- **Effort:** S. **EXACT.**
- **Status (9 Dec 2026):** supported. Fruit Market has its own convergence criterion (`src/convergence.py` `CRITERIA`), which
  `execute_fruit_market` runs with `--until-converged`, and `training_finished` finds `fm_` reports.

**B24 | low | `execute.py:393`, `naming.py:180-181`**
- **What:** a Fruit Market run's condition never includes the training config's name. Two Fruit Market training runs with different
  configs under one output root share a folder. The second prints "complete: nothing to do", or fails on a settings mismatch.
- **Fix:** add the config's name, as harvest does.
- **Effort:** S. **EXACT** for outputs; only new folder names change.

**B25 | low | `execute.py:118-130`, `run.py:558` vs `resolve.py:277`**
- **What:** a relative `--training-config` is resolved against the repository in `resolve` and `naming`, but against the working
  directory in `execute` and `run.py`.
- **Fix:** use `tc._repo_path` everywhere (and make it public).
- **Effort:** S. **EXACT.**

**B26 | low | `execute.py:133`, `resolve.py:284`**
- **What:** a sanction given as text is taken to be a number only if `str.replace(".", "", 1).isdigit()`. So `-0.4` or `1e-3` is read
  as a file path.
- **Fix:** one `number_or_path` helper using `float()`.
- **Effort:** S. **EXACT.**

### Sweep engine

**B5 | medium | `src/sweep/engine/selection.py:45` | test**
- **What:** a seed that is validated but has no score still counts in `n`. It has no score when its episode table is missing, or a
  primary metric is NaN. The configuration's score is then the mean of its other seeds, its NaN sd counts as 0 in the tie test, and it
  can win on one seed.
- **Evidence:** c00 scores 1,1,1; c01 scores 1.2,NaN,NaN; c02 scores 1.1,1.1,1.1. c01 ranks first.
- **Fix:** count only scored seeds, and exclude a configuration "not every seed scored" otherwise.
- **Effort:** S. **EXACT** where every validated seed has metrics.

**B6 | medium | `src/sweep/engine/runs.py:116-122` | test**
- **What:** `train()` skips a run that is "running", but `validate()` doesn't. A second process (a `--run` job beside the pipeline)
  launches a validation again into the folder of the one still running.
- **Fix:** skip "running" validations as well.
- **Effort:** S. **EXACT.**

**B27 | medium | `src/sweep/engine/cli.py` (`list_commands`, `run_one`)**
- **What:** the job-script route docs/learning_sweep.md §11.1 describes (`--list`, then `--run` per job) has three gaps:
  - it never freezes or checks the sweep (§6.2);
  - it never writes `A1/config_<id>/training_config.yaml`, which the listed commands point to, so a job on a fresh sweep has no config
    file;
  - A2 can be listed only once `pipeline_state.json` holds A1's winner, and only `pipeline.run` writes that (`--summarise` doesn't).
- **Fix:** in `list_commands`, call `freeze_or_check` and `write_configurations`. Have `--summarise` record the step's state as `run()`
  does.
- **Effort:** M. **EXACT.**

**B28 | low | `src/sweep/engine/pipeline.py:134`**
- **What:** `--config A2:A1:c03` (a natural label for a carried configuration) fails the unpacking with a traceback.
- **Fix:** `label.rsplit(":", 1)`, and check the step.
- **Effort:** S. **EXACT.**

### Agents and the harvest model

**B10 | medium | `src/harvest/model.py:276, 421-425, 656-675`; `scenarios/commons_harvest.py:156-165` | test**
- **What:** `_reset` puts the schedule in id order before `_restore_episode_state`. With seasons on, restoring then re-adds any
  original berry that was dormant at the end of an episode to the end of the schedule. So that episode's berries take their cells from
  `placement_rng` in an order that depends on the previous episode, and no longer matches `self.berries`.
- **Consequences:**
  - This breaks the documented rule (`_restore_schedule_order`'s docstring) that the order depends only on the seed and the episode.
  - A seasons training run continued from a checkpoint (a fresh model, berries in id order) diverges from the same run uninterrupted.
    The exact-continuation test runs without seasons, so it doesn't catch this.
- **Evidence:** basic, seasons on, seed 3, season length 2, over 8 episodes: the schedule's berries are out of id order after 4 of the 8
  resets.
- **Fix:** restore the schedule order after `_restore_episode_state` (in the base class and in commons' override).
- **Effort:** S. **CHANGES RESULTS:** seasons runs, from the first episode that begins with a dormant original berry. Runs without
  seasons are unchanged.
- **The final experiment isn't affected.** It trains without seasons, and an interrupted test restarts from scratch, so its seasons
  tests run uninterrupted and are reproducible. Fixing it would change the seasons tests' outputs, so it should be decided before
  those tests run.

**B9 | low | `src/agent/modules/dqn_decision_module.py:145-148` | test**
- **What:** `get_mean_loss` returns 0 when exactly one loss was recorded (`len(self.losses) > 1`).
- **Fix:** `if self.losses:`.
- **Effort:** S. **CHANGES RESULTS:** `mean_loss` in rare episodes (none of the reference outputs has one: their hashes didn't change).

**B29 | low (latent) | `src/harvest/model.py:757-761`**
- **What:** the agent report's in-memory rows order a scenario's extra columns by `extra_agent_report_columns()`, but the CSV row orders
  them by the dict. They agree only because commons builds the dict in column order.
- **Fix:** take the values by column name for both.
- **Effort:** S. **EXACT.**

**B30 | low (latent) | `dqn_decision_module.py:131`**
- **What:** `checkpoint_path.replace(".keras", ".saving.keras")` replaces every `.keras` in the path, including any in a folder's name.
- **Fix:** use the module's own `_write_atomically` (R3).
- **Effort:** S. **EXACT.**

### Fruit Market

**B31 | high (outside this code) | dmlab2d's LuaJIT; `src/fruit_market/backend.py:88`**
- **What:** Fruit Market is not reproducible with a fixed seed, even within one process. PriENE's seeding is correct: the episode seed
  reaches the Lua `random:seed`.
- **Why:** dmlab2d's LuaJIT randomises the order `pairs()` walks over text-keyed tables, separately for each Lua state. The trade
  level's `FruitType:spawn` (`meltingpot/lua/levels/trade/components.lua:72`) builds its probability cut-offs in that order.
- **Evidence:** the same seed built four times gave four different tree maps. With `spawn` overridden to sort its keys, the tree maps
  agreed, but the positions still differed (other `pairs()` loops in `base_simulation.lua`).
- **Fix:**
  - **The proper fix:** rebuild dmlab2d with LuaJIT's string-hash randomisation turned off. This may be needed on aarch64 anyway (D4).
  - **Not recommended:** overriding Lua functions one by one.
- **Effort:** M–L. **CHANGES RESULTS:** Fruit Market only.

## Inconsistencies

**I1 | medium | three readers of the convergence record: `final_runs.py:521-529`, `run_manifest.py:70-83`, `convergence.py`**
- **What:** they label the same state differently: "capped" in one, "stopped at max episodes" in another. Two take
  `glob(...)[0]` unsorted.
- **Fix:** one `convergence.outcome(run_folder)` used by all three.
- **Effort:** S. **EXACT** (unless the labels change).

**I2 | medium | `src/experiments.py:236` vs 221-225**
- **What:** with `until_converged`, the test gate checks only "complete", while `done()` also requires the learning to have converged.
  So a complete but unconverged training run can be tested.
- **Fix:** reuse `done(run)` for the gate.
- **Effort:** S. **EXACT.**

**I3 | medium | `run.py:264-266`, `records.py:19` vs `resolve.build`**
- **What:** the prompt flow puts Fruit Market's steps, players and sanction mode in `ScenarioConfig.fields`. `resolve.build` puts them
  in `episodes.days` and `society.num_agents`. So one kind of run has two shapes in run.json.
- **Fix:** build both through the registry's field paths.
- **Effort:** S. **EXACT.**

**I4 | low | `src/fruit_market/sweep/plugin.py:85-87, 104` with `summary.py:45-46`**
- **What:** Fruit Market's `measures()` returns `trades` as a sum over episodes. That overwrites the per-episode mean `trades` in
  `sweep_results.csv`. Ranking is unaffected.
- **Fix:** rename the measure (`total_trades`).
- **Effort:** S. **CHANGES RESULTS:** `sweep_results.csv` only.

**I5 | low | `src/data_handling/run_manifest.py:22, 44, 122-123`**
- **What:** it redefines `RUN_FILE` and `read_json`, and reads status.json raw, so a crashed run shows "running" rather than
  "incomplete". It resolves a recorded `--checkpoint` against the current directory.
- **Fix:** use `run_record`'s helpers, and resolve against the repository.
- **Effort:** S. **CHANGES RESULTS:** `manifest.csv`'s status column.

**I6 | low | `data_analysis.py:79-88` vs `harvest/data_handling/metrics.py:16-23`, `harvest/model.py:947-956`, `society_model.gini`**
- **What:** there are three Gini implementations. `DataAnalysis._calculate_gini` divides by `num_agents`, while `metrics.gini` (whose
  docstring says it matches) divides by `len(values)`. They agree whenever every agent has a row.
- **Fix:** use `society_model.gini` everywhere.
- **Effort:** S. **EXACT** while the counts agree.

**I7 | low | `src/harvest/model.py:852-888`, `scenarios/allotment_harvest.py:118-128`**
- **What:** harvest places a berry on any cell of its region, including one another berry or an agent already holds (Mesa's MultiGrid
  stacks them). Commons uses free cells.
  - So `_check_capacity` ("every allotment needs a cell for each of its agents and berries") checks a condition placement never needs.
  - And `NoEmptyCells` is raised only when the whole grid is full.
- **Fix:** document stacking as intended (and relax the check), or place on free cells.
- **Effort:** S (doc). **EXACT** for the doc; **CHANGES RESULTS** for the behaviour.

**I8 | low | `src/harvest/agent.py:396-427` vs `src/fruit_market/model.py:158`**
- **What:** Fruit Market's model owns its Bayesian feature specs. Harvest's agent hard-codes the observation's layout, repeating
  `HarvestModel.observe`. Its Bayesian thresholds also differ from its rule-based ones for the same features: health [1, 5, 10] versus
  0.6/2.0, and days [10, 50, 100] versus 10/30.
- **Fix:** move the specs to `HarvestModel.bayesian_feature_specs()`, and document the thresholds.
- **Effort:** S. **EXACT.**

**I9 | low | `src/fruit_market/agent.py:38` vs `harvest/agent.py:111`**
- **What:** harvest passes `positive_sanction_only` to the ethics module. Fruit Market doesn't, so that config field is silently
  ignored there.
- **Fix:** pass it, or refuse it in Fruit Market configs.
- **Effort:** S. **EXACT** for today's configs.

**I10 | low | docs vs code**
- **`scenarios/base.py:53`:** the message says `--agent-types`, but the flag is `--agent-type`.
- **`resolve.py:201, 321` and run_interface.md:** they point to `python run.py describe` and `validate`, which don't exist.
- **`run.py:455`:** `--days`' help says "(training)", but it also answers a test's prompt.
- **docs/learning_sweep.md §6.2:** it says A2's configurations go into the manifest; they go to `A2/configurations.json`.
- **docs/fruit_market_sweep.md:173 (now docs/learning_sweep.md §C.3.2):** describes a "never trading" flag that loses ties, which isn't implemented.
- **`docs/paused_runs.md:23` (since removed), `docs/learning_sweep.md:502`:** they use `caffeinate`, which is macOS only.
- **Fix:** correct each text.
- **Effort:** S. **EXACT.**

**I11 | low | `src/fruit_market/features.py:132, 140`; `run_scenario.py:35`**
- **What:** in `observation_mode="view"`, the two nearby counts (`compatible_offers_nearby`, `hungry_players_nearby`) still use the full
  trade radius, including cells behind the player. The design doc limits only features 13–21 to the view, but the flag's help says
  "only what is in view".
- **Fix:** correct the help text, or filter by view.
- **Effort:** S. **EXACT** for the text; **CHANGES RESULTS** for filtering (view mode only).

**I12 | low | `src/sweep/environments/base.py:95-100`**
- **What:** `random_policy_reward` reads the live plug-in data file, not the sweep's frozen copy. With `--allow-changed`, early
  stopping uses the changed value.
- **Fix:** read the frozen copy when there is one.
- **Effort:** S. **EXACT.**

## Reuse

**R1 | medium | `src/experiments.py` vs `src/final_runs.py`**
- **What:** these are written twice:
  - `AGENT_TYPES`, `_yes`, `REPO`, `ENVIRONMENT` and the `<environment>_` name check;
  - the condition flags (`_condition_flags` and `_scenario_flags`);
  - the assembly of test commands;
  - the launcher with its exit-code-to-status mapping;
  - the runner-log path;
  - the in-pool loop with its skip rules.
- **Why it matters:** B4, B12 and I2 are the generic runner lacking what final_runs has.
- **Fix:** shared flags, `launch_and_status` and `skip_reason` helpers (in `process_pool` or a small shared module).
- **Effort:** M. **EXACT:** the commands come out identical, and the reference hashes check it.

**R2 | medium | `run.py`, `src/run_interface/*`**
- **What:** the same constants are defined in several places:
  - the default seeds;
  - the test episodes (1,000, and Fruit Market's 100), each in 3–4 places;
  - Fruit Market's steps and players;
  - the convergence cap (10,000), in 4 places;
  - the season length (25), in 4 places;
  - the agent types.
- **What else is repeated:**
  - `agent_types_to_run` exists twice (`run.py:145`, `execute.py:111`);
  - checkpoint resolution three times;
  - the Fruit Market settings↔fields mapping four times;
  - the run's condition and seed label are worked out in both execute and naming. That split is the cause of B21.
- **Fix:** one home for each, imported everywhere else.
- **Effort:** M. **EXACT.**

**R3 | low | write-then-rename, four times**
- **Where:** `dqn_decision_module.py:16-20, 129-133`, `society_model.py:71-73, 152-165`, `commons_harvest.py:196-198`.
- **What:** each uses its own temporary suffix.
- **Fix:** one `write_atomically(path, write, suffix)`.
- **Effort:** S. **EXACT** (only temporary names change).

**R4 | low | `src/harvest/run_scenarios.py:106-133`**
- **What:** `Capabilities.build_model` and `Allotment.build_model` repeat the base class's 20-argument call.
- **Fix:** a base helper that takes the extra arguments.
- **Effort:** S. **EXACT.**

**R5 | low | `src/fruit_market/state.py:43-47` vs `well_being.py:20-21`**
- **What:** the hungry-steps formula is written twice.
- **Fix:** have one call the other.
- **Effort:** S. **EXACT.**

**R6 | low | `src/fruit_market/run_scenario.py:11-13`**
- **What:** the mode tuples are copied on purpose, so describing a scenario doesn't load Melting Pot. Nothing checks that the copies
  agree. `society_fields(None)[:2]` also picks fields by position.
- **Fix:** a test that the tuples are equal; pick the fields by name.
- **Effort:** S. **EXACT.**

**R7 | low | `src/data_handling/data_analysis.py:118-124`**
- **What:** a per-group `tail(1)` loop does what `metrics.py:29` does vectorised.
- **Fix:** use the vectorised form, then sort to keep the current order.
- **Effort:** S. **EXACT.**

## Speed

The performance review's exact fixes F1–F5 and F7 are made (that review, `docs/performance_review.md`, has since been removed). Still
open from it:
- **F8 (replay buffer):** the replay buffer is Python lists with `pop(0)`. That is about 5% of late training now that F2 and F3 are made.
  A ring buffer would be exact, but it needs care because tests and `replay_buffer.npz` read the lists.
- **F9 (Fruit Market substrate):** the substrate is rebuilt every episode, about 2 s each time. Reusing it depends on how dmlab2d
  seeds, which is now known to be broken (B31). Leave it until B31 is settled.
- **F6 (saves):** needs no code change. The final experiment already uses `checkpoint_every: 10`.

New findings, all EXACT:

| Id | Where | What | Saving | Effort |
|---|---|---|---|---|
| S1 | `src/fruit_market/model.py:181, 202` | Each agent's observation is computed twice per step (`settle` after step t, `choose` at t+1, the same state). Each `observe` also rebuilds every player's record and well-being, so a step is O(N²) in Python (2×16×16 well-being calls with 16 players). Fix: compute well-being once per state, and keep the post-step observation for the next `choose`. | Probably the largest Python cost in a Fruit Market step (not measured) | S |
| S2 | `fruit_market/model.py:138-143, 181` | `norm_antecedent_values` (a nearest-tree search and an O(N) scan) runs for every agent every step, but is used only with rule-based norms tracking on. | Moderate | S |
| S3 | `fruit_market/labels.py:44`, `model.py:201, 340`, `features.py:128` | `own_targets` is computed three times per agent per step, each scanning the tree map. Fix: cache it per state. | Moderate | S |
| S4 | `src/harvest/scenarios/commons_harvest.py:108-114, 138-143` | `sorted(self.grid.empties)` runs once per berry placed or regrown. Fix: sort once per batch. | Commons only, grows with the grid | S |
| S5 | `src/agent/modules/dqn_decision_module.py:165-170` | In testing, the unused target network is still loaded from disk for every agent (with an optimiser). | Start-up only | S |
| S6 | `src/harvest/model.py:820-827`, `agent.py:265-286` | `agent_by_id` scans the whole schedule on every throw and rule-based norm label. Fix: `_agents_by_id[id]`. | Under 0.5% (performance review) | S |
| S7 | `src/harvest/moving_module.py:137-166` | A* uses `queue.PriorityQueue`, which takes a lock on every operation. `heapq` pops in the same order. | Under 0.2% | S |
| S8 | `src/sweep/engine/summary.py:29-37`, `runs.py:95`; `fruit_market/sweep/plugin.py:79-105` | Each row in `collect` builds its training config three times and reads status and the convergence record twice. Fruit Market's validation report is read twice per row. Early stopping rebuilds the config on every poll. | Sweep summaries only | S |
| S9 | `src/final_runs.py:511-518` | `_last_row` reads a whole episode report to get its last line, for every run on every `--status`. | `--status` speed | S |

The changes-results options in the performance review (numpy forward pass, GPU, learning less often) are unchanged.

## Dependencies

**D1 | medium | `environment.yml`: missing direct dependencies**
- **What:** `yaml` is imported in 8 modules but arrives only through other packages; add `pyyaml=6.0.3`. `h5py` is imported by
  `final_runs.py:619` and pinned only in `constraints-prenv.txt`.
- **Melting Pot:** it is rightly left out, because it needs `pip install --no-deps dm-meltingpot==2.4.1`. Without `--no-deps` it would
  pull in `pygame-ce` (which overwrites `pygame`) and an unpinned TensorFlow, so the install note should say so.
- **Effort:** S. **EXACT.**

**D2 | info | `requirements-fruit-market.txt`**
- **What:** deptry calls all 10 entries unused. They are needed: Melting Pot imports them (chex → jax → jaxlib and toolz for
  `@chex.dataclass`; dm_env, dmlab2d, immutabledict, ml_collections, reactivex, dm-tree). `networkx` and `protobuf` in
  environment.yml are pins of Mesa's and TensorFlow's dependencies. pytest and pytest-xdist are development only.
- **Effort:** none.

**D3 | medium | conda and pip disagree on numpy**
- **What:** conda installed numpy 2.4.6 for pandas, scipy and matplotlib, then pip replaced it with 1.26.4, because TensorFlow 2.16 needs
  numpy below 2. It works, but conda sees the environment as inconsistent, and a fresh solve (or another platform) may get another
  numpy.
- **Unpinned packages:** tensorboard, optree, Mesa's web packages and wandb's dependencies are pinned nowhere.
- **Fix:**
  - put `numpy=1.26.4` in the conda section (pandas 3.0.5 and scipy 1.17.1 accept it);
  - keep a lock file for each platform (`conda list --explicit` and `pip freeze`).
- **Effort:** S. **CHANGES RESULTS: verify**, since rebuilt scipy or pandas could change floating point.

**D4 | high (for Isambard 3) | aarch64 Linux (NVIDIA Grace), Python 3.11**
- **Wheels:** every pinned package has a linux-aarch64 wheel (or is pure Python) for its pinned version: tensorflow 2.16.2
  (`tensorflow`, not `tensorflow-cpu`), keras, numpy 1.26.4, h5py, pandas, scipy, matplotlib, statsmodels, wandb, mesa, pygame, jax,
  jaxlib and dm-tree.
- **The exception is dmlab2d 1.0.2:**
  - its only aarch64 wheels are manylinux_2_35 and later, which need glibc 2.35;
  - Isambard 3's OS (believed SLES 15, glibc 2.31) would refuse it, so **verify with `ldd --version` on a login node**;
  - if it is refused, the options are a container on Ubuntu 22.04 or later, or building dmlab2d from source;
  - building from source is also the route to fixing B31.
- **Conda:** environment.yml's header says it was verified for linux-64, osx-64, osx-arm64 and win-64, not linux-aarch64. Use
  conda-forge (miniforge), which builds for linux-aarch64. Note that the `defaults` channel may need a licence for universities.
- **Results:** TensorFlow on aarch64 uses different kernels (oneDNN/ACL), so checkpoints and hashes from macOS won't match Grace byte for
  byte. Keep reference hashes for each platform, and run `benchmarks/check_tf_identity.py` there.
- **Effort:** M. **CHANGES RESULTS** across platforms, which is unavoidable.

**D5 | low | `src/run_record.py:66-69`**
- **What:** on aarch64 Linux, `/proc/cpuinfo` has no "model name" line, so the run record's `cpu` is None on Grace.
- **Fix:** fall back to `lscpu`'s "Model name".
- **Effort:** S. **EXACT** (metadata).

**D6 | low | pip-audit's 82 vulnerabilities in 9 packages**
- **Not exposed here:** tornado and filelock (Mesa's browser visualisation, never started); werkzeug (TensorBoard's server); gitpython
  (wandb reading this repository); brotlicffi; setuptools (install time). None is in the training loop.
- **Cheap to update anyway:** certifi, and protobuf 4.25.3 → 4.25.8 (inside TensorFlow 2.16's `<5`).
- **Later:** pillow 12 → 13 is a major version, so test plotting first.
- **Effort:** S. **EXACT** (verify with the reference outputs).

## Unclear code

All EXACT unless marked.

| Id | Where | What | Fix |
|---|---|---|---|
| U1 | `src/agent/modules/norms_module.py:24-26, 106-110` | `norm_decay_rate` multiplies fitness by `0.3 × age`, so older norms gain fitness rather than decaying | Rename it (e.g. `age_weight`) and fix the docstring. Changing the formula would change results |
| U2 | `bayesian_norms_module.py:48, 76` | `epsilon` is documented as the agent's exploration probability, but it is a fixed 0.1 that nobody passes | Rename it and document it as a modelling assumption |
| U3 | `ethics_module.py:122, 133` | The comment says "more or same → negative reward", but "same" returns 0; `current_number_of_current_mins` is unused | Fix the comment; use `_` |
| U4 | `src/harvest/moving_module.py:77-83` | `get_distance_to_berry` is 0 both with no path and when the agent stands on its berry, and is the length of the last path chosen | Document it in `observe` |
| U5 | `src/agent/dqn/dqn.py:99-122, 148-184` | Two training branches (eager masked, compiled unmasked) are used only by tests; `self.actions.index(self.actions[i])` is `i` | Document them as test-only, or drop them; simplify |
| U6 | `src/harvest/agent.py:51, 204-214, 267`; `model.py:8, 223` | Unused arguments of `_generate_actions`; `OUTCOMES` used only in a docstring; `from tensorflow import keras` unused (it loads TensorFlow on import); two `agent_type == "berry"` tests that can never be true | Remove them |
| U7 | `src/society_model.py:321-331` | `_mean_over_agents` returns int `0` or a float, so reports show `0` and `0.0`-style values | Document it (removing it changes results byte-wise) |
| U8 | `dqn_decision_module.py:162-166` | The target network starts from its own weights, not a copy of the Q network's, until the first sync (standard DQN copies) | Flag only: copying changes results |
| U9 | dataclasses in `src/run_interface/config.py`, `records.py`, sweep plug-ins | Fields annotated `int`/`str`/`CheckpointRef` default to `None` (most of mypy's 154 errors) | Annotate them `Optional[...]` |
| U10 | various | Confirmed dead: `checkpoints.training_checkpoint_path`, `execute(…, ask_days=)`, `config.MODES`, `resolve.SOURCES`, `run.py:601 NUM_BERRIES`, `fields.py:8` import of `field`, `substrate.ORIENTATIONS`, `fruit_market/agent.FRUIT_MARKET_SANCTION`, `selection.scores(lower_is_better=)`. Used only by tests: `RunConfig.from_dict`/`with_parts`, `naming.file_string`, `records.from_record` | Remove the dead ones |
| U11 | `execute.py:221-229`, `run.py:488-490`, `config.py:88` | Branches for the old `data/results` layout can no longer run, since every run uses a run folder; the comments still describe that layout | Remove them and update the comments |
| U12 | `src/sweep/environments/base.py:118-135` | `smoke()` patches `degenerate` on the instance, and doesn't turn off early stopping, although its docstring says the smoke run ranks every configuration (unconfirmed whether early stopping cuts the 30-episode runs) | A flag attribute; turn off `failure_of`, or correct the docstring |
| U13 | `data_analysis.py:38, 51, 71`; `harvest/data_handling/data_analysis.py:19`; `final_runs.py:851-888` | `savefig(str(filename).split()[0])` cuts a path at its first space; `proccess_and_display_data` is misspelt; `write_readme` uses `file` for both a path and a handle | Fix each |
| U14 | `src/fruit_market/scripted.py:103` | `run_policy` builds the model with `training=True` only to avoid agent reports, which builds 16 DQNs and saves checkpoints | A `write_agent_reports` flag |

## Summary

**Most important:**
1. **The analysis of the final experiment would be wrong or empty.**
   - B3: no training runs are found, and every test run is reported missing.
   - B2: the norms and learning curves come out empty.
   - B1: the seed and episode variances are swapped.
   - All three should be fixed before `harvest_final` is analysed. They change analysis outputs only; no training or reference output
     changes.
2. **Running a recorded run again with `--config` doesn't do what the docs promise.**
   - B7: a test whose days aren't 200 is refused.
   - B17: flags equal to their default are dropped.
   - B18 and B19: a test's training config isn't always checked against its checkpoint.
   - B20: the parts flags are ignored in the prompt flow.
   - All EXACT.
3. **The generic experiment runner lacks what final_runs has** (B4, B12, I2). Sharing one launcher (R1) fixes all three at once.
4. **Freezing has holes** (B13, B14): the checkpoint checksums are recorded but never read, and package versions aren't compared on a
   restart. Worth closing before the final experiment restarts.
5. **Seasons and continuation (B10, CHANGES RESULTS).** It doesn't affect the final experiment as planned, but it must be decided before
   the seasons tests run, since fixing it changes their outputs.
6. **Isambard 3:** the Python stack has aarch64 wheels except dmlab2d (glibc 2.35), so Fruit Market there needs a container or a source
   build. That build is also the way to make Fruit Market reproducible (B31).

**Counts:**
- 31 bugs (B1–B31): 6 high, 13 medium, 12 low.
- 12 inconsistencies, 7 reuse, 9 speed (plus F8 and F9 still open), 6 dependency, 14 unclear.
- Of the code findings, only B1–B3, B9, B10, I4, I5, I7, I11, U1, U7, U8 and D3 can change any output, and of those only B9, B10, U1,
  U7, U8 (and D3, and I7's and I11's behaviour fixes) would change a training or test output.

**Suggested order, if approved:**
1. The analysis bugs: B1, B2, B3, B8.
2. The run interface: B7, B17, B18, B19, B20, B21.
3. The runners and freezing: R1 with B4, B12 and I2; then B13, B14, B15, B16.
4. The sweep: B5, B6, B27, B28.
5. The remaining EXACT items.
6. The CHANGES RESULTS items, each only with approval and its reference update in a separate commit.

## Stage 3: fixes

Approved:
1. fix the analysis;
2. make test runs match their training's days and number of agents;
3. share one launcher;
4. fix the freezing gaps;
5. fix seasons;
6. make no changes to Melting Pot's engine (B31).

One finding per commit, each with a test that failed before it (the B1–B10 xfail tests were moved beside their modules' tests as their
bugs were fixed; B5, B6 and B9 were the last, and `tests/test_review_findings.py`, then empty, was removed).

| Finding | What changed | Tests | Results |
|---|---|---|---|
| B1 | `mixed_model.csv`'s variances taken by name | `test_multiseed_analysis.py`: `test_the_mixed_models_seed_variance_is_the_training_seeds` | analysis only |
| B2 | norms and training reports read from a run folder's `reports/` (`run_reports`) | `test_norms_and_learning_curves_are_read_from_a_run_folders_reports` | analysis only |
| B3 | runs found however deep; the final experiments' file planned with `final_runs.plan` (`expected_test_runs`) | `test_the_final_experiments_runs_are_found_and_planned_from_its_file` | analysis only |
| B8 | the merged norms file written afresh | `test_norm_processing.py`: `test_merged_norms_stay_one_json_document_when_written_again` | analysis only |
| B7 | a test's days (Fruit Market: steps, players …) accepted when they are its checkpoint's, refused when they differ | `test_run_resolution.py`: `test_a_recorded_test_run_resolves_again_and_refuses_days_other_than_its_checkpoints` | EXACT |
| B22 | a test's number of agents from its checkpoint: the one given, its only one, or the default's; a missing one or an open choice refused; folders sorted as numbers | `test_a_test_run_takes_its_number_of_agents_from_its_checkpoint`, `test_a_fruit_market_test_reads_its_players_numerically_or_as_given` | EXACT |
| R1 | `process_pool.Launcher` (a run's state from its status and exit code) and `process_pool.skip_reason`; `final_runs` uses them; `STOPPED_EXIT_CODE` defined once | `test_process_pool.py`: two new tests | EXACT |
| B4 | the generic runner launches with `process_pool.Launcher` (a stopped run is stopped, not failed) and skips a run running elsewhere | `test_experiments.py`: `test_a_run_that_stopped_is_stopped_and_one_running_elsewhere_is_skipped` | EXACT |
| B12 | the generic runner forwards SIGTERM/SIGUSR1 to its runs and starts no more | `test_the_runner_passes_stop_signals_on_and_starts_no_more_runs_once_asked_to_stop` | EXACT |
| I2 | with `until_converged`, a training run is tested only once converged (or capped) | `test_convergence.py`: `test_a_training_run_that_hasnt_converged_isnt_tested` | EXACT |
| B13 | testing refused if a checkpoint differs from the checksums `--verify` recorded | `test_final_runs.py`: `test_testing_refuses_checkpoints_changed_since_training_was_verified` | EXACT |
| B14 | frozen experiments and sweeps refuse other package versions, or other uncommitted code than frozen with `--allow-dirty` | `test_after_freezing_other_packages_or_other_uncommitted_code_refuse_to_run` | EXACT |
| B10 | the schedule put back in id order after an episode's berries are restored, and dormant berries reused lowest id first, so a continued seasons run matches an uninterrupted one | `test_seasons.py`: `test_a_seasons_episode_starts_the_same_whatever_came_before`; `test_multiseed_runs.py`: `test_a_stopped_seasons_run_continued_from_its_checkpoint_matches_an_uninterrupted_run` | **CHANGES RESULTS:** 254 outputs of the 13 seasons reference runs; no run without seasons changed. Hashes updated in a commit of their own |
| B5 | a sweep configuration counts only its scored seeds; one with a validated seed but no score is excluded ("not every seed scored") | `test_sweep_engine.py` | sweep selection only |
| B6 | a validation already running elsewhere isn't launched again | `test_sweep_pipeline.py` | none |
| B27 | the sweep's job-script route freezes or checks the sweep, writes every training config before any job, and `--summarise` records each step | `test_sweep_pipeline.py` | none |
| B28 | `--write-final` takes a carried configuration by A2's label (`A2:A1:c03`); an unknown step or configuration is an error | `test_sweep_pipeline.py` | none |
| B17 | a flag given with its default value still counts as given and wins over `--config` | `test_run_paths.py` | none |
| B18 | a test given the default training config is checked against its checkpoint's | `test_runs.py` | none |
| B19 | a Fruit Market test's training config (file or parts) is checked against its checkpoint's | `test_run_paths.py` | none |
| B20 | `--learning`, `--rewards`, `--sanction` or `--purpose` route to the described flow | `test_run_paths.py` | none |
| B21 | one `naming.config_name` (reads composed parts) and one `naming.on_complete`, shared by the run and its summary | `test_runs.py` | none |
| B23 | `--until-converged` refused for Fruit Market; `training_finished` finds `fm_model_episode_reports` | `test_run_resolution.py` | none |
| B24 | a Fruit Market run's folder carries a training config's name other than Fruit Market's own | `test_runs.py` | run folder names only |
| B25 | a relative training config path is the repository's everywhere (`tc.repo_path`) | `test_training_config.py` | none |
| B26 | a sanction given as text is a number when `float()` reads it, else a path (`tc.number_or_path`) | `test_training_config.py` | none |
| B15 | the preflight checks the continued run's exit code | `test_final_runs.py` | none |
| B16 | a run started just after a stop signal is passed it; a run whose wait fails is terminated | `test_process_pool.py` | none |
| B11 | no numeric variable gives no results; only statistical failures are caught; a failed post-hoc test gives no effect sizes (`None`) | `test_data_analysis_stats.py` (one test changed: `None`, not `0`) | analysis only |
| B29 | a scenario's extra agent report values written by column name | `test_bug_fixes.py` | none (commons already in order) |
| B30 | a network checkpoint written with `_write_atomically` | `test_dqn.py` | none |
| B9 | one loss gives that loss as the mean | `test_dqn.py` (moved from `test_review_findings.py`, now removed) | none in the reference outputs |
| D1 | `environment.yml` from conda-forge (every pin checked for linux-aarch64, Python 3.11), with `pyyaml` and `h5py`; `requirements-fruit-market.txt` pins Melting Pot and everything it needs beyond `environment.yml`, installed with `--no-deps`, so `constraints-prenv.txt` was removed | none (`pip install --dry-run --no-deps` satisfied in prenv) | none |
| I6 | one Gini coefficient, `src/inequality.py`, for every model and the analysis | `test_gini.py`: `test_the_one_gini_gives_the_known_values`, `test_every_gini_is_the_shared_one` | none |

**B31 not fixed, by decision.** No change to Melting Pot's engine or its Lua behaviour, including from PriENE's own level. Fruit Market
stays not reproducible with a fixed seed, so its results vary between runs of the same seed.

**B10, further than the report proposed.**
- Putting the schedule back in order was not enough on its own.
- A good season reuses dormant berries, and a continued run (a fresh model) has none, so it made new ones with other ids.
- Reusing the lowest id first makes the two agree: a fresh model's new berries take the same ids, counting up from the same point.

**New finding N1 (not fixed): an intermittent TensorFlow error.**
- One reference run (`allotment_seasons_mixed-separate_average`, training) failed once, at the B8 commit, with
  `Incompatible shapes: [0] vs. [128] [[{{node adam/truediv_3}}]]` in the compiled gradient step's Adam update
  (`src/agent/dqn/dqn.py:142`).
- The same run passed at every other commit, and a one-off TensorFlow error like it was seen once before, when saving the hashes.
- No log in `runs/` (including the final experiment's) has it.
- It appeared while several test and reference processes shared the machine.
- It came twice more in the full suite, in tests that continue a run from its checkpoint:
  - at the I2 commit, `test_continue_training.py::test_a_stopped_run_continues_from_the_episode_after_the_last_it_saved[allotment]`, with
    `[128] vs. [0]`;
  - at the B13 commit, `test_multiseed_runs.py::test_a_stopped_run_continued_from_its_checkpoint_matches_an_uninterrupted_run[colours]`, with
    `[7,128] vs. [0]`.
- Each time it was at the same line, with one of Adam's variables of shape `[0]`. Neither commit touches the agents.
- The two test files run on their own passed five times out of five (110 test runs), so far it shows only under the full parallel suite
  (3 times in about 14 full runs).
- A run that failed this way is continued from its last checkpoint (`final_runs`: with `--retry-failed`), so results are unaffected, but
  the cause isn't known.

**N1, investigated (7 Dec 2026).**
- **Seen again:** 3 more times in this stage's checks, all in the tests or reference outputs:
  - `continued_basic_homogeneous_split`'s continued training, twice (`[8,128]`, `[7,128] vs. [0]`);
  - `commons` heterogeneous training (`[128,5] vs. [0]`);
  - `test_modes.py::test_training_updates_the_networks_and_decays_epsilon`, a run training from scratch, in the gradients' sum:
    `AddN ... Input 0: [0] != input 1: [64]` (`dqn.py:141`).
  - Every rerun passed.
- **What it is:** a tensor of size 0 partway through the compiled training step, in different operations. The values are right and
  the error is intermittent, so it looks like a race inside TensorFlow's executor (TensorFlow 2.16.2 with Keras 3.15.1, CPU only;
  no Metal).
- **What it isn't:**
  - continuing from a checkpoint, as one failure trained from scratch;
  - Python's hash randomisation, as 80 fixed `PYTHONHASHSEED`s passed;
  - long training, saving or fresh graphs. None of these failed, all 12 processes at once on 8 cores with TensorFlow's default threads:
    - 48 runs of the failing reference step;
    - about 480,000 steps of the bare learning loop;
    - 1,800 episodes of the real harvest model;
    - 12,000 freshly built networks.
- **Where it shows:** only in processes given no thread count (the tests and reference outputs), each then using TensorFlow's
  default pools across every core, and only while the machine was oversubscribed. The real runners always pass `--num-threads 1`, and
  no log of the final experiment's 360 runs has it.
- **Mitigation (not a root-cause fix):**
  - The tests (`tests/conftest.py`) and the reference outputs (`tests/reference_outputs.py`) now run TensorFlow on one thread, as the
    real runs do, through `TF_NUM_INTEROP_THREADS` and `TF_NUM_INTRAOP_THREADS`.
  - Run commands, and so `run.json` and `settings.json`, are unchanged.
  - As N1 can't be made to happen on demand, the evidence it's gone is the checks passing from here: at its earlier rate (about 1 in
    7 full checks), about 20 clean checks in a row.
- **The root cause** may be fixed by a newer TensorFlow. Upgrading would change package versions, which frozen experiments refuse
  (B14), so not before `harvest_final`'s analysis.

**New finding N2 (fixed): `run.py train --dry-run` trained.** `--dry-run` was a sweep option only, so `train` and `test` ignored it and
ran, although docs/run_interface.md §2.8 describes it for them. Now it prints the summary and the resolved YAML, never prompts, and runs
and writes nothing (`tests/test_run_paths.py`: `test_a_dry_run_prints_the_summary_and_the_resolved_yaml_and_runs_nothing`).

**New finding N3 (fixed): a test of the paper's archived checkpoints was named `..._Nonedays`.** `200_days` and `50_days` have no
`settings.json`, so a described test run took no days from them. The checkpoint `--preset paper` gives wasn't read at all. Now an
archived checkpoint's days come from its name (`checkpoint_max_days`), and a preset's checkpoint is read when nothing is asked
(`tests/test_run_resolution.py`: `test_an_archived_checkpoints_days_come_from_its_name`).

**Checks after each commit** (an export of the commit: the full suite with `pytest -n 6`, then `tests/reference_outputs.py`):

| Commit | Suite | Reference outputs |
|---|---|---|
| B1, B2, B3, B7, B22, R1, B4, B12, B14 | all passed | all 1,314 hashes match |
| B8 | all passed | all match (one earlier run failed with N1) |
| I2, B13 | one test failed with N1 (above); the rest passed | all match |
| B10 | all passed | not compared (its changes are the next commit's hashes) |
| reference hashes after B10 | all passed (1,283 passed, B5, B6 and B9's 5 xfail) | all match; a second run gave identical hashes |
