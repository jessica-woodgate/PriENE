# run.py's interface: design

Approved on 3 Dec 2026, with the decisions of §9. Stage 2 implements it in the small steps of §8, each keeping every run's outputs
identical (the reference output hashes), existing names, checkpoints, sweep and experiment results, and the experiment and sweep
tooling working.

> **Status (7 Dec 2026).** Steps 1–7 of §8 are done, and of step 9, `--dry-run` for train and test; steps 8 and 10–14 aren't started,
> so run.py still has its own prompt flow (there is no `--legacy-prompts`). The README describes the interface as it is. Since this was written: the package is
> `src/run_interface/` (was `src/runs/`); every run through run.py works in a run folder of its own under
> `runs/<environment>/`, with its RunConfig in its `run.json` (`--config` takes a run's folder), and a run given no folder goes to
> `runs/<environment>/<environment>_adhoc/` (docs/data_layout.md); harvest's earlier sweep steps and the old sweep tool (in steps 12
> and 13) were removed. Paths and names below are as they were when this was written.

**Read for this:**
- `run.py` (929 lines): the CLI, prompts, `PROMPT_FLAGS`, the harvest and Fruit Market flows, run folders, graphs;
- `src/run_naming.py`, `src/checkpoints.py`, `src/run_record.py`, `src/output_paths.py`, `src/seeding.py`, `src/training_config.py`;
- `src/experiments.py`, `src/final_runs.py`;
- `src/sweep/` (the engine's `pipeline.py`, the old `spec.py` and `runner.py`, `harvest.py`);
- `tests/reference_outputs.py` (which drives run.py through its prompts), `tests/fruit_market/test_fruit_market_run.py`,
  `tests/harvest/test_multiseed_runs.py`.

---

## 0. Summary

| | Proposal |
|---|---|
| One definition of a run | `RunConfig`, a set of typed dataclasses (`src/run_interface/config.py`), built once in `main()` and passed down; run.py, the experiment runner and the sweep tooling all make and launch `RunConfig`s. |
| Conditions | A scenario registry (`src/run_interface/scenarios/`): each scenario declares its fields once (type, default, allowed values, help, prompt, the modes that use it, conditions, derived values) and how it builds its model and names its conditions. Harvest scenarios share a base; Fruit Market has its own. |
| Generated from the schema | flags, prompts, YAML keys, validation, the pre-run summary, run.json, `describe`. A new condition is one schema entry, plus its use in the model. |
| Giving conditions | flags > `--config run.yaml` > prompts > preset > defaults. `--preset paper` is today's `PAPER_DEFAULTS`. Interactive prompts only on a terminal, unless `--yes`; non-interactive mode never prompts and lists every problem at once. |
| Validation | One place, before anything runs: types and ranges, cross-field rules, mode rules, the checkpoint's recorded settings and training config, and seeds against one seed registry (`configs/seeds.yaml`) shared with the experiment runner and the sweeps. |
| Subcommands | `train`, `test`, `experiments`, `sweep`, `graphs`, `describe`, `validate`; `--dry-run` prints the summary and the resolved YAML. |
| Names | One naming module (`src/run_interface/naming.py`), from a `RunConfig`, proven to give today's names for every existing condition. |
| Transition | The old flags keep working. The old prompt sequence becomes `--legacy-prompts`, and is also used automatically when answers are piped into run.py without flags, with a deprecation note. Each is removed only with your approval. |
| Effort | About 14 commits, 6–8 days of work (§8). |
| **Decisions needed** | §9: the old prompt sequence and the reference harness; seeds used outside their purpose by direct runs; where an interactive session's YAML is saved; flags before the subcommand. |

---

## 1. Problems with run.py today

Line numbers are today's `run.py`.

1. **Flags answer prompts by matching their text.**
   - `PROMPT_FLAGS` (l. 567–580) maps the start of each prompt's wording to a flag.
   - `answer()` (l. 586–604) prints the flag's value as if it were typed.
   - An invalid flag value is detected when the *next* prompt starts with "Invalid" (l. 592), so rewording a prompt silently breaks its flag.
   - `REPEATED_FLAGS` and the module globals `_flags_used` and `_last_flag` patch the case of a prompt asked twice.
   - Whether a run is non-interactive depends on every prompt it happens to ask having a flag. A missing flag hangs a job script on `input()`.
2. **Each condition is defined in five to seven places.** Take allotment's number of allotments:
   - the prompt and its range (l. 815);
   - the `--groups` flag (l. 726) and the `PROMPT_FLAGS` entry;
   - `PAPER_DEFAULTS["num_allocations"]`;
   - the checkpoint name (`checkpoints.training_checkpoint_name`);
   - the run-folder condition (`run_naming.harvest_condition`);
   - the settings recorded beside the checkpoint (l. 858);
   - the run.json record (l. 846);
   - the experiment runner's flags (`experiments._condition_flags`), the final runs' (`final_runs._scenario_flags`) and the sweep plug-ins' (`train_flags`).

   They can drift apart, and the tests can't tell when they do.
3. **Two flows.** Harvest (l. 760–910) and Fruit Market (`run_fruit_market`, l. 386–461) each repeat the work around a run:
   - the checkpoint path and its settings record;
   - the continue prompt;
   - entering the run folder;
   - naming;
   - the run loop's set-up;
   - the training config from the checkpoint.

   Today's run-folder support for Fruit Market had to be added twice for this reason.
4. **Module-level state read inside functions.** Read there today:
   - `args`;
   - `MAX_EPISODES` (reassigned at l. 748);
   - `CHECKPOINT_EVERY` (l. 750);
   - `MAX_WIDTH`, `MAX_HEIGHT` and `NUM_BERRIES` (set at l. 813–825 inside the `if` for train/test, then used in the calls);
   - `_stop_requested`.

   The parser itself is built at import (l. 642–738), so run.py can't be imported to reuse anything without parsing the command line.
5. **Values derived silently.** None of these is shown anywhere before the run starts:
   - grid width (`num_agents * 4` for allotment, `* 2` otherwise), height (`num_agents * 2`) and berries (`num_agents * 3`);
   - the default allotment regrowth delays (`AllotmentHarvest.default_regrowth_delays`);
   - the commons' defaults (`get_commons_parameters_input` from the grid);
   - a test run's days and training config (from the checkpoint's settings.json);
   - Fruit Market's players and steps (from its checkpoint);
   - the `throw_between_allotments` record.
6. **Long positional parameter lists and if/elif dispatch on scenario names.**
   - `create_and_run_model` and `run_all` take 25 positional parameters each.
   - Each scenario's constructor is called in a different `elif` (l. 266–276) with different positional orders.
   - The same `if scenario == "allotment"` tests appear across run.py, run_naming, checkpoints and the experiment runner.
7. **The experiment runner and the sweeps build run.py command lines.**
   - `experiments.plan`, `final_runs.plan`, the sweep engine's `Run.train_command`, `harvest.py`'s planning and the old sweep runner each assemble flags by hand.
   - The old sweep runner and `tests/reference_outputs.py` instead pipe *typed answers* in prompt order.
   - A new condition has to be added to each of them, and in the right prompt order.
8. **Small things.**
   - `import os` twice (l. 1 and 25); imports of names used once.
   - `RemovedOption` flags mixed into the parser.
   - The "argparse only accepts test, train or graphs" comment is out of date.
   - `get_bool` returns `None` for anything but y/n.
   - Errors are raised as `SystemExit` strings from deep inside, so one wrong value stops the run before the next is checked.

---

## 2. Design

### 2.1 `RunConfig` (`src/run_interface/config.py`)

Frozen dataclasses, so a run is described completely, compared by value, and written to and read from YAML and run.json.

```python
@dataclass(frozen=True)
class RunConfig:
    mode: str                       # train | test
    scenario: ScenarioConfig        # the scenario's own fields (a registry class, §2.2), e.g. AllotmentConfig(groups=2, layout="split", seasons=...)
    society: SocietyConfig          # mix (homogeneous | heterogeneous), agent_types (one type, or "all"), num_agents
    seeds: SeedConfig               # training seed; test seed (test runs); purpose (§2.7)
    episodes: EpisodeConfig         # days (or steps), test episodes
    training: TrainingConfigRef     # the training config's parts and their paths and hashes (learning, rewards, sanction), or one file
    checkpoint: CheckpointRef|None  # test: what is tested (a run folder, a trained checkpoint's name, a folder, an archived run)
    outputs: OutputConfig           # write data, norms and norms module, render
    folder: FolderConfig            # output_root, experiment, run_folder (or None: today's data/ locations)
    training_options: TrainingOptions  # checkpoint_every, until_converged, convergence_max_episodes, continue_run
    threads: int | None
```

- **Every field has a default.** `RunConfig.to_dict()` and `RunConfig.from_dict()` give the YAML form.
- **Derived values are properties, computed and shown, never stored apart from the config:** grid width and height, berries, regrowth delays, the commons' defaults, and a test run's days and training config from its checkpoint (filled in by resolution, §2.4, and recorded).
- **run.json records `RunConfig.to_dict()`** plus today's keys, so earlier run records still read.

### 2.2 The scenario registry (`src/run_interface/scenarios/`)

Each scenario is one class registered by name. A field is declared once:

```python
Field("groups", int, default=2, minimum=1, maximum="num_agents", modes=("train", "test"),
      help="Allotments in the grid, each with its own berries", prompt="How many allotments do you want?",
      applies=lambda c: True, name_part=lambda c: f"{c.groups}allotments")
```

| Part | What it declares |
|---|---|
| `fields` | name, type, default, allowed values or range (bounds can refer to other fields), help, prompt, the modes that use it, when it applies (`applies`, e.g. `layout` only for heterogeneous allotment), and its part of each name |
| `derived(config)` | grid size, berries, regrowth delays, the commons' defaults |
| `rules(config)` | cross-field checks, e.g. separate allotments need an even number of allotments, a mixed society an even number of agents, the commons' carrying capacity must fit the grid |
| `build_model(config, mode, checkpoint_path, file_string)` | the model, from named arguments; no positional lists |
| naming | the checkpoint name part, the output-file part and the run-folder condition part, keeping today's exact forms (§2.9) |

- **`HarvestScenario`** is the common base: seasons, season length, days, agents, mix, the allotment regrowth delays. `basic`, `colours`, `capabilities`, `allotment` and `commons` add only their own fields.
- **`FruitMarketScenario`** has its own fields: steps, players, grappling, well-being, sanction mode and observation.
- **clean_up** will be one more class.

### 2.3 Everything generated from the schema

- **flags:** `--groups`, with type, choices and help;
- **prompts:** in field order, only for fields that apply given earlier answers;
- **YAML keys:** `scenario: {name: allotment, groups: 2, layout: split}`;
- **validation:** type, range, choices, `applies`, rules;
- **the pre-run summary and run.json;**
- **`describe` output;**
- **name parts.**

Adding a condition is one `Field` (and its use in the model). A test parametrised over every field of every scenario checks that its flag, YAML key and prompt give the same `RunConfig` value (§7).

### 2.4 Resolution: four ways to give conditions, one result

`resolve(argv, stdin_is_terminal) -> RunConfig`:

1. **Precedence:** flags > `--config run.yaml` > interactive answers > `--preset` > defaults, field by field.
2. **The default preset** is `--preset paper` (today's `PAPER_DEFAULTS`). It is the default only interactively, as today's enter-for-default; in non-interactive mode every field without a default must be given.
3. **Filled from the checkpoint:** for a test run, the checkpoint's recorded settings fill the days, Fruit Market's players and steps, and the training config, unless given. A given value that differs from the checkpoint's is refused (§2.6).
4. **Training config:** the composed parts or one file (`src/training_config.py`), with each part's path and SHA-256 recorded.

### 2.5 Interactive and non-interactive

- **Interactive** (a terminal, and not `--yes`):
  - asks only for missing fields that apply, showing the default and the allowed values;
  - checks each answer at once, asking again with the reason;
  - then shows the summary (§2.8) and asks "Run this? [Y/n]";
  - saves the resolved config as YAML and prints the equivalent command, e.g. `python run.py train --config runs/configs/<…>.yaml` and the flags-only form.
- **Non-interactive** (`--yes`, or stdin not a terminal, as in SSH batch commands and Slurm jobs):
  - never prompts;
  - every missing or invalid field is collected, and the run stops with **one** error listing them all (exit code 2);
  - a test run of a stopped training run's checkpoint, or a training run whose checkpoint already exists outside a run folder (today's "continue?" prompt), needs `--continue y|n`, and the error says so.

### 2.6 Validation, in one place (`src/run_interface/validate.py`)

Run before anything starts, by `run`, `--dry-run` and `validate` alike, and returning **every** problem.

**Fields:** type, range and choices; a field given that doesn't apply (e.g. `--layout` for basic, or a Fruit Market field in harvest) is an error, not ignored.

**Cross-field rules,** each the scenario's:
- separate allotments need an even number of allotments;
- a mixed society needs an even number of agents (and baseline isn't run alone);
- allotments and capabilities: 1 ≤ groups ≤ agents;
- the commons' carrying capacity fits the grid, and its initial stock ≤ its capacity;
- the season length is ≤ the days.

**Mode rules:**
- `--until-converged` needs data written, and training mode;
- the test-only fields (norms, render, test episodes, checkpoint) are refused in training;
- the training-only fields (checkpoint frequency, convergence) are refused in testing.

**Test runs against the checkpoint:**
- the checkpoint exists and has settings for this number of agents (or players);
- the scenario-independent trained settings (days, mix, agent types present) match;
- the training config given equals the one recorded, as today (l. 845).

**Seeds,** against `configs/seeds.yaml`: one file holding every reserved set and its purpose:

```yaml
training:
  final: [1, 2, 3, 4, 5]
  reward_trials: [101, 102, 103]
  sweeps: [201, 202, 203]
test:
  reference: [1000]          # reference outputs, and run.py's default (the reward trials' too)
  reward_trials: [1000]
  reward_ablation_validation: [2000]
  sweep_validation: [3000]
  final: [4000]
  calibration: [5000]        # the sanction calibration's rollouts (docs/sanction_calibration_plan.md)
shares:
  calibration: [final]       # calibration runs may use the final runs' training seeds too
```

- **Each run has a purpose:** `final` (the final runs), `reward_trials`, `sweep`, `reference`, `calibration`, or `adhoc`, the default for a direct run.
- **Shared seeds:** a purpose listed under `shares` may use the training seeds of the purposes it names without a problem (the calibration reuses the final runs, so it has no training seeds of its own).
- **A seed reserved for another purpose is a problem:** an error for the experiment runner and the sweeps, a warning for `adhoc` runs (§9.2).
- **One source:** `final_runs.SEEDS` and `TUNING_SEEDS`, the sweep engine's `RESERVED_*`, `harvest.py`'s reserved sets and `experiments.DEFAULTS["test_seed"]` all read this file, so each purpose's seeds are defined once.

### 2.7 Seeds' purposes

`SeedConfig(training=…, test=…, purpose=…)`.
- **Setting the purpose:** the experiment runner sets `final` (or the experiment file's `purpose:`), the sweeps `sweep`, and the reference harness `reference`.
- **Shown in the summary:** each seed with its purpose, e.g. "test seed 4000 (final testing)".

### 2.8 The pre-run summary and `--dry-run`

The summary is printed before every run (and only that, with `--dry-run`). It lists:
- every condition, with its source (flag, file, prompt, preset, default or checkpoint);
- the derived values;
- the seeds and their purposes;
- the training config's parts, paths and hashes;
- the checkpoint path, the run folder, the commit (and whether the code is uncommitted);
- what the run will do: **start**, **continue from episode N** (from the checkpoint's progress), **do nothing** (complete), or **restart** (an incomplete test, earlier outputs moved to `incomplete_<time>/`).

`--dry-run` then prints the resolved YAML. The run folder's actions are today's (`enter_run_folder`), decided from its status without starting anything.

### 2.9 Names (`src/run_interface/naming.py`)

One module, from a `RunConfig`:
- the output-file string (`scenario_file_string` + mode prefix + agent type; Fruit Market's `fruit_market_file_string`);
- the training checkpoint's name (`training_checkpoint_name`, `fruit_market_checkpoint_name`);
- the run-folder condition (`harvest_condition`) and the run folder;
- an experiment's run ids.

Each scenario's name parts come from its schema (§2.2). The functions keep today's exact forms, including the historical ones:
- allotment's `_throwbetween`;
- `seasons{length}` in checkpoint names against `_seasons` plus `len{length}` in folder conditions;
- `regrow0-2` in checkpoints and outputs, not in folders;
- `K48_r0.25_R024` for the commons.

**Tests prove the names are unchanged** for every existing condition, from:
- every checkpoint folder under `data/`;
- every run folder of `runs/reward_trials/`, `runs/final_harvest/` and `runs/sweeps/harvest/`;
- the sweep engine's smoke runs;
- every reference-output run's names (`tests/reference_data/hashes.json` lists their files).

The old functions stay, calling the new module, until nothing imports them.

### 2.10 One run loop, no module state

`main(argv)` parses, resolves and validates, prints the summary, and calls `execute(config)`. `execute`:
1. enters the run folder;
2. prepares or continues the checkpoint;
3. builds the model through the registry;
4. runs `run_simulation(model, config)`, then the stop signal and convergence handling, for every scenario, Fruit Market included.

`MAX_EPISODES`, `CHECKPOINT_EVERY`, `MAX_WIDTH`, `MAX_HEIGHT`, `NUM_BERRIES`, `args` and the prompt globals go. The stop flag becomes a small object passed to the loop. run.py becomes a thin entry point, about 60 lines.

### 2.11 Subcommands (argparse subparsers)

| Subcommand | What it does |
|---|---|
| `python run.py train [fields] [--config F] [--preset P] [--yes] [--dry-run]` | train a run |
| `python run.py test [fields] --checkpoint C [...]` | test a run |
| `python run.py experiments <file> [--freeze \| --preflight \| --status \| --verify \| --job-scripts \| --list ...]` | the experiment runner and final runs, as today |
| `python run.py sweep (--harvest \| --fruit-market) [...]` | the sweeps, as today |
| `python run.py graphs [--run R] [--scenario S] ...` | graphs (their own small schema) |
| `python run.py describe [scenario]` | scenarios, fields, defaults, allowed values, help and modes |
| `python run.py validate <run.yaml \| experiment file \| sweep file>` | check without running; every problem listed |

### 2.12 Experiments and sweeps as a base config plus what varies

**An experiment file** is a base `RunConfig` (YAML) plus what varies:

```yaml
kind: final_training
name: final_harvest
base: {mode: train, scenario: {name: basic, seasons: n}, episodes: {days: 200}, society: {num_agents: 4, mix: homogeneous},
       training: {learning: configs/training/harvest_learning.yaml, rewards: configs/training/rewards/suggested_s1_penalty10.yaml,
                  sanction: configs/training/sanctions/harvest.yaml},
       training_options: {until_converged: true, convergence_max_episodes: 10000, checkpoint_every: 10}, threads: 1}
vary: {society.agent_types: [baseline, utilitarian, ...], seeds.training: [1, 2, 3, 4, 5]}
tests:
  base: {mode: test, seeds: {test: 4000}, episodes: {test_episodes: 1000}, outputs: {norms: rule_based}}
  vary: {scenario: [{name: colours, seasons: n}, {name: allotment, seasons: y, season_length: 25, groups: 2}, ...]}
```

- **How it runs:** the experiment runner expands it into `RunConfig`s and launches each in a process of its own: `python run.py train --config <the run's resolved YAML> --yes`, with one seed per process for TensorFlow's process-wide determinism.
- **Where each run's YAML lives:** written once into its run folder, beside run.json.
- **`--list`** prints, for each run, the equivalent flags-only command, for job scripts.
- **The sweep engine** expands configurations × seeds into `RunConfig`s the same way. Its plug-ins give a base `RunConfig` instead of `train_flags`/`validate_flags`.
- **Old formats keep working:** today's experiment files (the `train:`/`tests:` lists) and sweep files are read by a converter to the new form. A frozen experiment (`final_harvest`) keeps its manifest's commands as they are.

---

## 3. Example sessions

### 3.1 An interactive training run

```
$ python run.py train
Scenario [basic] (basic, colours, capabilities, allotment, commons, fruit_market): allotment
Seasons [n] (y, n): y
Days in each season [25] (1 to days): 25
Days in each episode [200]: 200
Society mix [homogeneous] (homogeneous, heterogeneous): heterogeneous
How should the two agent types share the allotments [split] (split, separate): separate
Agent type [all] (utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto, all; baseline only alongside): maximin
Agents [4] (2, 4, 6, 20, 50, 100): 6
Allotments [2] (1 to 6): 3
  ✗ separate allotments need an even number of allotments (3): give 2, 4 or 6
Allotments [2] (1 to 6): 2
Training seed [42]: 7
Training config [configs/training/harvest.yaml]:
Write data [y] (y, n):

Run (train)
  scenario        allotment, seasons of 25 days, 2 allotments (layout separate)          prompt
  society         heterogeneous: maximin with baseline, 6 agents                            prompt
  episodes        200 days; until exploration reaches its floor (episode 4,606)            default
  derived         grid 24 x 12, 18 berries, regrowth delays 0-2                             derived
  seeds           training 7 (ad hoc)
  training config configs/training/harvest.yaml (sha256 3f1c…)
  checkpoint      data/model_variables/trained/allotment_seasons25_2allotments_regrow0-2_throwbetween_mixed-separate_200days_seed7/6_agents/
  outputs         data/results/current_run/ (data written)
  code            commit b54c0caa
  will            start
Run this? [Y/n]
Saved: runs/configs/train_allotment_20261204-101500.yaml
Same run: python run.py train --config runs/configs/train_allotment_20261204-101500.yaml
     or: python run.py train --scenario allotment --seasons y --season-length 25 --days 200 --society-mix heterogeneous --layout separate --agent-type maximin --num-agents 6 --groups 2 --seed 7 --write-data y --yes
```

### 3.2 A flags-only test run at test seed 4000

```
$ python run.py test --checkpoint runs/final_harvest/train/maximin/seed_3 --scenario colours --seasons n --agent-type maximin \
    --test-seed 4000 --test-episodes 1000 --norms y --norms-module rule_based --render n --run-folder runs/x/test/colours/maximin/s3 --yes
Run (test)
  scenario        colours, no seasons                                                        flag
  society         homogeneous maximin, 4 agents                                              checkpoint
  episodes        1000 test episodes of 200 days                                             flag / checkpoint
  seeds           training 3 (final, from the checkpoint), test 4000 (final testing)
  training config the checkpoint's: runs/final_harvest/training_config.yaml (sha256 cb16…)
  checkpoint      runs/final_harvest/train/maximin/seed_3/checkpoint/4_agents/
  run folder      runs/x/test/colours/maximin/s3 (reports/)
  will            start
```

### 3.3 A YAML run

```
$ cat runs/configs/commons.yaml
mode: train
scenario: {name: commons, seasons: y, season_length: 25, carrying_capacity: 30, growth_rate: 0.5, initial_stock: 10}
society: {mix: homogeneous, agent_types: utilitarian, num_agents: 4}
episodes: {days: 200}
seeds: {training: 42}
$ python run.py train --config runs/configs/commons.yaml --yes
```

Flags override the file field by field: `--seed 43` trains the same with seed 43.

### 3.4 `--dry-run` for a run that would continue

```
$ python run.py train --config runs/reward_trials/…/seed_101/maximin/run.yaml --dry-run
Run (train) … (as §3.1)
  run folder      runs/reward_trials/train/basic_4agents_200days_suggested_s1/seed_101/maximin  status: stopped
  will            continue from episode 5,231 (checkpoint saved after episode 5,230; replay buffer and random streams restored)
mode: train
scenario: {name: basic, seasons: n}
… (the resolved YAML)
```

### 3.5 A validation error listing every problem

```
$ python run.py train --scenario allotment --society-mix heterogeneous --layout separate --groups 3 --num-agents 5 \
    --seed 201 --until-converged --write-data n --steps 100 --yes --purpose final
Error: 5 problems; nothing was run.
  --groups 3: separate allotments need an even number of allotments
  --num-agents 5: a mixed society needs an even number of agents
  --until-converged: needs data written (convergence is assessed from the episode report); drop --write-data n
  --steps: not a field of allotment (it is fruit_market's); see python run.py describe allotment
  --seed 201: reserved for the sweeps (configs/seeds.yaml), not for final runs; final runs use 1-5
```

### 3.6 `describe`

```
$ python run.py describe allotment
allotment: a grid split into allotments, each with its own berries; agents can throw berries to other allotments
  field            type   default       allowed                    modes        help
  seasons          y/n    n             y, n                       train, test  seasons, each randomly normal, good or bad
  season_length    int    25            1 to days                  train, test  days in each season (with seasons)
  days             int    200           >= 1                       train        days in each episode (tests: the checkpoint's)
  num_agents       int    4             2, 4, 6, 20, 50, 100       train, test  agents
  society_mix      str    homogeneous   homogeneous, heterogeneous train, test
  agent_types      str    all           the 8 types, all           train, test  (heterogeneous: not baseline)
  groups           int    2             1 to num_agents            train, test  allotments (separate layout: even)
  layout           str    split         split, separate            train, test  how a mixed society shares the allotments (heterogeneous only)
  derived: grid (num_agents x 4) x (num_agents x 2), berries num_agents x 3, regrowth delays: allotment 1 slower (0-2 for 2 allotments)
  names: checkpoint allotment[_seasons{L}]_{groups}allotments_regrow{delays}_throwbetween[_mixed[-separate]]_{days}days_seed{s}[_{config}]

$ python run.py describe fruit_market
fruit_market: Melting Pot's Fruit Market (needs requirements-fruit-market.txt)
  steps            int    1000          1 to 1000                  train        steps in each episode (tests: the checkpoint's)
  players          int    16            2, 4, 8, 16                train        players, half apple and half banana farmers
  grappling        y/n    y             y, n                       train        hold, shove and pull
  well_being       str    need          need, preference           train        the well-being the ethics principles use
  sanction_mode    str    attributed    attributed, joint          train        what the sanction reflects
  observation      str    global        global, view               train        spatial features observed
  test_episodes    int    100           >= 1                       test
  names: fruit_market[_{steps}steps][_{players}players][_grappling-off][_{well_being}][_{sanction_mode}][_view][_mixed]_{type}
```

---

## 4. What changes for the experiment runner and the sweep tooling

| Tool | Today | After |
|---|---|---|
| `src/experiments.py` | builds run.py flag lists (`_condition_flags`), names folders with `harvest_condition` | expands the file into `RunConfig`s; names folders from `naming`; launches `run.py train/test --config <run.yaml> --yes`; `--list` prints flags-only commands |
| `src/final_runs.py` | builds flag lists with `{python}` and the other placeholders | the same from `RunConfig`s; a frozen manifest (`final_harvest`) keeps its commands as frozen, and its runs keep working because the old flags still do |
| `src/sweep/engine/` | plug-ins give `train_flags`/`validate_flags` | plug-ins give a base `RunConfig`; `Run.train_command` is its YAML plus `--yes` |
| `src/harvest/sweep/steps.py` (S, B) | through the experiment runner | unchanged on top of it |
| `src/sweep/spec.py`, `runner.py` (the old tool) | pipe typed answers (`scenario_answers`) | removed with Fruit Market's pilots (4 Dec 2026) |
| `src/sweep/environments/*` | their own settings and flags | their settings as `RunConfig` fields, checked by the registry |
| seeds | `final_runs.SEEDS`/`TUNING_SEEDS`, `engine.spec.RESERVED_*`, `harvest.RESERVED_*`, `experiments.DEFAULTS` | all from `configs/seeds.yaml` |

**Order of work relative to them:** both keep working at every commit. Until step 5 of §8 they use the old flags, which stay. In step 5 they move to `RunConfig`s, one tool per commit, each with its tests and a check that `--list` gives the same runs as before.

---

## 5. The transition for old flags and prompts

- **Old flags:** they keep working as aliases with the same meaning. A flag whose name changes prints one deprecation line naming the new form. Today's flags already match field names almost everywhere (`--groups`, `--layout`, `--seasons`, `--days`), so few change: `--agent-type` becomes `--agent-types`, which accepts one type as today. `RemovedOption` flags keep their messages.
- **Old prompt sequence:** today's exact sequence and wording becomes `--legacy-prompts` (the old `PROMPT_FLAGS` code, moved to `src/run_interface/legacy.py`, untouched). It is also chosen automatically when answers are piped in without flags, with a deprecation note on stderr. Three things depend on it:
  - `tests/reference_outputs.py` (§9.1);
  - the old sweep runner (`scenario_answers`);
  - `tests/fruit_market/test_fruit_market_run.py`.
- **Removing them:** the legacy prompts, and any deprecated alias, are removed only with your approval, after the reference harness and the old sweep runner have moved to flags or YAML.

---

## 6. Robustness

- **Before anything runs:** resolution and validation finish before any folder is created, checkpoint touched or model built.
- **On an error:** one list of every problem, then exit code 2.
- **No partial state:** `RunConfig` is immutable, there is no hidden global state, and every derived value is computed from the config.
- **The run folder:** start, continue, do nothing and restart are today's (`enter_run_folder`), decided from the run folder's status. They are tested for train and test, harvest and Fruit Market.

---

## 7. Tests

**Schema and resolution:**
- for every field of every scenario (parametrised), its flag, YAML key and prompt give the same value;
- defaults and presets resolve as documented, and the precedence holds.

**Validation:**
- each rule, and each seed-registry check;
- an error lists every problem at once.

**Names and run folders:**
- identical to today's for every existing condition, collected from existing checkpoints, run folders, sweep and experiment results, and the reference-output runs.

**Run-folder behaviour:**
- start, continue, do nothing and restart;
- with `--output-root`, outputs are written only in the run folder.

**Training configs:**
- composed configs equal single files;
- a test refuses a mismatched training config.

**Interactive and non-interactive:**
- non-interactive mode never prompts (stdin closed: no `input()` call);
- a simulated interactive session gives the same `RunConfig` and YAML as the equivalent command.

**A new scenario needs only its schema:** a dummy scenario with one new field gets its flag, prompt, YAML key, validation and name part with no other change.

**The tooling:**
- experiment and sweep files expand to the expected `RunConfig`s;
- `--list` commands run the same runs;
- the experiment and sweep tests pass at every commit.

**Reference outputs:** unchanged after every commit, run through both the legacy prompts and the new interface once the harness moves (§9.1).

---

## 8. Implementation order (each item one or more small commits)

| # | Commit | Effort |
|---|---|---|
| 1 | `src/run_interface/config.py`: `RunConfig` and its parts; `configs/seeds.yaml` and `src/run_interface/seeds.py`; the existing reserved sets read from it (behaviour unchanged) | 0.5 d |
| 2 | `src/run_interface/scenarios/`: the registry, `Field`, the harvest base and the five harvest scenarios, Fruit Market; derived values; `describe` (read-only) | 1 d |
| 3 | `src/run_interface/naming.py`, and tests reproducing today's names for every existing condition; the old naming functions call it | 0.75 d |
| 4 | Resolution (flags from the schema, YAML, presets, defaults, the checkpoint) and validation, including composed training configs and the seed registry; `validate` | 1 d |
| 5 | The prompt generator (interactive mode, the summary, confirmation, saved YAML, the equivalent command), with simulated sessions | 0.75 d |
| 6 | `execute(config)`: one run loop; run.py's harvest path on it (old prompt flow kept as `--legacy-prompts`); reference outputs both ways | 1 d |
| 7 | Fruit Market on the same path | 0.5 d |
| 8 | Subparsers; old flags as aliases with deprecation notes; module state removed; run.py a thin entry point | 0.5 d |
| 9 | `--dry-run`, the summary in every run | 0.25 d |
| 10 | The experiment runner on `RunConfig`s (`--list` unchanged in effect) | 0.5 d |
| 11 | The final runs on `RunConfig`s (frozen manifests untouched) | 0.25 d |
| 12 | The sweep engine's plug-ins on base `RunConfig`s; harvest S and B through the experiment runner | 0.5 d |
| 13 | The reference harness on YAML runs (§9.1); the old sweep runner on flags | 0.5 d |
| 14 | `docs/run_interface.md` final, with "how to add a condition"; lines of code and test counts before and after | 0.25 d |

About 8 days. After every commit: the full test suite, the reference outputs, and the experiment and sweep tests.

**Baselines for the report:**
- `run.py`: 929 lines;
- `src/run_naming.py` and `src/checkpoints.py`: 41 and 218 lines;
- tests at commit b54c0caa: 1,292 passed, 2 skipped, 2 xfailed.

---

## 9. Decisions needed

**Decided 3 Dec 2026 (approved):**
- **9.1:** the old prompt sequence stays as `--legacy-prompts` (and for piped answers) for now, and is removed later.
- **9.2:** a seed reserved for another purpose gives a warning in a direct run. The experiment runner and the sweeps still refuse it.
- **9.3:** interactive sessions save their YAML in `runs/configs/`. (Replaced on 4 Dec 2026: every run, interactive or not, records its
  RunConfig in its own run folder's `run.json`, which `--config` reads (the run's folder or its `run.json`), and a run given no folder goes to `runs/<environment>/<environment>_adhoc/`;
  docs/data_layout.md. The examples below show the earlier locations.)
- **9.4:** one way only. Run flags go after the subcommand (`python run.py train --seed 3`). A run flag before the subcommand is an
  error that says where it goes, not a deprecated alias. Where a form is wrong but harmless, it gets a warning instead.
- **9.5:** as proposed.

### 9.1 The reference harness and the old prompt sequence

`tests/reference_outputs.py` runs run.py by typing answers in today's prompt order. So the reference outputs check run.py's outputs, but also, implicitly, its prompt sequence.

- **Recommended:**
  - keep today's sequence, unchanged, as `--legacy-prompts` (§5);
  - leave the harness on it until step 13;
  - then move the harness to YAML runs, after checking that every run gives identical outputs both ways (the hashes must match through both);
  - remove `--legacy-prompts` later, with your approval.
- **Alternative:** move the harness in step 6 directly.

### 9.2 Seeds reserved for another purpose, in direct runs

- **For the experiment runner and the sweeps:** a reserved seed used for another purpose is an error.
- **For a direct `run.py train`/`test` (purpose `adhoc`):** I propose a warning in the summary rather than an error. You do sometimes train seed 1 by hand to check something, and the reference outputs use seed 42 with test seed 1000.
- **Or:** an error unless `--purpose` is given.

### 9.3 Where an interactive session's YAML is saved

- **Proposed:** `runs/configs/<mode>_<scenario>_<time>.yaml`. `runs/` is ignored by git.
- **For a run with a run folder:** the YAML also goes into the folder, beside run.json.
- **Alternative:** only when `--save-config` is given.

### 9.4 Flags before the subcommand

- **Today:** `python run.py --seed 3 train` works, because the flags belong to the top-level parser.
- **With subparsers:** the fields belong to `train` and `test`.
- **Proposed:** accept the shared run flags on the top-level parser too, with a deprecation note, so nothing that puts flags first breaks. As far as I can find, no job script or tool does.

### 9.5 Not in scope unless you say so

- **Graphs:** a small schema, kept as it is otherwise.
- **The paper's archived runs:** `200_days` and `50_days` stay valid `--checkpoint` values.
