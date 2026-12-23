# PriENE
This repository includes the codebase for the paper "Combining Normative Ethics Principles to Learn Prosocial Behaviour".


## Table of Contents
- [Introduction](#introduction)
- [Initialisation](#initialisation)
- [Usage](#usage)
- [Learning-parameter sweeps](#learning-parameter-sweeps)
- [Sanction calibration](#sanction-calibration)
- [Experiments and analysis](#experiments-and-analysis)
- [Testing](#testing)

## Introduction
PriENE is a framework for implementing multiple normative ethics principles in decision-making capacities of norm-learning agents. This codebase facilitates the creation of agents that aggregate multiple principles to evaluate the effects of their actions on the well-being of other agents. By operationalising principles, PriENE agents learn behaviours that promote prosocial norms which balance individual interests with collective well-being. Evaluations in simulated harvesting scenarios demonstrate that PriENE agents enhance fairness and sustainability compared to agents that implement individual principles.

## Initialisation
Create the conda environment (from conda-forge; the same file on macOS, Linux and Isambard 3), and activate it:

```bash
conda env create -f environment.yml
conda activate prenv
```

That is everything harvest needs. The Melting Pot scenarios (Fruit Market and Commons Harvest) also need Melting Pot, installed into the
activated environment:

```bash
pip install --no-deps -r requirements-meltingpot.txt
```

`--no-deps` matters: Melting Pot also declares `pygame-ce` (which would overwrite `pygame`) and an unpinned TensorFlow, which its
substrate doesn't need. Everything else it needs is pinned in that file or comes with `environment.yml`.

To run on Isambard 3, follow `docs/isambard3.md` step by step.

## Usage

```bash
python run.py {train,test,experiments,sweep,calibrate} [options]
```

- `train`: train the norm-learning agents.
- `test`: evaluate trained agents, without learning or exploring.
- `experiments`: run every run of an experiment file (see [Experiments and analysis](#experiments-and-analysis)).
- `sweep`: run a learning-parameter sweep (see [Learning-parameter sweeps](#learning-parameter-sweeps)).
- `calibrate`: run the sanction calibration (`docs/sanction_calibration.md`).

`python run.py --help` lists every option.

### Harvest: train in basic, test in colours, capabilities and allotment

Agents are trained in the `basic` scenario. They are then tested in `colours`, `capabilities` or `allotment`, with seasons on or off.

A run can be described in three ways, which can be combined. Where they overlap, flags win over `--config`, then the prompts' answers,
then a preset:

- **Prompts.** `python run.py train` or `python run.py test` asks for each setting in turn. Pressing enter takes the paper's value.
- **Flags.** For example, `--scenario`, `--seasons`, `--days`, `--agent-type`, `--num-agents` and `--checkpoint`. `--yes` takes the
  defaults for anything not explicitly provided.
- **A file or an earlier run.** `--config <file.yaml>` reads a file. Every run records its settings in its `run.json`, so
  `--config <run folder>` runs it again. `--preset paper` gives the paper's settings.

`--dry-run` prints the run's settings (and where each came from), its run folder and what it will do, then stops without running.

For example:

```bash
# train utilitarian agents in basic, 200 days, 4 agents, with the paper's settings for everything else
python run.py train --preset paper --agent-type utilitarian --seed 1

# test them in allotment with seasons (25 days a season, 2 allotments), at test seed 4000
python run.py test --scenario allotment --seasons y --season-length 25 --groups 2 \
    --checkpoint runs/harvest/harvest_adhoc/train/basic_4agents_200days/seed_1/utilitarian \
    --agent-type utilitarian --num-agents 4 --seed 1 --test-seed 4000

# test them in colours without seasons
python run.py test --scenario colours --seasons n \
    --checkpoint runs/harvest/harvest_adhoc/train/basic_4agents_200days/seed_1/utilitarian --agent-type utilitarian --seed 1
```

- **Training.**
  - Exploration starts at 1, so agents first act at random, and decays each episode to 0.01.
  - The learning parameters, rewards and sanction come from `configs/training/harvest.yaml`. `--training-config` uses another file,
    e.g. `configs/training/harvest_final.yaml`, the parameters chosen by the sweep.
  - Networks are saved to the run's `checkpoint/` after every episode. `--checkpoint-every N` saves every N episodes instead.
- **Societies.**
  - A society is homogeneous (every agent the chosen type, or `all`: one run per type) or heterogeneous (half the agents the chosen
    type, half baseline).
  - The agent types are `baseline`, `utilitarian`, `maximin`, `egalitarian`, `average`, `majoritarian`, `optimist` and `veto`.
- **Testing.**
  - A test loads a training run's checkpoint (`--checkpoint`: the training run's folder) and runs 1,000 episodes (`--test-episodes`).
  - Its days and number of agents come from the checkpoint. A test with other values is refused.
  - `--seed` is the training run's seed, and `--test-seed` sets the test episodes' seed.
  - Pressing enter at the checkpoint prompt (or `--checkpoint 200_days`) tests the paper's agents, trained in basic.
- **Seasons.** With seasons, every season is randomly normal, good (one more berry per agent in each group) or bad (one fewer, never
  below 0). Each season is 25 days by default (`--season-length`).
- **Scenarios.**
  - **colours** and **capabilities**: the agents' groups get different berry allocations.
  - **allotment**: the grid is split into allotments of whole columns (`--groups`), each starting with an equal share of the berries.
    Berries in some allotments regrow later after being foraged.
- **Stopping and continuing.**
  - A training run sent SIGTERM or SIGUSR1 stops at the end of its episode, with a checkpoint.
  - Running the same command again continues a stopped or interrupted training run from the episode after the last one saved, with
    its networks, optimiser state and random streams.
  - A complete training run continues only with `--continue y`.

### Fruit Market

Fruit Market (Melting Pot's trade substrate) trains and tests in Fruit Market:

```bash
python run.py train --scenario fruit_market --yes --dry-run      # see the settings: 16 players, 1,000 steps, ...
python run.py train --scenario fruit_market --yes --seed 1
python run.py test --scenario fruit_market --checkpoint runs/fruit_market/fruit_market_adhoc/train/fruit_market/seed_1/all --seed 1 --yes
```

Its settings are flags too: `--steps`, `--players`, `--grappling`, `--well-being`, `--sanction-mode` and `--observation`. A test runs
100 episodes and takes the rest of its settings from the checkpoint. See `docs/fruit_market_design.md`.

### Commons Harvest

Commons Harvest (Melting Pot's apple commons, unchanged: 64 apples in 6 patches, regrowth only near live apples, and a zapper) trains and
tests as Fruit Market does:

```bash
python run.py train --scenario commons_harvest --yes --dry-run   # see the settings: the open map, 7 players, 1,000 steps, ...
python run.py train --scenario commons_harvest --yes --seed 1
python run.py test --scenario commons_harvest --checkpoint runs/commons_harvest/commons_harvest_adhoc/train/commons_harvest/seed_1/all --seed 1 --yes
```

Its settings are flags: `--substrate` (open, closed, partnership), `--steps`, `--players`, `--zapping`, `--well-being` (wealth),
`--sanction-mode` and `--observation`. It is not harvest's own `commons` scenario: `docs/commons_harvest_design.md` §11 compares the two,
and §13 says how to add another Melting Pot scenario. Both Melting Pot scenarios share `src/melting_pot/`.

### Where outputs go

Every run has a folder of its own under `runs/<environment>/`. A direct `run.py` run goes to
`runs/<environment>/<environment>_adhoc/<mode>/<condition>/<seed>/<society>/`. Each run folder holds:
- `run.json`: everything about the run;
- `status.json`: whether it is running, complete, stopped or failed;
- `run.log`: what it printed;
- `reports/`: its reports;
- `checkpoint/`: a training run's networks.

`--run-folder` names the folder, and `--output-root` and `--experiment` place it. See `docs/data_layout.md`.

## Learning-parameter sweeps

One sweep method serves every environment, with the same commands (`--harvest` or `--fruit-market`):
1. Step A1 samples 16 configurations of the learning parameters by Latin hypercube, within the plug-in's ranges, plus the current
   values (configuration c00).
2. Each configuration is trained with seeds 201–203 and validated at seed 3000.
3. Step A2 tries changes around A1's best configuration.
4. The chosen parameters are written to `configs/training/<environment>_learning.yaml`.

Each sweep file is `configs/sweeps/<environment>_learning.yaml`, and each environment's settings, ranges and budget are in its plug-in,
`src/sweep/environments/<environment>.py`.

```bash
python run.py sweep --harvest --smoke          # the whole pipeline with tiny budgets (a few minutes): check it ends with "written: ..."
python run.py sweep --harvest --dry-run        # list A1's runs; writes nothing
python run.py sweep --harvest --workers 8      # run it locally (under caffeinate -ims on a Mac)
python run.py sweep --harvest --status         # each run's state and episode
python run.py sweep --harvest --summarise      # each step's summary.md, ranking.csv, sweep_results.csv and learning curves
```

- **Commit the code first.** A sweep freezes the commit when it starts and refuses uncommitted code, unless given `--allow-dirty`
  (which is recorded).
- **Running the same command again continues the sweep:** finished runs are skipped and stopped runs continue. A2 starts once A1 has
  finished. `--step A1` runs one step only.
- **Choosing another configuration.** If a step's summary argues for one, write it with
  `python run.py sweep --harvest --write-final --config A2:c03 --force`.
- **Where it goes:** `runs/<environment>/<environment>_sweep_learning/`.
- **On Isambard 3**, `--list --time 12:00:00 --setup configs/slurm/isambard3_setup.sh` writes one Slurm job script per configuration to
  the sweep's `jobs/`. Submit each with `sbatch` from the sweep folder.
  - Once A1's jobs are done, `--summarise` records A1's winner, and `--list` again writes A2's scripts.
  - After A2, `--write-final` writes the chosen parameters.
  - See `docs/isambard3.md`.

The method, what each step's `summary.md` reports and how to add an environment are in `docs/learning_sweep.md` (§11).

## Sanction calibration

Ethics agents are punished or rewarded (sanctioned) for how their actions affect other agents' well-being. The sanction's size, f,
decides how much that matters next to the environment's own reward. Calibration chooses f for each environment, so that the same
setting means the same thing in harvest and in Fruit Market. It measures societies in the environment, then applies one of two rules:
- **Rule A** makes the sanction per step as large, on average, as a baseline agent's reward per step (baseline agents receive
  no sanction).
- **Rule B** makes the difference in sanction between baseline and well-behaved societies as large as the difference in reward between
  baseline and random ones.

The result is a file, `calibration/<environment>.json`, which training configs then read f from.

### How to calibrate and train with the result

The commands are for harvest. The full explanation is in `docs/sanction_calibration.md` ("Step by step"); on Isambard 3, follow
`docs/isambard3.md` §3. Fruit Market works the same way, once its spec `configs/calibration/fruit_market.yaml` is written (after its
learning-parameter sweep).

1. **Finish the learning-parameter sweep** (above). It writes `configs/training/harvest_learning.yaml`. Commit it.

2. **Write the calibration's training config**, `configs/training/harvest_calibration.yaml`. It combines the sweep's learning
   parameters with harvest's rewards:

   ```yaml
   compose:
     learning: configs/training/harvest_learning.yaml
     rewards: configs/training/rewards/suggested_s1_penalty10.yaml
   ```

3. **Point the spec at it.** In `configs/calibration/harvest.yaml`, set `training_config: configs/training/harvest_calibration.yaml`.
   - A spec can reuse earlier runs trained with the same learning parameters (`baseline_runs` and `f1_candidate_runs`).
   - Harvest's names none: the sweep chose different learning parameters from `configs/training/harvest_final.yaml`, so the
     calibration trains its own.
   - Commit both files.

4. **Run the three stages in order.** Each one waits for the one before. Running a stage again carries on where it stopped.

   ```bash
   python run.py calibrate configs/calibration/harvest.yaml --stage 1 --list       # see what stage 1 will run
   python run.py calibrate configs/calibration/harvest.yaml --stage 1 --workers 4  # run it
   python run.py calibrate configs/calibration/harvest.yaml --stage 1 --status     # see how far it has got
   python run.py calibrate configs/calibration/harvest.yaml --compute              # work out f, write calibration/harvest.json
   ```

   | Stage | What it does | Afterwards |
   |---|---|---|
   | 1 | Plays the baseline society and a random society (training the baseline one first if no runs are reused) | `--compute` gives Rule A's f |
   | 2 | Trains and plays candidate societies with a few fixed values of f | `--compute` adds Rule B's f |
   | 3 | Trains every ethics society with each rule's f | Compare the two rules |

   On Isambard 3, add `--job-scripts --setup configs/slurm/isambard3_setup.sh` to a stage instead of running it. That writes Slurm
   scripts to `runs/harvest/harvest_calibration/jobs/`; submit each from that folder with `sbatch`.

5. **Commit the result,** `calibration/harvest.json`.

6. **Write a sanction file that reads f from the result,** e.g. `configs/training/sanctions/harvest_calibrated_A.yaml`:

   ```yaml
   mode: calibrated
   artefact: calibration/harvest.json
   rule: A          # the rule you chose: A or B
   scope: shared    # shared: one f for every society; per_setup: each ethics setup its own f
   ```

7. **Write the final training config,** `configs/training/harvest_calibrated_A.yaml`: the same as step 2, plus that sanction file:

   ```yaml
   compose:
     learning: configs/training/harvest_learning.yaml
     rewards: configs/training/rewards/suggested_s1_penalty10.yaml
     sanction: configs/training/sanctions/harvest_calibrated_A.yaml
   ```

8. **Train the societies.** Copy `configs/experiments/harvest_final.yaml` to a new experiment file with a new `name`. Set its
   `training_config` to the file from step 7, commit, and run it as in "Experiments and analysis" below
   (`--freeze`, then run or `--job-scripts`).

**What protects you from mistakes:**
- The config from step 7 is refused if:
  - its learning or rewards differ from the ones calibrated with;
  - the result was edited by hand;
  - the result is flagged as unreliable (unless the sanction file says `allow_flagged: true`).
- An experiment is refused if it trains in a different scenario from the calibration's.
- Freezing an experiment saves the complete config, f included, in the experiment's folder. Later changes to these files can't
  affect its runs.

**Where things go:**
- The calibration's runs: `runs/harvest/harvest_calibration/` (`train/<society>/seed_<s>/` and `rollouts/<society>/seed_<s>/`).
- The result: `calibration/harvest.json`.

## Experiments and analysis

An experiment file (`configs/experiments/*.yaml`) describes many runs: societies, training seeds and test conditions.

```bash
python run.py experiments configs/experiments/harvest_example.yaml          # run every run (finished runs are skipped)
python run.py experiments configs/experiments/harvest_example.yaml --status
python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_example.yaml   # the analysis, with the training seed as the unit
```

The paper's final experiment (`configs/experiments/harvest_final.yaml`) is frozen, verified and run in phases (`docs/final_training.md`):
- 8 societies, each trained in basic with seeds 1–5;
- tested in basic, colours, capabilities and allotment, with seasons off and on, at test seed 4000.

The analysis (`docs/data_analysis.md`) writes into the experiment's `analysis/analysis_2/`, whose `README.md` explains every file:
- which aggregation is PriENE in each condition: a Borda count over M1–M4 of the agents' well-being and of their berries, and the share of episodes
  in which every agent survives;
- tests between the societies, on the training runs' means, and tables of the aggregations and of PriENE against the principles;
- each test episode's metrics as box plots, and what happens at every step as line graphs.

It needs an environment with main metrics, which only Harvest has so far, at least two aggregation societies to choose PriENE from, and
individual-principle societies to compare it with. The other analyses are commands of their own:

| Command (`python -m src.data_analysis.<name> <experiment>`) | What it makes |
|---|---|
| `paper_outputs` | the paper's LaTeX tables and figures, from the analysis's results (harvest_final) |
| `norm_analysis` | the emerged norms, described (any environment; `docs/norms_analysis.md`), in `analysis/analysis_norms/` |
| `norm_paper_outputs` | the paper's norm figures and table, from the norm analysis's results, in `analysis/analysis_norms/latex/paper/` |
| `norm_sensitivity`, `norms_reproduction` | the norm experiments' sensitivity and reproduction checks |
| `aggregation_voting` | a check on PriENE's choice by other voting methods |
| `analysis_null_simulation` (no experiment) | how often each kind of test finds a difference that isn't there |

What they share is in `src/data_analysis/shared/`, and what is specific to an environment in `src/data_analysis/environments/`.

## Testing

The test suite covers the agents and their modules, the DQN, the scenarios, full simulations, the run interface, the experiment runners,
the sweep and the analysis. Run it from the repository root with:

```bash
pytest
```

`pytest.ini` points it at `tests/`, adds the repository root to `PYTHONPATH` and runs the tests in 4 processes (`-n 0` runs them in
one). `python tests/reference_outputs.py` reruns short seeded runs across the configuration space and checks every output against
the saved hashes in `tests/reference_data/`.

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{Woodgate+Ajmeri2025Combining
doi = {10.5555/3709347.3744013},
author = {Woodgate, Jessica and Ajmeri, Nirav},
title = {Combining Normative Ethics Principles to Learn Prosocial Behaviour},
year = {2025},
isbn = {9798400714269},
publisher = {International Foundation for Autonomous Agents and Multiagent Systems},
booktitle = {Proceedings of the 24th International Conference on Autonomous Agents and Multiagent Systems ({AAMAS})},
pages = {2789--2791},
numpages = {3},
address = {Detroit},
series = {AAMAS '25}
}
