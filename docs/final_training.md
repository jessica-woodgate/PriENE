# Final training and testing

The final experiments train every society type with fixed seeds on one fixed training config, then test each trained society. One
experiment file sets everything about them; it is frozen before any run starts, and every run is checked against the frozen copy.
The code is `src/final_runs.py`; `configs/experiments/harvest_final.yaml` is the harvest experiment, in `runs/harvest/harvest_final/`,
and `configs/experiments/fruit_market_final.yaml` Fruit Market's, in `runs/fruit_market/fruit_market_final/` (written 21 Dec 2026, not
frozen yet: it waits for the gap between the calibration's rollouts and training curves at f = 4, docs/sanction_calibration.md §10.5).
Commons Harvest's experiments are supported the same way as Fruit Market's, but it has no final training config yet.
The analysis is `python -m src.data_analysis.multiseed_analysis <file>` (docs/isambard3.md §6).

## 1. The experiment file

An experiment file has `kind: final_training` and gives the experiment's name, output root, training config, training scenario,
societies, seeds, stopping rule (`until_converged` with `convergence_max_episodes`), checkpoint frequency, threads, test seed, test
episodes, norms and test conditions (see the docstring of `src/final_runs.py`). It is refused if:

- a seed list isn't exactly 1–5 (the tuning seeds 101–103 and 201–203 are named), or the test seed was used for tuning (1000, 2000, 3000);
- a society, scenario or setting is unknown, or a setting doesn't apply (e.g. `groups` outside allotment and capabilities,
  `season_length` without seasons);
- the training config isn't final. It is final if either:
  - it is marked final by `python run.py sweep --harvest --write-final` (or, for `harvest_final.yaml`, harvest's earlier sweep steps,
    since removed) and hasn't been edited since (its header records the SHA-256 of its body); or
  - it is a composed config (`compose: {learning, rewards, sanction}`) whose learning part is marked final in that way, and whose parts
    load. A calibrated sanction part (docs/sanction_calibration.md, "Step by step") is checked against its artefact as it loads.

**Melting Pot scenarios (Fruit Market, Commons Harvest).** The environment is the training scenario's: `train: {scenario: fruit_market,
...}` makes a Fruit Market experiment, named `fruit_market_<purpose>`. Its `train` must be the substrate's defaults, exactly as its
sweep plug-in trains with (`training_settings` in `src/sweep/environments/fruit_market.py`: 1,000 steps, 16 players, grappling on, need
well-being, attributed sanction, global features, homogeneous), and `tests` the one condition `[{scenario: fruit_market}]`: a test takes
its settings from the checkpoint. A test is given no `--training-config`, so it uses the one its checkpoint records, as the calibration's
rollouts do; `--verify` has checked that is the frozen one.

**Reusing runs.** `reuse: {<society>: <folder>}` takes a society's training runs from an earlier folder holding `seed_1/` … `seed_5/`,
instead of training them. Fruit Market's baseline is the calibration's baseline society (decided 21 Dec 2026):

    reuse:
      baseline: runs/fruit_market/fruit_market_calibration/train/baseline

Freezing refuses (writing nothing) unless each run there is complete and converged or capped, trained that society at that seed in the
experiment's scenario settings with the same stopping rule, has every agent's networks, and has a training config equal to the
experiment's. The one exception is what the society's agents don't use: baseline agents receive no sanction, so baseline's runs may
differ in `sanction` (the calibration's baseline runs were trained with 1, the final config has 4). Freezing then copies the runs into
`train/<society>/seed_<s>/` and records each one's source and commit under `reused` in the manifest, and the README names them.
Reused runs are never trained: they get no job script, the runner reports them `complete (reused)`, and `--verify` accepts their
own commit (the one recorded when they were copied) in place of the frozen one. The runs must be where freezing runs (Fruit Market's
are on Isambard 3; the laptop's copy has no networks).

## 2. Freeze

    python run.py experiments <file> --freeze [--allow-dirty]

Validates the file, then, once: copies it to `<output_root>/<environment>/<name>/run.yaml` (the name is `<environment>_<purpose>`,
e.g. `harvest_final`; docs/data_layout.md) and the training config to `training_config.yaml`, with
their hashes (a composed config is written as the whole config it gives, so the runs never read its parts or a calibration artefact
again; the manifest records each of those files' path and hash under `composed_from`); records the git commit (refusing uncommitted changes to `src/`, `run.py` or `configs/training/` unless `--allow-dirty`,
which is recorded), the Python and package versions and the machine; and writes `manifest.json` (every run, its folder and its exact
command) and `README.md`. From then on every launch refuses to start if the commit, `run.yaml`, `training_config.yaml`, the
experiment file or the package versions (Python, NumPy, TensorFlow, Keras ...) differ from the frozen ones, or, frozen with
`--allow-dirty`, if the uncommitted code differs from what it was frozen with. A frozen experiment is never edited: a change is a new experiment, with a new name.

    python run.py experiments <file> --refreeze "<reason>"

The one exception is code that changes without changing results (every reference output hash unchanged, `tests/reference_outputs.py`),
such as moving files: `--refreeze` moves the frozen commit to the current one and keeps every run. It refuses uncommitted code, the
frozen commit itself, and any change to `run.yaml`, `training_config.yaml`, the experiment file or the runs planned. The earlier commit
is kept with the reason in the manifest's `code_history` (and the README), and `--verify` accepts runs trained at any commit there; a
run continued after refreezing records the new commit. Run the reference outputs before refreezing. They are harvest's only (Fruit
Market has none, as it isn't reproducible), so for a Melting Pot experiment refreeze only for changes that plainly don't touch its code
(e.g. moving files), and also run its tests (`tests/fruit_market/`, `tests/melting_pot/`).

    python run.py experiments <file> --relocate <old folder> "<reason>"

moves a frozen experiment's folder, with every run in it, to where its experiment file now puts it, when the file's name or output root
has changed and nothing else (e.g. `runs/final_harvest/` to `runs/harvest/harvest_final/`, 4 Dec 2026). The frozen `run.yaml` is
replaced by the new file and the move is recorded in the manifest's `relocations`.

    python run.py experiments <file> --amend-tests "<reason>"

changes a frozen experiment's test settings (`test_seed`, `test_episodes`, `norms`, `norms_module`, `tests`) and nothing else, keeping
every training run, while no test run has started. It refuses any other change to the experiment file, code, packages or training
config other than the frozen ones (refreeze first if the code has moved on), and any test run's folder already existing. The file is
frozen afresh as `run.yaml`, the test runs are planned from it, and the change is recorded with the reason in the manifest's
`test_amendments` (and the README).

## 3. Preflight

    python run.py experiments <file> --preflight [--preflight-episodes 40]

In a scratch folder (`<output_root>/<environment>/<name>_preflight/<time>/`, not the experiment): checks the training config is marked final;
trains the first society with the first seed for a few episodes twice, in separate processes, and checks the outputs (reports, and
checkpoints by content) are identical; trains it again, stops it partway with SIGTERM, continues it, and checks the outputs match the
uninterrupted run (or says which files differ); and times it, estimating a run's length at the cap and the job `--time` to ask for.
It preflights the first society that is trained here, not a reused one.

A Melting Pot scenario isn't reproducible from its seed (B31, docs/fruit_market_design.md §2.10; left unfixed by decision), so two of
its runs' outputs differ whatever the code does. Its preflight therefore trains the run once (no determinism comparison), and checks
the stopped run continues to the end with every episode reported once, rather than comparing its outputs. It times it per episode.
`--preflight-episodes` defaults to 10 for it (40 for harvest), as a Fruit Market episode takes about 30 s.

## 4. Run

Locally:

    python run.py experiments <file> --max-workers 8

runs the manifest's training runs, skipping complete ones and continuing incomplete or stopped ones from their checkpoints. Failed
runs are retried only with `--retry-failed` (their earlier `run.log` is kept as `run_failed_<time>.log`). When every training run is
complete, training is verified (step 6) and, if it passes, the test runs start. `--phase train` or `--phase test` runs one phase;
`--only <run id> ...` runs just those runs. A run asked to stop (SIGTERM or SIGUSR1) stops at the end of its current episode, saves a
checkpoint and is recorded as stopped; relaunching it continues it.

On Isambard 3:

    python run.py experiments <file> --job-scripts --time 20:00:00 --setup configs/slurm/isambard3_setup.sh [--mem-per-cpu 4G]
    cd <output_root>/<environment>/<name> && sbatch jobs/<society>.sh        # for each society

writes one Slurm script per society (one node, 5 tasks of 1 CPU with `--mem-per-cpu`, 4G by default, no `--exclusive` for the job;
docs/isambard3.md), running the society's 5 seeds as
concurrent `srun --exclusive` steps through the runner, so each step checks the frozen files and skips a complete seed. The setup file's
lines (`configs/slurm/isambard3_setup.sh` activates the environment) are run first. Slurm sends SIGUSR1 ten minutes before the time
limit and the script passes it on, so each run saves and stops; resubmitting the script continues the incomplete seeds. A run killed
without warning on another node counts as incomplete once it has written nothing for an hour.

## 5. Status

    python run.py experiments <file> --status

writes `status.md` from the run folders only (never from Slurm): for each training run its status, episodes, epsilon, whether it
converged or reached the cap, time used, last update and any error; and the test runs' states by condition.

## 6. Verify

    python run.py experiments <file> --verify

after training: checks every training run is complete and converged or reached the cap, every agent's networks load, each run's commit
and training config are the frozen ones, and every run used the same architecture and devices; then records every checkpoint file's
checksum in `manifest.json` and marks training complete. Testing waits for this, and is refused if any checkpoint file differs from its
recorded checksum (changed, added or missing since training was verified).

## The experiment folder

    <output_root>/<environment>/<name>/
      README.md, run.yaml, training_config.yaml, manifest.json, status.md
      train/<society>/seed_<s>/                    run.json, status.json, run.log, checkpoint/, reports/
      test/<condition>/<society>/train_seed_<s>/   run.json, status.json, run.log, reports/
      analysis/analysis_2/                         the analysis (docs/data_analysis.md); harvest_final also has an earlier
                                                   version's results, in analysis/analysis_1/
      jobs/                                        job scripts, jobs/logs/, jobs/runner_logs/

Every output is in one place: a run given `--run-folder` writes its checkpoint only to its `checkpoint/` and its reports only to its
`reports/`. Paths in the manifest are relative to the experiment folder, and commands use `{python}`, `{repo}` and `{experiment}` for
the running machine's, so the folder can be copied between machines (e.g. from Isambard to a laptop) and still be resumed, verified and
analysed.
