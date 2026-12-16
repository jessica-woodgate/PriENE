# Where data is stored

Everything a run writes is in `runs/`, under the environment it belongs to (harvest or Fruit Market), in a folder named
`<environment>_<purpose>`. The archive (results and checkpoints kept from before) is in `archive_data/`. Hand-written inputs (training
configs, experiment and sweep files, `seeds.yaml`) are in `configs/`. `configs/` and `archive_data/` are in git; of
`runs/`, only the sweeps' `summary.md` files and harvest_final's `analysis/analysis_2/` are.

```
runs/
  harvest/
    harvest_final/                  the final experiment (python run.py experiments configs/experiments/harvest_final.yaml)
    harvest_reward_trials/          the reward trials (configs/experiments/harvest_reward_trials_*.yaml)
    harvest_sweep_<name>/           a learning-parameter sweep (python run.py sweep --harvest), e.g. harvest_sweep_learning/
    harvest_adhoc/                  direct run.py train/test runs, given neither --output-root nor --run-folder
    harvest_graphs/<run>/<condition>/   python run.py graphs
  fruit_market/
    fruit_market_adhoc/, fruit_market_sweep_<name>/, fruit_market_environment_check/
archive_data/
  harvest/2026-11-17/               archived harvest results and checkpoints, including the paper's (200_days, 50_days); read, never written
```

## A run's folder

Every run through run.py has a folder of its own:

- an experiment's runs (`python run.py experiments`): `<experiment>/train/<condition>/seed_<s>/<society>/` and
  `<experiment>/test/<condition>/train_seed_<s>/<society>/` (the final experiment: `train/<society>/seed_<s>/` and
  `test/<condition>/<society>/train_seed_<s>/`);
- a sweep's runs: `<sweep>/<step>/config_<id>/seed_<s>/{train,validate}/`;
- a direct run: `runs/<environment>/<environment>_adhoc/<mode>/<condition>/<seed>/<society>/`, under the folder run.py is run in.

Each holds:

| File or folder | What |
|---|---|
| `run.json` | everything about the run: its description (a RunConfig, under `configuration.run_config`), settings, command, machine, package versions, commit. `python run.py <mode> --config <the run's folder> --yes` runs it again |
| `status.json` | running, complete, incomplete, stopped or failed |
| `run.log` | what the run printed |
| `reports/` | its reports (harvest's named `<mode>_<scenario>_…`, Fruit Market's `fm_…`) |
| `checkpoint/` | a training run's networks, replay buffers and progress |

A test is given the training run's folder as its checkpoint (`--checkpoint runs/harvest/harvest_adhoc/train/…/maximin`), or an
archived run's name (`200_days`, `50_days`). Running a complete experiment run again does nothing; a complete direct test run is run
again (its earlier outputs moved to `earlier_<n>/`), and a complete direct training run continues only when `--continue y` (or the
prompt) says so.

## Names

- An experiment's `name` is `<environment>_<purpose>`; its folder is `<output_root>/<environment>/<name>/`.
- A sweep's folder is `runs/<environment>/<environment>_sweep_<name>/`.
- A run's own folder is named from its condition (`src/run_interface/naming.py`), which starts with its scenario.

Runs made before 4 Dec 2026 keep the paths they were recorded with (in their `run.json`): the experiments in `runs/<name>/`, the sweeps
in `sweeps/`, direct runs in `data/`, and inside `--output-root` run folders `data/results/current_run/` and `data/model_variables/`.
Models built directly in Python (the tests, the benchmarks) still write to `data/results/current_run/` and `data/model_variables/` of
the folder they run in.
