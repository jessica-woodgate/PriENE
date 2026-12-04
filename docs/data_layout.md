# Where data is stored

Three places hold everything runs write, each organised so it's clear which environment (harvest or Fruit Market) the data belongs to.
None of them is in git except the archive.

| Folder | What | Written by | Environment from |
|---|---|---|---|
| `runs/<purpose>_<environment>/` | an experiment: one folder per run (`train/…`, `test/…`), each with `run.json`, `status.json`, `run.log`, its checkpoints and reports; the runner's logs in `runner_logs/` or `jobs/` | `python run.py experiments <file>` | the folder's name, e.g. `final_harvest`, `reward_trials_harvest`, `example_harvest` (the experiment file's `name`) |
| `runs/configs/` | saved run descriptions (RunConfig YAMLs), each naming its scenario | `python run.py train/test` (interactive) | the file's `scenario` |
| `sweeps/<environment>/<sweep>/` | the learning-parameter sweep: `<step>/config_<id>/seed_<s>/{train,validate}/`, its manifest, state and summaries | `python run.py sweep --harvest/--fruitmarket` | the first folder |
| `data/results/current_run/`, `data/model_variables/trained/` | a direct `run.py` run without `--output-root` or `--run-folder` (one at a time, ad hoc) | `python run.py train/test` | the file names: Fruit Market's start `fm_` (reports) and `fruit_market_` (checkpoints); harvest's start with the mode and scenario (`train_basic_…`, `allotment_…`) |
| `data/archive/harvest/<date>/` | archived harvest results and checkpoints, including the paper's (`200_days`, `50_days`); read, never written | (moved there by hand) | the folder |

Rules:
- An experiment's `name` is `<purpose>_<environment>`; its folder is `runs/<name>/`. A run's own folder is named from its condition
  (`src/run_interface/naming.py`), which starts with its scenario.
- Nothing else is written outside these folders (a preflight writes into `runs/<name>_preflight/`).
- `data/reward_checks/logs/` is left from the removed scripted-policy check (docs/reward_checks.md); `runs/sweeps/`,
  `runs/harvest_sweep_timing/` and `runs/harvest_*.log` are left from harvest's removed sweep steps (docs/harvest_sweep.md). They can be
  deleted.

Not yet consistent: a direct run's outputs (`data/results/current_run/`, `data/model_variables/trained/`) are shared by both
environments and told apart only by file name. Moving them to `data/<environment>/…` changes no file's content, but changes the paths the
reference outputs' hashes are keyed by (`tests/reference_data/hashes.json`), which are only updated with permission.
