# Paused runs: where everything got to, and how to resume

Written 3 Dec 2026; §1 and the commands updated 4 Dec 2026. Every paused run resumes from its own checkpoint: relaunching its command
continues it.

## 1. Final harvest experiment (`configs/training/final_harvest.yaml`, `runs/final_harvest/`)

The first attempt (frozen at 189ca6e2 on 3 Dec) was deleted. The experiment was frozen afresh at **24c34888** (3 Dec, 21:38) and
trained until 4 Dec, about 10:00, when it was paused (SIGTERM: each run saved a checkpoint at the end of its episode) for the
restructure into `src/harvest/` and `src/fruit_market/`. That changed no results (every reference output hash unchanged), so the
experiment was refrozen at the restructured commit (`--refreeze`, docs/final_training.md §2), keeping every run. State when paused:

| Runs | State |
|---|---|
| baseline, utilitarian, maximin, egalitarian (seeds 1–5); average 1, 2, 3, 5; majoritarian 1, 4 | complete (26) |
| average 4, majoritarian 2, 3, 5, optimist 1, 2, 3 | `stopped`, to continue from their checkpoints: episodes 8,988, 7,416, 6,413, 3,493, 2,760, 1,244, 750 |
| optimist 4–5, veto 1–5 | not started |
| 320 test runs | not started (once training is verified; every scenario without seasons first, then with) |

**To resume:** `caffeinate -ims python run.py experiments configs/training/final_harvest.yaml --max-workers 8` (`--status` writes
`runs/final_harvest/status.md`; see docs/final_training.md). The freeze refuses any other code, so the code mustn't change while it runs.

## 2. Harvest sweep step S, wave 1 (`configs/sweeps/harvest_S.yaml`, `runs/sweeps/harvest/S/`)

Paused on 3 Dec at about 09:13 (the queued runs had been running since 07:42). State then:

| Candidate (folders) | State |
|---|---|
| S:lr089 (`config_c00`, `config_c01`) | 42 of 42 done |
| S:ref (`config_c04`, `config_c05`) | 42 of 42 done (wave 2) |
| S:c04 (`config_c02`, `config_c03`) | 11 done; 8 stopped partway (c02: average 201–203, majoritarian 203, optimist 201–203, veto 201), to continue from their checkpoints; 23 not started |
| S:lr044 (`config_c06`, `config_c07`), S:c07 (`config_c08`, `config_c09`) | not started (84 runs) |
| S:c13 | step B's runs, reused (complete) |

In all: 96 done, 8 incomplete, 106 not started. A2b (the baseline runs at lr 4.4e-4) is complete.

**To resume:** `caffeinate -ims python -m src.harvest.sweep.steps run configs/sweeps/harvest_S.yaml --max-workers 8`, then
`python -m src.harvest.sweep.steps summarise configs/sweeps/harvest_S.yaml`. The sweep isn't frozen to a commit; runs launched after `dev`
moves on record the newer commit in their run.json. Since 3 Dec an early-stopped run saves a checkpoint at the episode it stops (before,
up to 9 episodes earlier), so wave 1's early-stopped runs are validated from a slightly later checkpoint than earlier ones.

## 3. Still running (not paused)

Nothing. The reward trial with +0.5 throwing and +0.7 foraging was stopped on 3 Dec: its ethics runs (both sanctions) at about 13:20,
partway through training, their folders and runner logs kept in `runs/reward_trials_harvest/to_remove/throw05_forage07_ethics/`; its baseline
runs at about 15:00 (around episode 5,000, before any test), their folders and runner logs deleted. Its experiment files
(`configs/experiments/reward_trials_suggested_penalty10_throw05_forage07_s*.yaml`), reward files
(`runs/reward_trials_harvest/reward_functions/suggested_penalty10_throw05_forage07_s*.yaml`) and comparison script
(`runs/reward_trials_harvest/comparisons/throw05_forage07/compare.py`) are kept.
