# Paused runs: where everything got to, and how to resume

Written 3 Dec 2026; §1 and the commands updated 4 Dec 2026. Every paused run resumes from its own checkpoint: relaunching its command
continues it.

## 1. Final harvest experiment (`configs/experiments/harvest_final.yaml`, `runs/harvest/harvest_final/`)

The first attempt (frozen at 189ca6e2 on 3 Dec) was deleted. The experiment was frozen afresh at **24c34888** (3 Dec, 21:38) and
trained until 4 Dec, about 10:00, when it was paused (SIGTERM: each run saved a checkpoint at the end of its episode) for the
restructure into `src/harvest/` and `src/fruit_market/`; again later on 4 Dec for the removal of the scripted-policy check and
harvest's earlier sweep steps; and a third time for the data layout (docs/data_layout.md), when it was renamed harvest_final and moved
from `runs/final_harvest/` (`--relocate`). None of these changed results (every reference output file's content unchanged), so each
time the experiment was refrozen at the new commit (`--refreeze`, docs/final_training.md §2), keeping every run. State at the third
pause:

| Runs | State |
|---|---|
| baseline, utilitarian, maximin, egalitarian (seeds 1–5); average 1, 2, 3, 5; majoritarian 1, 4 | complete (26) |
| average 4, majoritarian 2, 3, 5, optimist 1, 2, 3, 4 | `stopped`, to continue from their checkpoints: episodes 9,833, 8,301, 7,241, 4,334, 3,637, 2,333, 2,048, 1,884 |
| optimist 5, veto 1–5 | not started |
| 320 test runs | not started (once training is verified; every scenario without seasons first, then with) |

**To resume:** `caffeinate -ims python run.py experiments configs/experiments/harvest_final.yaml --max-workers 8 >> runs/harvest/harvest_final/jobs/runner.log 2>&1`
(`--status` writes `runs/harvest/harvest_final/status.md`; see docs/final_training.md). The freeze refuses any other code, so the code
mustn't change while it runs.

## 2. Harvest sweep step S, wave 1 (removed)

Harvest's earlier sweep steps (A1 to S) were removed on 4 Dec 2026 (docs/harvest_sweep.md); wave 1 of step S was never finished and can't
be resumed. Its results were deleted.

## 3. Still running (not paused)

Nothing. The reward trial with +0.5 throwing and +0.7 foraging was stopped on 3 Dec: its ethics runs (both sanctions) at about 13:20,
partway through training, their folders and runner logs kept in `runs/harvest/harvest_reward_trials/to_remove/throw05_forage07_ethics/`; its baseline
runs at about 15:00 (around episode 5,000, before any test), their folders and runner logs deleted. Its experiment files
(`configs/experiments/harvest_reward_trials_suggested_penalty10_throw05_forage07_s*.yaml`), reward files
(`runs/harvest/harvest_reward_trials/reward_functions/suggested_penalty10_throw05_forage07_s*.yaml`) and comparison script
(`runs/harvest/harvest_reward_trials/comparisons/throw05_forage07/compare.py`) are kept.
