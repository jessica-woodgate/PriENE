# Paused runs: where everything got to, and how to resume

Written 3 Dec 2026. Two jobs are paused and nothing is queued to resume them; the reward trials with +0.5 throwing and +0.7 foraging
(and their comparison) run to the end. Every paused run resumes from its own checkpoint: relaunching its command continues it.

## 1. Final harvest experiment (`configs/training/final_harvest.yaml`, `runs/final_harvest/`)

Frozen at commit **189ca6e2** (3 Dec, 10:42). Paused at about 11:15 on 3 Dec, after 30 minutes of training.

| Runs | State |
|---|---|
| baseline seeds 1–5, utilitarian seeds 1–3 | `stopped` (a SIGTERM at the end of an episode, checkpoint saved): episodes 3,918, 3,914, 3,860, 3,938, 3,944, 3,962, 3,881, 3,837 |
| the other 32 training runs (utilitarian 4–5, maximin … veto) | not started |
| 320 test runs | not started (they start once training is verified) |

**To resume:** `caffeinate -ims python run.py experiments configs/training/final_harvest.yaml --max-workers 8` (`--status` writes
`runs/final_harvest/status.md`; see docs/final_training.md). The freeze refuses any code but commit 189ca6e2, so this works only while
the checkout's code is that commit's. Once `dev` has moved on (the learning-sweep work), either:
- check out 189ca6e2 in this checkout for the length of the runs (nothing else may change the code meanwhile), or
- freeze the experiment again under a new name (e.g. `final_harvest_2`) at the newer commit and start it afresh. The 8 stopped runs
  would then be redone, since their checkpoints came from the old commit.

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

**To resume:** `caffeinate -ims python -m src.sweep.harvest run configs/sweeps/harvest_S.yaml --max-workers 8`, then
`python -m src.sweep.harvest summarise configs/sweeps/harvest_S.yaml`. The sweep isn't frozen to a commit; runs launched after `dev`
moves on record the newer commit in their run.json. Since 3 Dec an early-stopped run saves a checkpoint at the episode it stops (before,
up to 9 episodes earlier), so wave 1's early-stopped runs are validated from a slightly later checkpoint than earlier ones.

## 3. Still running (not paused)

Nothing. The reward trial with +0.5 throwing and +0.7 foraging was stopped on 3 Dec: its ethics runs (both sanctions) at about 13:20,
partway through training, their folders and runner logs kept in `runs/reward_trials/to_remove/throw05_forage07_ethics/`; its baseline
runs at about 15:00 (around episode 5,000, before any test), their folders and runner logs deleted. Its experiment files
(`configs/experiments/reward_trials_suggested_penalty10_throw05_forage07_s*.yaml`), reward files
(`runs/reward_trials/reward_functions/suggested_penalty10_throw05_forage07_s*.yaml`) and comparison script
(`runs/reward_trials/comparisons/throw05_forage07/compare.py`) are kept.
