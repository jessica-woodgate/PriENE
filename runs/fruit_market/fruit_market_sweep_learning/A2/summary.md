# fruit_market learning-parameter sweep learning, step A2

30 runs: 30 trained, 0 stopped early, 30 validated (100 episodes at validation seed 3000).

Score: the mean of env_reward, not_hungry, each relative to A1:c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c08.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | env_reward | not_hungry | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c08 | 0.000125 | 0.99 | 150 | 50 | 300000 | 128 | 128 | 3 | 3 | 1.428 | 0.1304 | 142.2 | 0.6582 | False | 300 | 5 |  | True | 1 |
| c06 | 0.000125 | 0.99 | 150 | 50 | 300000 | 256 | 64 | 3 | 3 | 1.391 | 0.2479 | 137.9 | 0.65 | False | 300 | 5 |  | True | 2 |
| A1:c11 | 0.000125 | 0.99 | 150 | 50 | 300000 | 128 | 64 | 3 | 3 | 1.284 | 0.1254 | 113.7 | 0.7909 | False | 300 | 4 |  | False | 3 |
| c03 | 0.000125 | 0.9 | 150 | 50 | 300000 | 128 | 64 | 3 | 3 | 1.002 | 0.01665 | 68.68 | 0.8996 | False | 300 | 4 |  | False | 4 |
| A1:c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 3 | 3 | 1 | 0.006589 | 66.19 | 0.9301 | False | 300 | 0 |  | False | 5 |
| c04 | 0.000125 | 0.95 | 150 | 50 | 300000 | 128 | 64 | 3 | 3 | 0.9766 | 0.01836 | 66.89 | 0.8768 | False | 300 | 3 |  | False | 6 |
| c02 | 0.00025 | 0.99 | 150 | 50 | 300000 | 128 | 64 | 3 | 3 | 0.9499 | 0.02315 | 84.09 | 0.5855 | False | 300 | 4 |  | False | 7 |
| c05 | 0.000125 | 0.99 | 150 | 50 | 300000 | 64 | 64 | 3 | 3 | 0.9432 | 0.06487 | 71.2 | 0.754 | False | 300 | 5 |  | False | 8 |
| c01 | 6.25e-05 | 0.99 | 150 | 50 | 300000 | 128 | 64 | 3 | 3 | 0.8725 | 0.03799 | 61.2 | 0.7632 | False | 300 | 4 |  | False | 9 |
| c07 | 0.000125 | 0.99 | 150 | 50 | 300000 | 128 | 32 | 3 | 3 | 0.7415 | 0.1595 | 52.77 | 0.6378 | False | 300 | 5 |  | False | 10 |
