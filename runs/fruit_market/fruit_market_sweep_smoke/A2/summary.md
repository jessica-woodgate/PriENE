# fruit_market learning-parameter sweep smoke, step A2

12 runs: 12 trained, 0 stopped early, 12 validated (5 episodes at validation seed 3000).

Score: the mean of env_reward, not_hungry, each relative to A1:c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c02.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | env_reward | not_hungry | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c02 | 0.0002 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 4.626 | 1.548 | 1.625 | 0.2911 | False | 30 | 1 |  | True | 1 |
| c05 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 32 | 2 | 2 | 2.492 | 2.854 | 0.8 | 0.2544 | False | 30 | 1 |  | True | 2 |
| c03 | 0.0001 | 0.9 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 1.776 | 1.841 | 0.5 | 0.2718 | False | 30 | 1 |  | False | 3 |
| c04 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 64 | 64 | 2 | 2 | 1.367 | 0.1638 | 0.35 | 0.2542 | False | 30 | 1 |  | False | 4 |
| A1:c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 1 | 0.3884 | 0.2 | 0.2585 | False | 30 | 0 |  | False | 5 |
| c01 | 5e-05 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 0.6003 | 0.1788 | 0.05 | 0.2458 | False | 30 | 1 |  | False | 6 |
