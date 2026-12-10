# fruit_market learning-parameter sweep smoke, step A1

6 runs: 6 trained, 0 stopped early, 6 validated (5 episodes at validation seed 3000).

Score: the mean of env_reward, not_hungry, each relative to c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c01.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | env_reward | not_hungry | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c01 | 0.000102 | 0.9 | 10 | 100 | 100000 | 128 | 64 | 2 | 2 | 0.4815 | 0.03609 | 0.025 | 0.2513 | False | 10 | 4 |  | True | 1 |
| c02 | 0.000807 | 0.95 | 20 | 50 | 25000 | 128 | 64 | 2 | 2 | 0.7784 | 0.4559 | 0.375 | 0.3063 | False | 21 | 3 |  | True | 2 |
| c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 1 | 0.7693 | 0.9 | 0.2686 | False | 30 | 0 |  | True | 3 |
