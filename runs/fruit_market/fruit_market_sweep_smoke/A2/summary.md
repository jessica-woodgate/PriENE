# fruit_market learning-parameter sweep smoke, step A2

14 runs: 14 trained, 0 stopped early, 14 validated (5 episodes at validation seed 3000).

Score: the mean of env_reward, not_hungry, each relative to A1:c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c04.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | env_reward | not_hungry | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c04 | 0.000102 | 0.9 | 10 | 100 | 100000 | 64 | 64 | 2 | 2 | 0.456 | 0 | 0 | 0.245 | False | 10 | 5 |  | True | 1 |
| c02 | 0.000204 | 0.9 | 10 | 100 | 100000 | 128 | 64 | 2 | 2 | 0.4804 | 0.03445 | 0.025 | 0.2506 | False | 10 | 4 |  | True | 2 |
| A1:c01 | 0.000102 | 0.9 | 10 | 100 | 100000 | 128 | 64 | 2 | 2 | 0.4815 | 0.03609 | 0.025 | 0.2513 | False | 10 | 4 |  | True | 3 |
| c05 | 0.000102 | 0.9 | 10 | 100 | 100000 | 128 | 32 | 2 | 2 | 0.7569 | 0.2162 | 0.475 | 0.2649 | False | 10 | 5 |  | True | 4 |
| c03 | 0.000102 | 0.95 | 10 | 100 | 100000 | 128 | 64 | 2 | 2 | 0.6831 | 0.3212 | 0.4 | 0.2476 | False | 10 | 3 |  | True | 5 |
| c01 | 5.1e-05 | 0.9 | 10 | 100 | 100000 | 128 | 64 | 2 | 2 | 0.6887 | 0.3291 | 0.4 | 0.2506 | False | 10 | 4 |  | True | 6 |
| A1:c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 1 | 0.7693 | 0.9 | 0.2686 | False | 30 | 0 |  | True | 7 |
