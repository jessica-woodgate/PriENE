# harvest learning-parameter sweep smoke, step A1

6 runs: 6 trained, 0 stopped early, 6 validated (5 episodes at validation seed 3000).

Score: the mean of M4_total, M5_robustness, each relative to c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c02.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | M4_total | M5_robustness | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c02 | 0.000807 | 0.95 | 20 | 50 | 25000 | 128 | 64 | 2 | 2 | 1.609 | 0.3499 | 56.3 | 60.8 | False | 21 | 3 |  | True | 1 |
| c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 1 | 0.5715 | 39 | 34.25 | False | 30 | 0 |  | False | 2 |
| c01 | 0.000102 | 0.9 | 10 | 100 | 100000 | 128 | 64 | 2 | 2 | 0.1822 | 0.03807 | 5.1 | 8 | False | 10 | 4 |  | False | 3 |
