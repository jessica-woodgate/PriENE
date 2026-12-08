# harvest learning-parameter sweep smoke, step A2

14 runs: 14 trained, 0 stopped early, 14 validated (5 episodes at validation seed 3000).

Score: the mean of M4_total, M5_robustness, each relative to A1:c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c02.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | M4_total | M5_robustness | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c02 | 0.00161 | 0.95 | 20 | 50 | 25000 | 128 | 64 | 2 | 2 | 1.659 | 0.1804 | 54.7 | 65.6 | False | 21 | 3 |  | True | 1 |
| c05 | 0.000807 | 0.95 | 20 | 50 | 25000 | 128 | 32 | 2 | 2 | 1.49 | 0.3363 | 51.8 | 56.6 | False | 21 | 4 |  | True | 2 |
| c01 | 0.000403 | 0.95 | 20 | 50 | 25000 | 128 | 64 | 2 | 2 | 1.45 | 0.3458 | 54.1 | 51.8 | False | 21 | 3 |  | True | 3 |
| A1:c02 | 0.000807 | 0.95 | 20 | 50 | 25000 | 128 | 64 | 2 | 2 | 1.609 | 0.3499 | 56.3 | 60.8 | False | 21 | 3 |  | True | 4 |
| c04 | 0.000807 | 0.95 | 20 | 50 | 25000 | 64 | 64 | 2 | 2 | 1.55 | 0.8247 | 52.7 | 59.9 | False | 21 | 4 |  | True | 5 |
| c03 | 0.000807 | 0.9 | 20 | 50 | 25000 | 128 | 64 | 2 | 2 | 1.444 | 0.09616 | 47 | 57.65 | False | 21 | 4 |  | False | 6 |
| A1:c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 2 | 2 | 1 | 0.5715 | 39 | 34.25 | False | 30 | 0 |  | False | 7 |
